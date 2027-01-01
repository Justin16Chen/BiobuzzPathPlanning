import math

import numpy as np
import pytest

from biobuzz.planner import RobotState
from biobuzz import config
from biobuzz.sim import SimBall, World, random_balls


def test_random_balls_are_placed_legally(make_cfg):
    cfg = make_cfg()
    balls = random_balls(cfg, np.random.default_rng(3))
    assert len(balls) == cfg.scenario.random["count"]
    r = cfg.ball.radius
    for b in balls:
        assert r <= b.pos[0] <= cfg.field.size - r and r <= b.pos[1] <= cfg.field.size - r
        for xmin, ymin, xmax, ymax in cfg.field.rects():
            assert not (xmin - r < b.pos[0] < xmax + r and ymin - r < b.pos[1] < ymax + r)
    # same seed, same layout
    again = random_balls(cfg, np.random.default_rng(3))
    assert all(np.allclose(a.pos, b.pos) for a, b in zip(balls, again))


def contact_world(make_cfg, ball_xy, robot_vel, held=0):
    w = World(make_cfg(walls=[], balls=[{"x": ball_xy[0], "y": ball_xy[1]}]))
    w.robot = RobotState(np.array([72.0, 72.0]), 0.0, np.array(robot_vel, float))
    w.omega = 0.0
    w.held = held
    w.t = 1.0
    return w


def test_front_contact_collects(make_cfg):
    w = contact_world(make_cfg, (72 + 11, 72), (30, 0))
    w._contacts()
    assert w.balls[0].state == "collected" and w.held == 1
    assert w.events[-1][1:] == ("collect", 0)


def test_side_contact_knocks_and_ball_stays_in_play(make_cfg):
    w = contact_world(make_cfg, (72, 72 + 11), (0, 30))       # strafing into it
    w._contacts()
    b = w.balls[0]
    assert b.state == "free" and w.held == 0 and b.knocks == 1
    assert b.vel[1] > 30.0                                    # pushed away faster than the robot
    assert b.pos[1] >= 72 + 9 + 2.5                           # no longer inside the robot
    assert w.events[-1][1:] == ("knock", 0)
    assert w.need_replan


def test_full_robot_knocks_a_front_ball(make_cfg):
    w = contact_world(make_cfg, (72 + 11, 72), (30, 0), held=4)
    w._contacts()
    assert w.balls[0].state == "free" and w.held == 4 and w.balls[0].knocks == 1


def test_knock_counted_once_while_pushing(make_cfg):
    w = contact_world(make_cfg, (72, 72 + 11), (0, 30))
    w._contacts()
    w.balls[0].pos = np.array([72.0, 72 + 11.0])              # still touching next step
    w.t += 0.02
    w._contacts()
    assert w.balls[0].knocks == 1


def test_sim_ball_bounces_off_field_edge(make_cfg):
    cfg = make_cfg(walls=[], balls=[{"x": 130, "y": 20, "vx": 40, "vy": 0}], start=(20, 120, 0),
                   target=(60, 120), max_time=3.0)
    w = World(cfg)
    xs = []
    while w.step() and w.t < 1.0:
        xs.append(w.balls[0].pos[0])
    assert max(xs) <= cfg.field.size - cfg.ball.radius + 1e-6
    assert w.balls[0].vel[0] < 0                              # heading back


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_full_run(make_cfg, seed):
    cfg = make_cfg(**{"scenario.max_time": 8.0})
    cfg.scenario.random["seed"] = seed
    w = World(cfg)
    res = w.run()
    assert res.reached_target and res.met_deadline
    assert res.wall_hit_steps == 0
    assert 1 <= res.collected <= cfg.robot.capacity
    assert res.collected == sum(1 for e in res.events if e[1] == "collect")
    assert np.hypot(*(w.robot.pos - w.planner.target)) < 1.0
    assert float(np.hypot(*w.robot.vel)) < 1.0                # stopped


def test_run_with_wall_in_the_way(make_cfg):
    wall = [{"x": 72, "y": 72, "length": 70, "thickness": 2, "orientation": "y"}]
    cfg = make_cfg(walls=wall, balls=[{"x": 110, "y": 72}], start=(30, 72, 0), target=(120, 120), max_time=10.0)
    res = World(cfg).run()
    assert res.collected == 1 and res.met_deadline and res.wall_hit_steps == 0


def test_tight_deadline_is_still_met(make_cfg):
    cfg = make_cfg(max_time=4.5)
    cfg.scenario.random["seed"] = 4
    res = World(cfg).run()
    assert res.met_deadline and res.wall_hit_steps == 0


def test_greedy_run(make_cfg):
    cfg = make_cfg(**{"planner.strategy": "greedy"})
    cfg.scenario.random["seed"] = 2
    res = World(cfg).run()
    assert res.reached_target and res.wall_hit_steps == 0 and res.collected >= 1


def test_apply_config_keeps_the_moment(make_cfg):
    w = World(make_cfg())
    for _ in range(20):
        w.step()
    pos, t = w.robot.pos.copy(), w.t
    w.apply_config(make_cfg(**{"planner.confidence_length": 10.0}))
    assert np.allclose(w.robot.pos, pos) and w.t == t
    assert w.planner.p.confidence_length == 10.0 and w.plan is not None


def test_tight_deadline_falls_back_to_fewer_balls_not_none(make_cfg):
    # In this layout every 4-ball order misses a 9 s deadline. The planner must
    # then look at shorter orders instead of giving up and driving to the target.
    # The walls are pinned here because the case depends on this exact layout.
    walls = [{"x": 40.0, "y": 76.0, "length": 44.0, "thickness": 2.0, "orientation": "y"},
             {"x": 104.0, "y": 56.0, "length": 40.0, "thickness": 2.0, "orientation": "x"}]
    cfg = make_cfg(walls=walls, max_time=9.0)
    cfg.scenario.random["seed"] = 35
    w = World(cfg)
    w.replan()
    assert 1 <= len(w.plan.order) < cfg.robot.capacity
    assert w.plan.valid and w.plan.total_time <= 9.0


def test_editing_balls_by_hand_replans(make_cfg):
    cfg = make_cfg(balls=[{"x": 30, "y": 100}, {"x": 110, "y": 30}], max_time=14.0)
    w = World(cfg)
    w.replan()
    assert set(w.plan.order) == {0, 1}

    new = w.add_ball((72, 120))
    assert new.id == 2 and set(w.plan.order) == {0, 1, 2}

    assert w.remove_ball(0) and set(w.plan.order) == {1, 2}
    assert not w.remove_ball(0)

    assert w.move_ball(1, (120, 60))
    moved = next(b for b in w.balls if b.id == 1)
    assert np.allclose(moved.pos, (120, 60)) and np.allclose(moved.vel, 0)
    assert np.allclose(w.result.ctx.tracks[1].at(0.0), (120, 60))

    # not into a wall, and pulled back inside the field
    wall = cfg.field.walls[0]
    assert w.add_ball((wall.x, wall.y)) is None
    assert not w.move_ball(1, (wall.x, wall.y))
    edge = w.add_ball((-5, 200))
    r = cfg.ball.radius
    assert np.allclose(edge.pos, (r, cfg.field.size - r))


def test_dragging_the_committed_ball_away_drops_the_frozen_leg(make_cfg):
    cfg = make_cfg(balls=[{"x": 60, "y": 20}, {"x": 110, "y": 100}], start=(20, 20, 0),
                   **{"sim.replan_only_on_pickup": False, "sim.replan_period": 0.1})   # so a replan always lands within commit_distance
    w = World(cfg)
    while w.step() and not w.committed:
        pass
    assert w.committed
    target = w.plan.order[0]
    assert w.move_ball(target, (20, 120))
    assert not w.committed
    assert np.allclose(w.result.ctx.tracks[target].at(0.0), (20, 120))
    res = w.run()
    assert res.reached_target and res.wall_hit_steps == 0


def test_snapshot_and_restore_rewind_the_run(make_cfg):
    w = World(make_cfg())
    w.replan()
    for _ in range(40):
        w.step()
    snap = w.snapshot()
    t, pos, held = w.t, w.robot.pos.copy(), w.held
    balls = [(b.id, b.pos.copy(), b.state) for b in w.balls]
    n_events, n_trail = len(w.events), len(w.trail)
    forward = []
    for _ in range(120):
        w.step()
        forward.append(w.robot.pos.copy())
    w.add_ball((72, 130))
    assert len(w.events) >= n_events and not np.allclose(w.robot.pos, pos)

    w.restore(snap)
    assert w.t == t and np.allclose(w.robot.pos, pos) and w.held == held
    assert len(w.events) == n_events and len(w.trail) == n_trail
    assert [(b.id, b.state) for b in w.balls] == [(i, st) for i, _, st in balls]
    assert all(np.allclose(b.pos, p) for b, (_, p, _) in zip(w.balls, balls))
    # and the run replays the same way from there
    for expected in forward:
        w.step()
        assert np.allclose(w.robot.pos, expected, atol=1e-6)


def test_refinement_can_be_toggled_during_a_run(make_cfg):
    w = World(make_cfg())
    w.replan()
    refined = w.plan.total_time
    w.set_refine(False)
    plain = w.plan
    # off means no tuned values at all, not even ones left over from earlier
    assert all((tn.angle, tn.handle, tn.heading) == (0.0, 1.0, 0.0) for tn in plain.tune.values())
    fresh = World(make_cfg(**{"planner.refine": False}))
    fresh.replan()
    assert plain.order == fresh.plan.order and np.isclose(plain.total_time, fresh.plan.total_time)
    assert refined < plain.total_time
    w.set_refine(True)
    assert w.plan.total_time < plain.total_time
    res = w.run()
    assert res.reached_target and res.wall_hit_steps == 0


def test_max_ball_speed_is_read_in_metres_per_second(make_cfg):
    cfg = make_cfg()
    cfg.scenario.random.update(count=10, moving_fraction=1.0, max_ball_speed=1.0)
    speeds = [float(np.hypot(*b.vel)) for b in random_balls(cfg, np.random.default_rng(1))]
    top = 1.0 / 0.0254          # 1 m/s in in/s
    assert 0.25 * top <= min(speeds) and 0.5 * top < max(speeds) <= top


def test_replans_only_when_a_ball_is_picked_up(make_cfg):
    w = World(make_cfg(walls=[], balls=[{"x": 60, "y": 30, "vx": 3}, {"x": 100, "y": 90}],
                       start=(20, 20, 0), target=(72, 125), max_time=20))
    plan_times = []
    while True:
        before = len(w.plan_ms)
        t = w.t
        going = w.step()
        if len(w.plan_ms) > before:
            plan_times.append(t)
        if not going:
            break
    pickups = [e[0] for e in w.events if e[1] == "collect"]
    assert len(pickups) == 2
    assert np.allclose(plan_times, [0.0] + pickups)


def test_a_knock_does_not_replan_and_the_run_still_ends(make_cfg):
    # the robot is full, so the ball in its way can only be knocked
    cfg = make_cfg(walls=[], balls=[{"x": 60, "y": 72}], start=(20, 72, 0), target=(120, 72),
                   **{"scenario.held": 4, "planner.max_detour_time": 0.0})
    w = World(cfg)
    res = w.run()
    assert res.knocks >= 1 and res.replans == 1 and res.reached_target


def test_run_ends_at_the_target_when_the_aimed_ball_is_missed(make_cfg):
    w = World(make_cfg(walls=[], balls=[{"x": 72, "y": 72}], start=(20, 72, 0), target=(120, 72)))
    w.step()
    w.balls[0].pos = np.array([72.0, 130.0])      # gone, without telling the planner
    res = w.run()
    assert res.collected == 0 and res.replans == 1 and res.reached_target and res.met_deadline


def test_keeps_the_checked_plan_when_no_new_plan_is_clear(make_cfg):
    w = World(make_cfg(walls=[], balls=[{"x": 60, "y": 30}, {"x": 100, "y": 90}], start=(20, 20, 0),
                       target=(72, 125), max_time=20))
    w.step()
    kept = w.result
    assert kept.plan.valid
    real = w.planner.plan

    def blocked(*args, **kwargs):
        res = real(*args, **kwargs)
        res.plan.valid, res.plan.reason = False, "hits wall"
        return res
    w.planner.plan = blocked
    res = w.run()
    assert w.result is kept
    assert res.reached_target and res.collected == 2


@pytest.mark.parametrize("seed, only_pickups", [(154, False), (188, False), (222, False), (188, True), (265, True)])
def test_layouts_that_used_to_touch_a_wall(raw, seed, only_pickups):
    raw["robot"].update(length=15.0, max_spin_deg_s=360.0,
                        speed_table={"dot": [-1, 0, 1], "speed": [1.5, 1.1, 1.5]},
                        accel_table={"dot": [-1, 0, 1], "accel": [1.8, 1.35, 1.8]})
    raw["scenario"].update(start={"x": 0, "y": -55, "heading_deg": 90}, target={"x": 0, "y": 55}, max_time=9.0,
                           random={"seed": seed, "count": 4, "moving_fraction": 0.75, "max_ball_speed": 0.3})
    raw["sim"]["replan_only_on_pickup"] = only_pickups
    w = World(config.from_dict(raw))
    gap = 99.0
    while w.step():
        gap = min(gap, float(w.planner.wall_gap(w.robot.pos, w.robot.heading)[0]))
    assert w.reached_target and gap > 0 and w.wall_hit_steps == 0


def test_robot_filled_on_the_way_gives_up_the_ball_it_was_driving_at(make_cfg):
    w = World(make_cfg(walls=[], balls=[{"x": 60, "y": 72}], start=(20, 72, 0), target=(120, 72)))
    while w.robot.pos[0] < 42:
        w.step()
    assert w._frozen_leg() is not None
    w.held = w.cfg.robot.capacity
    w.need_replan = True
    w.step()
    assert not w.committed and w.plan.order == () and not w.plan.collected
