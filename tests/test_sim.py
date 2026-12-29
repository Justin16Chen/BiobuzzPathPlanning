import math

import numpy as np
import pytest

from biobuzz.planner import RobotState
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
