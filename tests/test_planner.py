import math

import numpy as np
import pytest

from biobuzz.planner import BallObs, FrozenLeg, Planner, RobotState, Samples, Tune

OPEN = []          # no walls


def state(x, y, heading_deg=0.0, vel=(0.0, 0.0)):
    return RobotState(np.array([x, y], float), math.radians(heading_deg), np.array(vel, float))


def ball(i, x, y, vx=0.0, vy=0.0):
    return BallObs(i, np.array([x, y], float), np.array([vx, vy], float))


def no_wall_contact(planner, plan):
    return not planner.body_hits_wall(plan.samples.xy, plan.samples.heading).any()


def test_no_balls_goes_to_target(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    res = pl.plan(state(30, 72), [], 0, 10.0)
    assert res.plan.order == () and res.plan.valid
    assert np.allclose(res.plan.samples.xy[-1], [120, 72])
    assert res.plan.samples.v[-1] == 0            # stops at the target


def test_single_ball_ahead_is_collected(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    res = pl.plan(state(30, 72), [ball(0, 70, 72)], 0, 10.0)
    p = res.plan
    assert p.valid and [c[0] for c in p.collected] == [0]
    assert p.conf == pytest.approx(1.0)
    assert not p.knocked


def test_collects_up_to_capacity_only(make_cfg):
    cfg = make_cfg(walls=OPEN, target=(130, 72))
    pl = Planner(cfg)
    balls = [ball(i, 40 + 14 * i, 72) for i in range(6)]
    res = pl.plan(state(20, 72), balls, 0, 20.0)
    assert len(res.plan.collected) == cfg.robot.capacity
    # already holding 3: only one more
    res = pl.plan(state(20, 72), balls, 3, 20.0)
    assert len(res.plan.collected) == 1
    # full: nothing is planned and anything touched is a knock
    res = pl.plan(state(20, 72), balls[:1], 4, 20.0)
    assert res.plan.order == () and not res.plan.collected


LEFT_HALF = {"x1": -72, "y1": -72, "x2": 0, "y2": 72}      # x up to 72 from the corner


def test_only_aims_for_balls_in_the_region(make_cfg):
    balls = [ball(0, 40, 100), ball(1, 110, 70), ball(2, 100, 40)]
    cfg = {"walls": OPEN, "target": (72, 125)}
    everywhere = Planner(make_cfg(**cfg)).plan(state(72, 20, 90), balls, 0, 20.0).plan
    assert set(everywhere.order) == {0, 1, 2}
    res = Planner(make_cfg(**cfg, **{"planner.valid_collect_region": LEFT_HALF})).plan(
        state(72, 20, 90), balls, 0, 20.0)
    assert res.plan.valid and res.plan.order == (0,) and res.plan.conf == pytest.approx(1.0)
    assert all(set(row["order"]) <= {0} for row in res.rows)


def test_region_can_be_several_boxes(make_cfg):
    boxes = [{"x1": -72, "y1": 10, "x2": -10, "y2": 72}, {"x1": 10, "y1": -72, "x2": 72, "y2": -10}]
    balls = [ball(0, 40, 100), ball(1, 110, 100), ball(2, 100, 40)]
    for region, wanted in ((boxes, {0, 2}), (boxes[:1], {0}), ([], set())):
        pl = Planner(make_cfg(walls=OPEN, target=(72, 125), **{"planner.valid_collect_region": region}))
        plan = pl.plan(state(72, 20, 90), balls, 0, 20.0).plan
        assert plan.valid and set(plan.order) == wanted


def test_start_and_target_may_be_outside_the_region(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 120), **{"planner.valid_collect_region": LEFT_HALF}))
    plan = pl.plan(state(120, 20, 90), [ball(0, 40, 70)], 0, 20.0).plan
    assert plan.valid and plan.order == (0,)
    assert np.allclose(plan.samples.xy[-1], [120, 120])
    nothing = pl.plan(state(120, 20, 90), [ball(0, 80, 70)], 0, 20.0).plan
    assert nothing.valid and nothing.order == ()


def test_region_is_checked_where_a_rolling_ball_is_picked_up(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(30, 120), **{"planner.valid_collect_region": LEFT_HALF}))
    rolls_in = pl.plan(state(30, 30, 90), [ball(0, 76, 80, -25.0)], 0, 20.0).plan
    assert rolls_in.valid and rolls_in.order == (0,)
    rolls_out = pl.plan(state(30, 30, 90), [ball(0, 68, 80, 25.0)], 0, 20.0).plan
    assert rolls_out.valid and rolls_out.order == ()


def test_ball_outside_the_region_fills_the_robot_but_scores_nothing(make_cfg):
    # straight on the way to the target, so it is scooped up anyway
    pl = Planner(make_cfg(walls=OPEN, target=(72, 120), **{"planner.valid_collect_region": {
        "x1": -72, "y1": -72, "x2": -40, "y2": 72}}))
    plan = pl.plan(state(72, 20, 90), [ball(0, 72, 70)], 0, 20.0).plan
    assert plan.valid and plan.order == () and plan.conf == 0
    assert [b for b, _, _ in plan.collected] == [0] and plan.n_wanted == 0


def swap_case(make_cfg, outside):
    """Four balls in the left half, ball 3 well off the route. The target is in
    the right half, and ball 4 (if `outside`) lies on the way to it."""
    pl = Planner(make_cfg(walls=OPEN, target=(125, 72), **{"planner.valid_collect_region": LEFT_HALF}))
    balls = [ball(0, 35, 72), ball(1, 48, 72), ball(2, 62, 72), ball(3, 15, 110)]
    return pl, balls + [ball(4, 95, 72)] * outside


def test_slowest_ball_makes_room_for_one_outside_on_the_way(make_cfg):
    pl, balls = swap_case(make_cfg, outside=False)
    plain = pl.plan(state(15, 72), balls, 0, 30.0).plan
    assert plain.valid and {b for b, _, _ in plain.collected} == {0, 1, 2, 3} and not plain.swap
    pl, balls = swap_case(make_cfg, outside=True)
    plan = pl.plan(state(15, 72), balls, 0, 30.0).plan
    assert plan.valid and {b for b, _, _ in plan.collected} == {0, 1, 2, 4} and plan.swap == {4}
    assert 4 not in plan.order                      # still never aimed at
    assert plan.total_time < plain.total_time
    # a replan from the same spot keeps the swap
    again = pl.plan(state(15, 72), balls, 0, 30.0, prev=plan).plan
    assert {b for b, _, _ in again.collected} == {0, 1, 2, 4}


def test_no_swap_if_there_is_space_or_the_outside_ball_is_off_the_route(make_cfg):
    pl, balls = swap_case(make_cfg, outside=True)
    fewer = pl.plan(state(15, 72), balls[1:], 0, 30.0).plan         # three inside, so all fit
    assert {1, 2, 3} <= {b for b, _, _ in fewer.collected} and not fewer.swap
    balls[4] = ball(4, 95, 15)
    plan = pl.plan(state(15, 72), balls, 0, 30.0).plan
    assert {b for b, _, _ in plan.collected} == {0, 1, 2, 3} and not plan.swap


def test_region_over_the_whole_field_changes_nothing(make_cfg):
    balls = [ball(0, 40, 100, 5, 0), ball(1, 110, 70), ball(2, 100, 40, 0, 12)]
    full = {"x1": -72, "y1": -72, "x2": 72, "y2": 72}
    a, b = (Planner(make_cfg(**{"planner.valid_collect_region": r})).plan(state(72, 20, 90), balls, 0, 12.0).plan
            for r in (None, full))
    assert a.order == b.order and np.array_equal(a.samples.xy, b.samples.xy)


def test_deadline_drops_far_ball(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    far = [ball(0, 30, 125)]
    slow = pl.plan(state(30, 30), far, 0, 20.0)
    assert slow.plan.order == (0,)
    fast = pl.plan(state(30, 30), far, 0, slow.plan.total_time - 0.5)
    assert fast.plan.order == () and fast.plan.valid and not fast.plan.late
    assert fast.plan.total_time <= slow.plan.total_time - 0.5


def test_every_plan_fits_the_time_left(make_cfg):
    pl = Planner(make_cfg(target=(124, 124)))
    rng = np.random.default_rng(5)
    balls = [ball(i, *rng.uniform(20, 124, 2)) for i in range(6)]
    for limit in (3.5, 5.0, 8.0):
        res = pl.plan(state(20, 20, 45), balls, 0, limit)
        assert res.plan.valid
        assert res.plan.total_time <= limit or res.plan.late


def test_impossible_deadline_still_heads_for_target(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    res = pl.plan(state(30, 72), [ball(0, 70, 100)], 0, 0.5)
    assert res.plan.order == () and res.plan.late
    assert np.allclose(res.plan.samples.xy[-1], [120, 72])


def test_stationary_ball_preferred_over_moving(make_cfg):
    # same distance either side of the robot; room for only one ball
    cfg = make_cfg(walls=OPEN, start=(72, 30, 90), target=(72, 120), **{"robot.capacity": 1})
    pl = Planner(cfg)
    balls = [ball(0, 42, 60), ball(1, 102, 60, 0.0, 12.0)]
    res = pl.plan(state(72, 30, 90), balls, 0, 15.0)
    assert res.plan.order == (0,)
    # and the mirror image, to be sure it is not just a left/right preference
    balls = [ball(0, 42, 60, 0.0, 12.0), ball(1, 102, 60)]
    res = pl.plan(state(72, 30, 90), balls, 0, 15.0)
    assert res.plan.order == (1,)


def test_moving_ball_is_met_where_it_will_be(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 110), **{"planner.model_decel": 0.0}))
    res = pl.plan(state(30, 40), [ball(0, 70, 40, 0.0, 15.0)], 0, 15.0)
    p = res.plan
    assert p.valid and [c[0] for c in p.collected] == [0]
    t_hit = p.collected[0][1]
    # at pickup time the ball has moved up from y = 40
    assert res.ctx.tracks[0].at(t_hit)[1] == pytest.approx(40 + 15 * t_hit, abs=0.5)
    assert 0 < p.conf < 1.0


def test_wall_between_robot_and_ball(make_cfg):
    wall = [{"x": 72, "y": 72, "length": 60, "thickness": 2, "orientation": "y"}]
    pl = Planner(make_cfg(walls=wall, target=(120, 120)))
    res = pl.plan(state(30, 72), [ball(0, 112, 72)], 0, 15.0)
    p = res.plan
    assert p.valid and [c[0] for c in p.collected] == [0]
    assert no_wall_contact(pl, p)
    assert len(p.curves) > 2                       # went round, not through


def test_ball_against_the_field_edge(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    res = pl.plan(state(72, 72, 90), [ball(0, 72, 141)], 0, 15.0)
    p = res.plan
    assert p.valid and [c[0] for c in p.collected] == [0]
    assert no_wall_contact(pl, p)


def test_knocked_ball_cannot_be_collected_later(make_cfg):
    cfg = make_cfg(walls=OPEN, target=(130, 72))
    pl = Planner(cfg)
    # ball 1 sits just beside the straight run to ball 0: the robot's side clips it
    balls = [ball(0, 110, 72), ball(1, 70, 82.5)]
    ctx = pl.make_context(state(30, 72), balls, 0, 20.0)
    plan = pl.evaluate(ctx, (0, 1), mode="straight", avoid=False)
    assert 1 in {b for b, _, _ in plan.knocked}
    assert not plan.valid and plan.reason == "knocks ball 1"
    # taking ball 1 first is fine
    assert pl.evaluate(ctx, (1, 0)).valid


def test_curves_round_a_ball_it_would_knock(make_cfg):
    cfg = make_cfg(walls=OPEN, target=(130, 72))
    pl = Planner(cfg)
    balls = [ball(0, 110, 72), ball(1, 70, 82.5)]
    ctx = pl.make_context(state(30, 72), balls, 0, 20.0)
    direct = pl.evaluate(ctx, (0,), mode="straight", avoid=False)
    assert 1 in {b for b, _, _ in direct.knocked}
    avoided = pl.evaluate(ctx, (0,), mode="straight", avoid=True)
    assert avoided.valid and not avoided.knocked
    assert avoided.total_time <= direct.total_time + cfg.planner.max_detour_time + 1e-6


def test_ball_on_the_way_is_picked_up_too(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(130, 72)))
    balls = [ball(0, 110, 72), ball(1, 70, 72)]
    ctx = pl.make_context(state(30, 72), balls, 0, 20.0)
    plan = pl.evaluate(ctx, (0,))
    assert plan.valid and [c[0] for c in plan.collected] == [1, 0]
    assert plan.conf == pytest.approx(2.0)


def test_refinement_never_makes_it_worse(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(120, 120)))
    balls = [ball(0, 60, 40), ball(1, 100, 60), ball(2, 70, 100)]
    ctx = pl.make_context(state(20, 20, 45), balls, 0, 20.0)
    base = pl.evaluate(ctx, (0, 1, 2))
    refined = pl.refine(ctx, base)
    assert base.valid and refined.valid
    assert refined.total_time <= base.total_time + 1e-9
    assert refined.trace                       # steps recorded for the grid view


def test_intake_angle_respected_at_pickup(make_cfg):
    cfg = make_cfg(walls=OPEN, target=(120, 120))
    pl = Planner(cfg)
    balls = [ball(0, 60, 40), ball(1, 100, 60), ball(2, 70, 100)]
    res = pl.plan(state(20, 20, 45), balls, 0, 20.0)
    sm = res.plan.samples
    for _, t_hit, _ in res.plan.collected:
        i = int(np.searchsorted(sm.t, t_hit))
        travel = math.atan2(sm.tangent[i, 1], sm.tangent[i, 0])
        off = abs((sm.heading[i] - travel + math.pi) % (2 * math.pi) - math.pi)
        assert off <= cfg.robot.intake_angle + 1e-6


def test_pickups_have_margin_to_the_real_limits(make_cfg):
    # The planner must not count on a ball that only just catches the corner of
    # the collector, is right at the intake angle, or arrives mid-spin.
    cfg = make_cfg(target=(124, 124))
    pl = Planner(cfg)
    rng = np.random.default_rng(11)
    half_w = cfg.robot.width / 2
    checked = 0
    for _ in range(6):
        balls = [ball(i, *rng.uniform(20, 124, 2)) for i in range(5)]
        balls = [b for b in balls if not pl.grid.is_blocked_point(b.pos)]
        res = pl.plan(state(20, 20, 45), balls, 0, 12.0)
        sm = res.plan.samples
        for bid, t_hit, _ in res.plan.collected:
            i = int(np.argmin(np.abs(sm.t - t_hit)))
            bp = res.ctx.tracks[bid].at(t_hit)
            dx, dy = bp - sm.xy[i]
            lateral = -math.sin(sm.heading[i]) * dx + math.cos(sm.heading[i]) * dy
            assert abs(lateral) <= half_w - cfg.planner.intake_edge_margin + 1e-6
            travel = math.atan2(sm.tangent[i, 1], sm.tangent[i, 0])
            off = abs((sm.heading[i] - travel + math.pi) % (2 * math.pi) - math.pi)
            assert off <= cfg.robot.intake_angle - cfg.planner.intake_angle_margin + 1e-6
            checked += 1
    assert checked >= 6


def test_export_targets_keyed_by_t(make_cfg):
    cfg = make_cfg(target=(124, 124))
    pl = Planner(cfg)
    balls = [ball(0, 70, 30), ball(1, 120, 90)]
    plan = pl.plan(state(20, 20, 45), balls, 0, 20.0).plan
    out = plan.export(cfg.planner.target_spacing, cfg.field.size)
    assert len(out["curves"]) == len(plan.curves)
    sm = plan.samples
    for ci, c in enumerate(out["curves"]):
        assert len(c["control_points"]) == 4
        ts = [t for t, _ in c["velocity_targets"]]
        assert ts == sorted(ts) and ts[0] == 0.0 and ts[-1] == 1.0
        assert [t for t, _ in c["heading_targets_deg"]] == ts
        assert all(v >= 0 for _, v in c["velocity_targets"])
        # interpolating the heading targets by t reproduces the planned heading
        idx = np.flatnonzero(sm.curve_idx == ci)
        want = np.degrees(sm.heading[idx])
        got = np.interp(sm.curve_t[idx], ts, [h for _, h in c["heading_targets_deg"]])
        assert np.max(np.abs(got - want)) < 6.0
    assert out["curves"][-1]["velocity_targets"][-1][1] == 0.0      # stops at the target


def test_frozen_leg_is_kept_exactly(make_cfg):
    cfg = make_cfg(walls=OPEN, target=(130, 72))
    pl = Planner(cfg)
    balls = [ball(0, 70, 72), ball(1, 100, 100)]
    first = pl.plan(state(30, 72), balls, 0, 20.0).plan
    assert first.order[0] == 0
    sm = first.samples
    keep = np.flatnonzero(sm.leg_idx == 0)
    frozen = FrozenLeg(ball_id=0, curves=[c for c, leg in zip(first.curves, first.curve_leg) if leg == 0],
                       samples=Samples(xy=sm.xy[keep], tangent=sm.tangent[keep], heading=sm.heading[keep],
                                       v=sm.v[keep], t=sm.t[keep], s=sm.s[keep],
                                       curve_idx=sm.curve_idx[keep], curve_t=sm.curve_t[keep],
                                       leg_idx=sm.leg_idx[keep]))
    res = pl.plan(state(30, 72), balls, 0, 20.0, prev=first, frozen=frozen)
    p = res.plan
    assert p.order[0] == 0 and p.valid
    n = len(keep)
    assert np.allclose(p.samples.xy[:n], sm.xy[keep])
    assert np.allclose(p.samples.t[:n], sm.t[keep])
    assert np.all(np.diff(p.samples.t) >= -1e-9)
    assert 1 in p.order                         # still plans what comes after


def test_greedy_takes_one_ball_at_a_time(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(130, 72), **{"planner.strategy": "greedy"}))
    balls = [ball(0, 60, 72), ball(1, 90, 90), ball(2, 100, 50)]
    res = pl.plan(state(30, 72), balls, 0, 20.0)
    assert len(res.plan.order) == 1


def test_rows_for_the_chart(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(130, 72)))
    balls = [ball(0, 60, 72), ball(1, 90, 90), ball(2, 100, 50)]
    res = pl.plan(state(30, 72), balls, 0, 20.0)
    assert sum(r["status"].startswith("chosen") for r in res.rows) == 1
    assert res.rows[0]["status"].startswith("chosen")
    for r in res.rows:
        if r["plan"] is not None and r["plan"].samples is not None:
            assert sum(r["leg_times"]) == pytest.approx(r["time"], abs=1e-6)
    assert res.n_orders == 1 + 3 + 6 + 6


def test_refinement_grid_shape(make_cfg):
    pl = Planner(make_cfg(walls=OPEN, target=(130, 72)))
    res = pl.plan(state(30, 72), [ball(0, 70, 90)], 0, 20.0)
    angles, handles, grid = pl.refinement_grid(res.ctx, res.plan, 0, n_angle=5, n_handle=3)
    assert grid.shape == (3, 5)
    assert np.nanmin(grid) >= res.plan.total_time - 0.25


def test_spinning_onto_a_ball_beside_the_robot_is_seen_as_a_knock(make_cfg):
    # The ball sits just off the robot's side. Turning on the spot to face it
    # swings a corner through it, so any plan that claims to collect it must
    # not involve the body touching it first.
    cfg = make_cfg(walls=[], target=(120, 72))
    pl = Planner(cfg)
    res = pl.plan(state(60, 72, 0), [ball(0, 60.5, 72 - 14.5)], 0, 12.0)
    p = res.plan
    sm = p.samples
    # replay the plan finely and find the first touch ourselves
    first = None
    for tau in np.arange(0.0, p.total_time, 0.005):
        st = sm.state_at(tau)
        dx, dy = np.array([60.5, 57.5]) - st.pos
        rx = math.cos(st.heading) * dx + math.sin(st.heading) * dy
        ry = -math.sin(st.heading) * dx + math.cos(st.heading) * dy
        if max(abs(rx) - 9, 0) ** 2 + max(abs(ry) - 9, 0) ** 2 <= 2.5 ** 2:
            first = (rx, ry)
            break
    if p.collected:
        assert first is not None
        assert first[0] >= 9 - 1e-6 and abs(first[1]) <= 9      # first touch is on the front face
    else:
        assert p.order == ()


def _heading_error(sm):
    """Angle between the robot's heading and its travel direction at each sample."""
    travel = np.arctan2(sm.tangent[:, 1], sm.tangent[:, 0])
    return np.abs((sm.heading - travel + math.pi) % (2 * math.pi) - math.pi)


def test_face_path_style_snaps_early_and_follows_the_tangent(make_cfg):
    # long straight leg, robot starts sideways to it
    cfg = make_cfg(walls=[], target=(120, 72))
    pl = Planner(cfg)
    ctx = pl.make_context(state(24, 72, 90), [ball(0, 110, 72)], 0, 12.0)
    even = pl.evaluate(ctx, (0,), {0: Tune()})
    face = pl.evaluate(ctx, (0,), {0: Tune(face_path=True)})
    assert even.valid and face.valid

    def share_sideways(plan):
        sm = plan.samples
        leg = sm.leg_idx == 0
        return float(np.mean(_heading_error(sm)[leg] > math.radians(10)))
    assert share_sideways(face) < 0.5 * share_sideways(even)
    # and it is facing exactly along the path well before the ball
    sm = face.samples
    second_half = (sm.leg_idx == 0) & (sm.s > 45)
    assert np.all(_heading_error(sm)[second_half] < 1e-3)
    # no jump in heading, and the spin limit holds
    for plan in (even, face):
        rate = np.abs(np.diff(plan.samples.heading)) / np.maximum(np.diff(plan.samples.t), 1e-9)
        assert rate.max() <= cfg.robot.max_spin * 1.001


def test_face_path_still_arrives_at_the_tuned_pickup_heading(make_cfg):
    cfg = make_cfg(walls=[], target=(120, 72))
    pl = Planner(cfg)
    ctx = pl.make_context(state(24, 40, 0), [ball(0, 90, 72)], 0, 12.0)
    off = math.radians(20)
    a = pl.evaluate(ctx, (0,), {0: Tune(heading=off)})
    b = pl.evaluate(ctx, (0,), {0: Tune(heading=off, face_path=True)})
    end_a = int(np.flatnonzero(a.samples.leg_idx == 0)[-1])
    end_b = int(np.flatnonzero(b.samples.leg_idx == 0)[-1])
    assert b.valid and np.isclose(a.samples.heading[end_a], b.samples.heading[end_b])


def test_choose_turns_never_makes_the_plan_slower(make_cfg):
    cfg = make_cfg()
    pl = Planner(cfg)
    rng = np.random.default_rng(4)
    used = 0
    for _ in range(8):
        balls = [ball(i, *rng.uniform(20, 124, 2)) for i in range(5)]
        balls = [b for b in balls if not pl.grid.is_blocked_point(b.pos)][:3]
        ctx = pl.make_context(state(20, 20, 45), balls, 0, 20.0)
        base = pl.evaluate(ctx, tuple(b.id for b in balls))
        if not base.valid:
            continue
        best = pl.choose_turns(ctx, base)
        assert best.valid and best.total_time <= base.total_time
        used += any(t.face_path for t in best.tune.values())
    assert used > 0


def test_one_pass_is_enough_for_two_touching_balls(make_cfg):
    cfg = make_cfg(walls=[], target=(72, 127))
    pl = Planner(cfg)
    # touching pair, side by side as seen from the robot, off to one side
    balls = [ball(0, 34.9, 70.7), ball(1, 39.1, 73.3)]
    plan = pl.plan(state(72, 17, 90), balls, 0, 12.0).plan
    both = pl.evaluate(pl.make_context(state(72, 17, 90), balls, 0, 12.0), (0, 1))
    assert plan.valid and len(plan.order) == 1
    assert {b for b, _, _ in plan.collected} == {0, 1}
    assert plan.total_time < both.total_time - 0.5


def test_ball_on_the_way_to_the_target_is_not_aimed_at(make_cfg):
    cfg = make_cfg(walls=[], target=(120, 72))
    pl = Planner(cfg)
    plan = pl.plan(state(20, 40), [ball(0, 50, 72), ball(1, 85, 74)], 0, 12.0).plan
    assert plan.valid and plan.order == (0,)
    assert {b for b, _, _ in plan.collected} == {0, 1}


def test_balls_far_apart_are_all_still_aimed_at(make_cfg):
    cfg = make_cfg(walls=[], target=(120, 120))
    pl = Planner(cfg)
    plan = pl.plan(state(20, 20), [ball(0, 30, 100), ball(1, 110, 40)], 0, 20.0).plan
    assert plan.valid and set(plan.order) == {0, 1}


def test_one_pass_makes_a_deadline_that_two_do_not(make_cfg):
    cfg = make_cfg(walls=[], target=(72, 127))
    pl = Planner(cfg)
    start, balls = state(72, 17, 90), [ball(0, 34.9, 70.7), ball(1, 39.1, 73.3)]
    one = pl.plan(start, balls, 0, 12.0).plan.total_time
    plan = pl.plan(start, balls, 0, one + 0.6).plan
    assert plan.valid and {b for b, _, _ in plan.collected} == {0, 1}


def test_free_pickup_on_the_frozen_leg_is_counted_once(make_cfg):
    cfg = make_cfg(walls=[], target=(120, 72))
    pl = Planner(cfg)
    s0 = state(30, 72)
    alone = pl.plan(s0, [ball(0, 60, 74)], 0, 20.0).plan
    leg = alone.samples.leg_idx == 0
    sm = alone.samples
    part = Samples(*(getattr(sm, f)[leg] for f in ("xy", "tangent", "heading", "v", "t", "s",
                                                   "curve_idx", "curve_t", "leg_idx")))
    frozen = FrozenLeg(ball_id=0, samples=part,
                       curves=[c for c, j in zip(alone.curves, alone.curve_leg) if j == 0])
    balls = [ball(0, 60, 74), ball(1, 60, 69), ball(2, 100, 72)]
    res = pl.plan(s0, balls, 0, 20.0, frozen=frozen)
    ids = [b for b, _, _ in res.plan.collected]
    assert sorted(ids) == [0, 1, 2] and 1 not in res.plan.order
    # with one space left it is for the ball the leg is aimed at
    full = pl.plan(s0, balls, 3, 20.0, frozen=frozen)
    assert [b for b, _, _ in full.plan.collected] == [0]


POST = [{"x": 72, "y": 72, "length": 40, "thickness": 2, "orientation": "y"}]    # x 71 to 73, y 52 to 92


def test_wall_gap_is_exact_at_corners_and_edges(make_cfg):
    pl = Planner(make_cfg(walls=POST, **{"robot.length": 18, "robot.width": 18}))
    assert np.isclose(pl.wall_gap([[60, 72]], [0.0])[0], 2.0)          # front face to wall
    assert np.isclose(pl.wall_gap([[9.5, 30]], [0.0])[0], 0.5)         # back face to field edge
    # a turned robot whose side the wall's corner only just enters
    d = 9 / math.sqrt(2) * 2
    for inside in (0.02, -0.02):
        pose = [[71 - d / 2 + inside, 92 + d / 2 - inside]]
        assert pl.body_hits_wall(pose, [math.radians(45)])[0] == (inside > 0)


def test_path_check_sees_a_touch_between_two_samples(make_cfg):
    pl = Planner(make_cfg(walls=POST, **{"robot.length": 18, "robot.width": 18}))
    # passing the end of the wall while turning: both ends clear, the middle is not
    xy, h = np.array([[71.0, 101.5], [73.0, 101.5]]), np.radians([-8.0, 8.0])
    assert not pl.path_hits_wall(xy, h * 0.0)
    xy, h = np.array([[60.8, 95.0], [66.0, 101.5]]), np.radians([0.0, 0.0])
    assert not pl.body_hits_wall(xy, h).any()
    assert pl.body_hits_wall([xy.mean(axis=0)], [0.0])[0]
    assert pl.path_hits_wall(xy, h)


def test_path_may_leave_a_wall_it_starts_next_to(make_cfg):
    pl = Planner(make_cfg(walls=POST, **{"robot.length": 18, "robot.width": 18}))
    x0 = 71 - 9 - 0.03          # closer than the gap a path normally keeps
    h = np.zeros(2)
    assert not pl.path_hits_wall(np.array([[x0, 72.0], [x0 - 2, 72.0]]), h)
    assert pl.path_hits_wall(np.array([[x0, 72.0], [x0 + 0.02, 72.0]]), h)


def test_slow_trials_are_dropped_early_with_rolling_balls(make_cfg):
    """A plan that is already too slow is not checked any further, also when a
    ball is moving, and it is never reported as valid."""
    pl = Planner(make_cfg(walls=OPEN, target=(120, 72)))
    ctx = pl.make_context(state(30, 72), [ball(0, 70, 72, 0.0, 10.0)], 0, 10.0)
    full = pl.evaluate(ctx, (0,))
    assert full.valid and ctx.tracks[0].moving
    pl.n_evals = 0
    cut = pl.evaluate(ctx, (0,), give_up_at=full.total_time - 1.0)
    assert not cut.valid and cut.reason == "not faster"
    assert pl.n_evals == 1


@pytest.mark.parametrize("n", [4, 8])
def test_exported_targets_stay_off_the_walls(n):
    """A robot that interpolates between the exported heading targets keeps
    clear of the walls, not only one that follows the dense samples."""
    from pathlib import Path
    from biobuzz import config, geometry as geo
    from biobuzz.sim import World
    cfg = config.load(Path(__file__).resolve().parent.parent / "config" / "default.json")
    for seed in range(6):
        cfg.scenario.balls = []
        cfg.scenario.random = {"seed": seed, "count": n, "moving_fraction": 0.5, "max_ball_speed": 0.3}
        w = World(cfg)
        plan = w.planner.plan(w.robot, w.observations(), 0, 9.0).plan
        for c in plan.export(cfg.planner.target_spacing, cfg.field.size)["curves"]:
            curve = geo.Bezier(*(np.array(c["control_points"]) + cfg.field.size / 2))
            targets = np.array(c["heading_targets_deg"])
            t = np.linspace(targets[0, 0], 1.0, 50)
            h = np.radians(np.interp(t, targets[:, 0], targets[:, 1]))
            assert not w.planner.body_hits_wall(curve.point(t), h).any()


def test_confidence_can_be_turned_off(make_cfg):
    # a still ball slightly further away than a rolling one, and room for only one
    balls = [ball(0, 40, 60), ball(1, 102, 60, 0.0, 12.0)]
    for on, first in ((True, 0), (False, 1)):
        pl = Planner(make_cfg(walls=OPEN, target=(72, 120), **{"planner.use_confidence": on}))
        plan = pl.plan(state(80, 30, 90), balls, 3, 15.0).plan
        assert plan.valid and plan.order == (first,)
        assert plan.conf == pytest.approx(1.0)
