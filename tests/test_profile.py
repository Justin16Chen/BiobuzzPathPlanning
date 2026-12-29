import math

import numpy as np
import pytest

from biobuzz.profile import compute_profile, straight_line_time


@pytest.fixture
def robot(make_cfg):
    return make_cfg().robot


def straight(n=201, length=100.0, heading=0.0):
    s = np.linspace(0, length, n)
    tangent = np.tile([1.0, 0.0], (n, 1))
    return s, tangent, np.zeros(n), np.full(n, heading)


def test_straight_line_matches_trapezoid(robot):
    s, tan, kap, head = straight()
    p = compute_profile(robot, s, tan, kap, head, v0=0.0)
    expect = straight_line_time(100.0, robot.forward_speed, robot.forward_accel)
    assert p.total_time == pytest.approx(expect, rel=0.03)
    assert p.v[0] == 0 and p.v[-1] == 0
    assert p.v.max() <= robot.forward_speed + 1e-9
    assert np.all(np.diff(p.t) >= 0)


def test_short_move_never_reaches_top_speed(robot):
    assert straight_line_time(5.0, 60.0, 80.0) == pytest.approx(2 * math.sqrt(5.0 / 80.0))


def test_strafing_is_slower(robot):
    s, tan, kap, _ = straight()
    fwd = compute_profile(robot, s, tan, kap, np.zeros(len(s)), 0.0)
    strafe = compute_profile(robot, s, tan, kap, np.full(len(s), math.pi / 2), 0.0)
    assert strafe.total_time > fwd.total_time
    assert strafe.v.max() <= float(robot.max_speed(0.0)) + 1e-9


def test_cornering_cap_on_a_circle(robot):
    radius = 10.0
    n = 200
    ang = np.linspace(0, math.pi, n)
    s = radius * ang
    tangent = np.stack([-np.sin(ang), np.cos(ang)], axis=1)
    heading = ang + math.pi / 2                       # always facing along the path
    p = compute_profile(robot, s, tangent, np.full(n, 1 / radius), heading, 0.0)
    assert p.v.max() <= math.sqrt(robot.forward_accel * radius) + 1e-6
    assert p.v.max() < robot.forward_speed


def test_spinning_costs_translation_speed(robot):
    s, tan, kap, _ = straight(length=60.0)
    still = compute_profile(robot, s, tan, kap, np.zeros(len(s)), 0.0)
    turning = compute_profile(robot, s, tan, kap, np.linspace(0, 2 * math.pi, len(s)), 0.0)
    assert turning.total_time > still.total_time * 1.2
    # v <= v_dir * (1 - |omega| / max_spin) everywhere
    assert np.all(np.abs(turning.omega) <= robot.max_spin + 1e-6)
    # v <= v_dir * (1 - |omega| / max_spin), to within the sampling error of omega
    assert np.all(turning.v <= turning.caps["direction"] * (1 - np.abs(turning.omega) / robot.max_spin) + 2.0)


def test_big_turn_in_a_short_distance_respects_max_spin(robot):
    # half a turn squeezed into 2 inches: the robot has to take at least pi / max_spin
    s, tan, kap, _ = straight(n=41, length=2.0)
    heading = np.linspace(0, math.pi, len(s))
    p = compute_profile(robot, s, tan, kap, heading, 0.0)
    assert p.total_time >= math.pi / robot.max_spin - 1e-9
    assert np.all(np.abs(p.omega) <= robot.max_spin + 1e-6)


def test_forced_stop_in_the_middle(robot):
    s, tan, kap, head = straight()
    p = compute_profile(robot, s, tan, kap, head, 0.0, zero_idx=[100])
    assert p.v[100] == 0
    assert p.total_time == pytest.approx(2 * straight_line_time(50.0, robot.forward_speed, robot.forward_accel), rel=0.03)


def test_starts_at_current_speed(robot):
    s, tan, kap, head = straight()
    p = compute_profile(robot, s, tan, kap, head, v0=40.0)
    assert p.v[0] == pytest.approx(40.0)
