import numpy as np
import pytest

from biobuzz.ballmodel import BallTrack, step_ball

NO_WALLS = np.zeros((0, 4))


def roll(pos, vel, decel, steps=2000, dt=0.01, rects=NO_WALLS, e=0.5):
    pos, vel = np.array(pos, float), np.array(vel, float)
    total = 0.0
    for _ in range(steps):
        pos, vel, d = step_ball(pos, vel, dt, decel, 144.0, rects, 2.5, e)
        total += d
    return pos, vel, total


def test_ball_stops_after_v_squared_over_2a():
    pos, vel, total = roll([20, 72], [30, 0], decel=10.0)
    assert np.allclose(vel, 0)
    assert total == pytest.approx(30 * 30 / (2 * 10.0), rel=1e-3)
    assert pos[0] == pytest.approx(20 + 45, rel=1e-3)


def test_stationary_ball_does_not_move():
    pos, vel, total = roll([20, 72], [0, 0], decel=10.0, steps=10)
    assert np.allclose(pos, [20, 72]) and total == 0


def test_bounce_off_field_edge():
    pos, vel = np.array([5.0, 72.0]), np.array([-30.0, 4.0])
    for _ in range(20):
        pos, vel, _ = step_ball(pos, vel, 0.01, 0.0, 144.0, NO_WALLS, 2.5, 0.5)
    assert vel[0] == pytest.approx(15.0)       # reversed and halved
    assert vel[1] == pytest.approx(4.0)        # along-wall speed unchanged
    assert pos[0] >= 2.5


def test_bounce_off_wall():
    wall = np.array([[60.0, 40.0, 62.0, 100.0]])
    pos, vel = np.array([50.0, 70.0]), np.array([40.0, 0.0])
    for _ in range(60):
        pos, vel, _ = step_ball(pos, vel, 0.01, 0.0, 144.0, wall, 2.5, 0.6)
    assert vel[0] == pytest.approx(-24.0)
    assert pos[0] < 60.0 - 2.5 + 1e-6


def test_track_matches_stepping_and_stops():
    tr = BallTrack(0, [20, 72], [30, 0], 10.0, 144.0, NO_WALLS, 2.5, 0.5, horizon=6.0)
    assert tr.moving
    assert tr.at(1.0)[0] == pytest.approx(20 + 30 - 5, abs=0.2)
    assert tr.at(5.9)[0] == pytest.approx(65, abs=0.2)          # stopped at 3 s
    assert np.allclose(tr.vel_at(5.0), 0)
    assert tr.at(np.array([0.0, 1.0])).shape == (2, 2)


def test_track_predicts_the_bounce():
    tr = BallTrack(0, [10, 72], [-30, 0], 0.0, 144.0, NO_WALLS, 2.5, 0.5, horizon=2.0)
    assert tr.at(1.5)[0] > 10          # came back off the edge


def test_confidence_prefers_stationary_and_sooner():
    still = BallTrack(0, [20, 72], [0, 0], 10.0, 144.0, NO_WALLS, 2.5, 0.5, horizon=6.0)
    moving = BallTrack(1, [20, 72], [30, 0], 10.0, 144.0, NO_WALLS, 2.5, 0.5, horizon=6.0)
    assert still.confidence(2.0, 40.0) == 1.0
    assert moving.confidence(0.5, 40.0) > moving.confidence(2.0, 40.0) > 0
    assert moving.confidence(2.0, 40.0) < 1.0
