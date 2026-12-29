import math

import pytest

from biobuzz import config


def test_default_loads(raw):
    cfg = config.from_dict(raw)
    assert cfg.field.size == 144
    assert len(cfg.field.walls) == 2
    assert cfg.robot.intake_angle == pytest.approx(math.radians(60))
    assert cfg.robot.capacity == 4


def test_wall_rect_follows_orientation():
    assert config.Wall(50, 60, 40, 2, "x").rect() == (30, 59, 70, 61)
    assert config.Wall(50, 60, 40, 2, "y").rect() == (49, 40, 51, 80)
    with pytest.raises(ValueError):
        config.Wall(0, 0, 1, 1, "diagonal").rect()


def test_speed_table_is_linearly_interpolated(raw):
    raw["robot"]["speed_table"] = {"dot": [-1, 0, 1], "speed": [30, 40, 60]}
    cfg = config.from_dict(raw)
    assert cfg.robot.max_speed(1.0) == pytest.approx(60)
    assert cfg.robot.max_speed(0.5) == pytest.approx(50)
    assert cfg.robot.max_speed(-0.5) == pytest.approx(35)


def test_bad_table_is_rejected(raw):
    raw["robot"]["speed_table"] = {"dot": [0, 0, 1], "speed": [30, 40, 60]}
    with pytest.raises(ValueError):
        config.from_dict(raw)


def test_set_by_path(raw):
    config.set_by_path(raw, "planner.grid_size", 2.0)
    assert raw["planner"]["grid_size"] == 2.0
    with pytest.raises(KeyError):
        config.set_by_path(raw, "planner.not_a_parameter", 1)
