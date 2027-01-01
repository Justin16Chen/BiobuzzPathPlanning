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
    raw["robot"]["speed_table"] = {"dot": [-1, 0, 1], "speed": [0.762, 1.016, 1.524]}   # m/s = 30, 40, 60 in/s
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


def test_speed_and_accel_tables_are_read_in_metres(raw):
    raw["robot"]["speed_table"] = {"dot": [-1, 0, 1], "speed": [1.0, 0.5, 2.0]}
    raw["robot"]["accel_table"] = {"dot": [-1, 0, 1], "accel": [3.0, 1.0, 2.54]}
    robot = config.from_dict(raw).robot
    assert robot.max_speed(1.0) == pytest.approx(2.0 / 0.0254)
    assert robot.max_speed(0.0) == pytest.approx(0.5 / 0.0254)
    assert robot.max_accel(1.0) == pytest.approx(100.0)


def test_positions_are_measured_from_the_field_centre(raw):
    raw["field"]["walls"] = [{"x": 0, "y": 10, "length": 20, "thickness": 2, "orientation": "x"}]
    raw["scenario"].update(start={"x": -50, "y": 0, "heading_deg": 0}, target={"x": 0, "y": 55},
                           balls=[{"x": 30, "y": -30, "vx": 4}])
    cfg = config.from_dict(raw)
    assert (cfg.field.walls[0].x, cfg.field.walls[0].y) == (72, 82)
    sc = cfg.scenario
    assert (sc.start_x, sc.start_y, sc.target_x, sc.target_y) == (22, 72, 72, 127)
    assert sc.balls == [{"x": 102, "y": 42, "vx": 4}]
    assert raw["scenario"]["balls"] == [{"x": 30, "y": -30, "vx": 4}]     # the input is left alone

    from biobuzz.sim import World
    w = World(cfg)
    w.replan()
    curves = w.plan.export(6.0, cfg.field.size)["curves"]
    assert curves[0]["control_points"][0] == pytest.approx([-50, 0])
    assert curves[-1]["control_points"][-1] == pytest.approx([0, 55])


def test_positions_outside_the_field_give_a_warning(raw):
    raw["scenario"]["target"] = {"x": 0, "y": 124}
    with pytest.warns(UserWarning, match="target"):
        config.from_dict(raw)


def test_valid_collect_region(raw):
    assert config.from_dict(raw).planner.valid_collect_region is None
    # any two opposite corners, from the field centre
    raw["planner"]["valid_collect_region"] = {"x1": 10, "y1": -72, "x2": -72, "y2": 0}
    assert config.from_dict(raw).planner.valid_collect_region == ((0, 0, 82, 72),)
    raw["planner"]["valid_collect_region"] = [{"x1": 10, "y1": -72, "x2": -72, "y2": 0},
                                              {"x1": 0, "y1": 0, "x2": 72, "y2": 72}]
    assert config.from_dict(raw).planner.valid_collect_region == ((0, 0, 82, 72), (72, 72, 144, 144))
    del raw["planner"]["valid_collect_region"][1]["y2"]
    with pytest.raises(ValueError, match="valid_collect_region"):
        config.from_dict(raw)
