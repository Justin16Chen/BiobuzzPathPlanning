import json
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from biobuzz import config  # noqa: E402
from biobuzz.sim import World  # noqa: E402
from biobuzz.viewer import App, draw_field_static  # noqa: E402


@pytest.fixture
def app(raw, tmp_path):
    import matplotlib.pyplot as plt
    raw["field"]["walls"] = []
    raw["scenario"]["balls"] = [{"x": 0, "y": 0}, {"x": 30, "y": 30}]
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(raw))
    with matplotlib.rc_context():
        a = App(str(path))
        a.world.replan()
        a.redraw()
        yield a
        plt.close("all")


def mouse(app, x, y, button=1):
    return SimpleNamespace(inaxes=app.axes[0], xdata=float(x), ydata=float(y), button=button)


def drag(app, a, b):
    app.on_click(mouse(app, *a))
    app.on_motion(mouse(app, *b))
    app.on_release(mouse(app, *b))


def key(name):
    return SimpleNamespace(key=name)


def test_v_drag_sets_the_velocity_and_replans(app):
    plans = len(app.world.plan_ms)
    app.on_key(key("v"))
    drag(app, (72, 72), (72, 84))
    b = app.world.balls[0]
    assert np.allclose(b.pos, (72, 72)) and np.allclose(b.vel, (0, 24))
    assert len(app.world.plan_ms) == plans + 1
    assert np.allclose(app.world.result.ctx.tracks[0].vel_at(0.0), (0, 24))
    app.advance(0.1)
    assert app.world.balls[0].pos[1] > 73


def test_v_drag_back_onto_the_ball_stops_it(app):
    app.on_key(key("v"))
    drag(app, (72, 72), (90, 72))
    drag(app, (72, 72), (73, 72))
    assert np.allclose(app.world.balls[0].vel, 0)


def test_drag_without_v_still_moves_the_ball(app):
    app.on_key(key("v"))
    app.on_key_release(key("v"))
    app.v_up_at -= 1.0          # released a while ago
    drag(app, (72, 72), (72, 90))
    b = app.world.balls[0]
    assert np.allclose(b.pos, (72, 90)) and np.allclose(b.vel, 0)


def test_v_click_that_misses_does_not_add_a_ball(app):
    app.on_key(key("v"))
    drag(app, (40, 100), (50, 100))
    assert len(app.world.balls) == 2


# ---- what gets redrawn ----------------------------------------------------
def count_draws(app):
    n = []
    app.fig.canvas.mpl_connect("draw_event", lambda e: n.append(1))
    return n


def pixels(app):
    return np.asarray(app.fig.canvas.buffer_rgba()).astype(int)


def set_viewer(app, **options):
    raw = json.loads(open(app.cfg_path).read())
    raw["viewer"] = options
    with open(app.cfg_path, "w") as fh:
        json.dump(raw, fh)
    app.on_key(key("l"))


@pytest.mark.parametrize("charts", [False, True])
def test_dragging_does_not_redraw_the_whole_figure(app, charts):
    set_viewer(app, show_bar_graph=charts, show_speed_chart=charts)
    draws = count_draws(app)
    app.on_click(mouse(app, 72, 72))
    for y in range(73, 90):
        app.on_motion(mouse(app, 72, y))
    assert not draws


def test_deleting_does_not_redraw_the_whole_figure_without_charts(app):
    draws = count_draws(app)
    app.on_click(mouse(app, 72, 72, button=3))
    assert len(app.world.balls) == 1 and not draws


@pytest.mark.parametrize("charts", [False, True])
def test_the_fast_redraw_looks_like_a_full_one(app, charts):
    set_viewer(app, show_bar_graph=charts, show_speed_chart=charts)
    drag(app, (72, 72), (40, 90))
    app.on_click(mouse(app, 102, 102, button=3))
    app.advance(0.4)
    app.redraw()
    fast = pixels(app)
    app.fig.canvas.draw()
    assert np.array_equal(fast, pixels(app))


def test_viewer_options_show_and_hide_the_charts(app):
    assert app.axes[1] is None and app.axes[2] is None and len(app.fig.axes) == 1
    set_viewer(app, show_bar_graph=True, show_speed_chart=False)
    assert app.axes[1] is not None and app.axes[2] is None and app.rows
    set_viewer(app, show_bar_graph=False, show_speed_chart=True)
    assert app.axes[1] is None and app.axes[2] is not None
    set_viewer(app, show_bar_graph=True, show_speed_chart=True)
    assert len(app.fig.axes) == 3


def test_b_moves_the_free_balls_to_random_legal_spots(app):
    w = app.world
    w.balls[0].state = "collected"
    w.add_ball((20, 120))
    w.set_ball_velocity(1, (0, 10))
    before = [b.pos.copy() for b in w.balls]
    plans = len(w.plan_ms)
    app.on_key(key("b"))
    assert np.allclose(w.balls[0].pos, before[0])
    assert all(not np.allclose(b.pos, p) for b, p in zip(w.balls[1:], before[1:]))
    assert all(np.allclose(w.legal_ball_pos(b.pos), b.pos) for b in w.balls[1:])
    assert np.allclose(w.balls[1].vel, (0, 10))
    assert len(w.plan_ms) == plans + 1
    app.on_key(key("R"))
    assert np.allclose(w.balls[1].pos, before[1])


def state_of(w):
    return w.t, w.robot.pos.tolist(), [(b.pos.tolist(), b.vel.tolist(), b.state) for b in w.balls]


def test_r_restarts_the_robot_and_keeps_the_random_layout(app):
    app.on_key(key("b"))
    start = state_of(app.world)
    for _ in range(2):          # works more than once
        app.advance(1.0)
        assert state_of(app.world) != start
        app.on_key(key("r"))
        assert state_of(app.world) == start


@pytest.mark.parametrize("finish", [False, True])
def test_r_after_randomizing_during_or_after_a_run(app, finish):
    w = app.world
    robot, old = w.robot.pos.copy(), w.balls[0].pos.copy()
    app.advance(0.4)
    w.balls[0].state = "collected"
    while finish and not w.finished:
        w.balls[1].pos = np.array([5.0, 139.0])     # out of the way, so it is never collected
        app.advance(0.1)
    app.on_key(key("b"))
    new = w.balls[1].pos.copy()
    app.on_key(key("r"))
    assert w.t == 0 and not w.finished and np.allclose(w.robot.pos, robot)
    assert np.allclose(w.balls[0].pos, old) and np.allclose(w.balls[1].pos, new)
    assert all(b.state == "free" for b in w.balls) and w.plan is not None


def test_r_keeps_mouse_edits_and_stepping_back_undoes_them(app):
    first = state_of(app.world)
    app.advance(0.4)
    drag(app, (102, 102), (110, 60))
    app.on_click(mouse(app, 20, 120))
    app.on_click(mouse(app, 72, 72, button=3))
    edited = [(b.id, b.pos.tolist()) for b in app.world.balls]
    app.advance(0.4)
    app.rewind(5)
    app.on_key(key("r"))
    assert app.world.t == 0 and [(b.id, b.pos.tolist()) for b in app.world.balls] == edited

    app.on_key(key("R"))
    assert state_of(app.world) == first
    app.advance(0.4)
    drag(app, (102, 102), (110, 60))
    app.rewind(1)
    app.on_key(key("r"))
    assert state_of(app.world) == first


def test_overlapping_region_boxes_are_shaded_once(raw):
    import matplotlib.pyplot as plt
    raw["field"]["walls"], raw["scenario"]["balls"] = [], []
    raw["scenario"]["random"]["count"] = 0
    raw["planner"]["valid_collect_region"] = [{"x1": -50, "y1": -30, "x2": 10, "y2": 30},
                                              {"x1": 30, "y1": 20, "x2": -20, "y2": -20}]   # corners the other way round
    fig, ax = plt.subplots()
    draw_field_static(ax, World(config.from_dict(raw)))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())

    def colour(x, y):
        px, py = ax.transData.transform((x + 72, y + 72))
        return tuple(img[img.shape[0] - 1 - int(py), int(px)])
    assert colour(-35, 0) == colour(-5, 0) == colour(20, 0) != colour(40, 0)
    plt.close(fig)


def test_each_leg_ahead_is_labelled_with_its_heading_style(app):
    w = app.world

    def labels():
        return [a for a in app.moving if getattr(a, "get_text", str)() in ("lerp", "tangent")]
    assert len(w.plan.leg_style) == len(w.plan.leg_ball)
    assert [a.get_text() for a in labels()] == w.plan.leg_style
    robot = max(a.get_zorder() for a in app.moving if a not in labels())
    assert all(a.get_color() == "black" and a.get_zorder() > robot for a in labels())
    w.plan.leg_style[0] = "tangent" if w.plan.leg_style[0] == "lerp" else "lerp"
    assert w._frozen_leg() is None or w._frozen_leg().style == w.plan.leg_style[0]
    while len(w.plan.order) > 0 and not w.finished:
        app.advance(0.2)
        assert len(w.plan.leg_style) == len(w.plan.leg_ball) == w.plan.samples.leg_idx[-1] + 1
    app.redraw()
    assert len(labels()) == 1
