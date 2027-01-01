"""Animated viewer with the cost views used for tuning.

    python -m biobuzz.viewer config/default.json
    python -m biobuzz.viewer config/default.json --save frame.png --at 2.0
    python -m biobuzz.viewer config/default.json --grid grid.png --at 0.5

Window layout: the field on the left. On the right, if switched on in the
JSON's viewer section, the ranked candidate orders (show_bar_graph) and the
speed profile with its caps (show_speed_chart).

Keys:
    space   pause / resume
    right / left              step one sim step forwards / backwards (pauses)
    shift+right / shift+left  step 10 sim steps
    r       back to the start of the run, keeping the ball edits
    shift+r restart from the JSON's layout
    l       reload the JSON and replan this moment
    g       refinement grid for the next ball (new window)
    t       turn path refinement on / off and replan (shown in the title)
    m       toggle the travel-time map
    e       write the current plan to plan_export.json
Click a row in the candidate chart to draw that candidate's path on the field.

Mouse on the field (works while running or paused; the robot replans at once):
    drag a ball             move it (it is put down at rest)
    hold v and drag a ball  set its velocity: the arrow follows the mouse
    left click empty space  add a ball there
    right click a ball      remove it

inputs.txt lists every input in full.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time

import numpy as np

from . import config
from . import geometry as geo
from .planner import Planner
from .config import INCHES_PER_METRE
from .sim import SimBall, World

ARROW_SECONDS = 0.5     # a ball's arrow shows how far it would roll in this time

# Reference palette (light surface). Text always uses the text inks.
INK = "#191919"
INK2 = "#666666"
GRID = "#e4e4e4"
WALL = "#444444"
REGION = "#90ee90"      # valid collect region, drawn see-through
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
LEG_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]   # one hue, light to dark
REJECTED = "#cfcfcf"
SEQ_STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_STEPS)
    cmap.set_bad("#efefef")
    return cmap


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=INK2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def order_label(order) -> str:
    return " → ".join([str(b) for b in order] + ["T"])


# --------------------------------------------------------------------------
# field
#
# Each panel is split in two: what stays the same from frame to frame, and what
# moves. The window redraws only the second part on most frames.
# --------------------------------------------------------------------------
def draw_field_static(ax, world: World, show_map: bool = False) -> None:
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path
    cfg = world.cfg
    size = cfg.field.size
    grid = world.planner.grid
    ax.clear()
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, size + 1, 24))
    ax.set_yticks(np.arange(0, size + 1, 24))
    # drawn from the corner, labelled from the centre like the JSON
    ax.xaxis.set_major_formatter(lambda v, _: f"{v - size / 2:g}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v - size / 2:g}")
    ax.format_coord = lambda x, y: f"x={x - size / 2:.1f}  y={y - size / 2:.1f}"
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(INK2)

    if show_map:
        dist = grid.distance_map(world.robot.pos) / cfg.robot.forward_speed
        dist = np.where(np.isfinite(dist), dist, np.nan)
        ax.imshow(dist, origin="lower", extent=(0, grid.n * grid.cell, 0, grid.n * grid.cell),
                  cmap=_seq_cmap(), alpha=0.85, zorder=0)
    else:
        shade = np.where(grid.blocked, 1.0, np.nan)
        ax.imshow(shade, origin="lower", extent=(0, grid.n * grid.cell, 0, grid.n * grid.cell),
                  cmap="Greys", vmin=0, vmax=6, zorder=0)

    for xmin, ymin, xmax, ymax in world.rects:
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color=WALL, zorder=3))

    region = cfg.planner.valid_collect_region
    if region and any(max(box[:2]) <= 0 and min(box[2:]) >= size for box in region):
        region = None       # the whole field: nothing to show
    if region:
        # one shape made of all the boxes, so where they overlap is filled only once
        boxes = Path.make_compound_path(*[Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], closed=True)
                                          for x0, y0, x1, y1 in region])
        ax.add_patch(PathPatch(boxes, facecolor=REGION, alpha=0.3, lw=0,
                               zorder=3.5))     # over the grid and walls, under everything else

    target = world.planner.target
    ax.plot(*target, marker="*", ms=16, color=INK, zorder=4, linestyle="none")
    ax.annotate("target", target, xytext=(8, 8), textcoords="offset points", fontsize=8, color=INK)

    note = ("orange = ball (arrow = velocity, hatched = was knocked, dark ring = in the plan)\n"
            "blue = robot and planned path, thick edge = collector\n"
            "lerp = heading turns evenly along the leg, tangent = heading follows the path")
    if region:
        note += "    green = valid collect region"
    if show_map:
        note += "    travel-time map: darker = longer to reach from the robot"
    ax.set_xlabel(note, fontsize=7, color=INK2)


def draw_field_moving(ax, world: World, overlay=None) -> list:
    """Robot, balls, paths and the status text. Returns the artists."""
    from matplotlib.patches import Circle, Polygon
    cfg = world.cfg
    out = []
    trail = np.array(world.trail)
    out += ax.plot(trail[:, 0], trail[:, 1], color=INK2, lw=1, zorder=3.8)

    plan = world.plan
    planned = {}
    if plan is not None and plan.samples is not None:
        tau = world.t - world.plan_t0
        sm = plan.samples
        ahead = sm.t >= tau
        out += ax.plot(sm.xy[ahead, 0], sm.xy[ahead, 1], color=BLUE, lw=2, zorder=5)
        # how the heading turns on each leg, halfway along what is left of it
        for j, style in enumerate(plan.leg_style):
            part = np.flatnonzero(ahead & (sm.leg_idx == j))
            if len(part) < 2:
                continue
            mid = 0.5 * (sm.s[part[0]] + sm.s[part[-1]])
            spot = [float(np.interp(mid, sm.s, sm.xy[:, k])) for k in (0, 1)]
            out.append(ax.annotate(style, spot, ha="center", va="center", fontsize=9, color="black", zorder=10))
        planned = {b: (i + 1, c) for i, (b, _, c) in enumerate(plan.collected)}
    if overlay is not None and overlay.samples is not None:
        out += ax.plot(overlay.samples.xy[:, 0], overlay.samples.xy[:, 1], color=AQUA, lw=2, ls="--", zorder=6)

    r = cfg.ball.radius
    for b in world.balls:
        if b.state == "collected":
            out.append(ax.add_patch(Circle(b.pos, r, facecolor="none", edgecolor=REJECTED, lw=1, zorder=4)))
            continue
        knocked = b.knocks > 0
        out.append(ax.add_patch(Circle(b.pos, r, facecolor="white" if knocked else ORANGE,
                            edgecolor=INK if b.id in planned else ORANGE,
                            lw=2 if b.id in planned else 1.5, hatch="xxx" if knocked else None, zorder=7)))
        speed = float(np.hypot(*b.vel))
        if speed > 0.5:
            out.append(ax.annotate("", xy=b.pos + b.vel * ARROW_SECONDS, xytext=b.pos,
                                   arrowprops=dict(arrowstyle="->", color=INK2, lw=1), zorder=7))
        label = str(b.id)
        if b.id in planned:
            label += f"  #{planned[b.id][0]}  conf {planned[b.id][1]:.2f}"
        out.append(ax.annotate(label, b.pos, xytext=(5, 5), textcoords="offset points",
                               fontsize=8, color=INK, zorder=9))

    corners = geo.robot_corners(world.robot.pos, world.robot.heading, cfg.robot.length, cfg.robot.width)
    out.append(ax.add_patch(Polygon(corners, closed=True, facecolor=BLUE, alpha=0.25, edgecolor=BLUE, lw=1.5, zorder=8)))
    out += ax.plot(corners[:2, 0], corners[:2, 1], color=INK, lw=4, solid_capstyle="butt", zorder=9)  # the collector

    left = cfg.scenario.max_time - world.t
    bits = [f"t = {world.t:.2f} s", f"time left {left:.2f} s", f"held {world.held}/{cfg.robot.capacity}"]
    if world.result is not None:
        bits.append(f"plan {world.result.compute_ms:.0f} ms")
        bits.append("order " + order_label(plan.order))
        if world.committed:
            bits.append("committed")
    if world.finished:
        bits.append("FINISHED" if world.reached_target else "TIMED OUT")
    second = f"refinement {'on' if cfg.planner.refine else 'off'} (t)"
    if world.plan is not None:
        # the plan's time counts from when it was made
        second += f"    planned arrival at {world.plan_t0 + world.plan.total_time:.2f} s"
    # not ax.set_title: this changes every frame, the axes around it do not
    out.append(ax.annotate("    ".join(bits) + "\n" + second, (0, 1), xycoords="axes fraction", xytext=(0, 6),
                           textcoords="offset points", va="bottom", fontsize=10, color=INK, zorder=9))
    return out


# --------------------------------------------------------------------------
# ranked plan chart
# --------------------------------------------------------------------------
def draw_rows(ax, world: World, selected: int | None = None) -> list:
    """Stacked bar per candidate order (one block per leg). Returns the rows so
    a click can be mapped back to a candidate."""
    ax.clear()
    _style(ax, "Candidate orders (best first); each block is one leg")
    res = world.result
    if res is None or not res.rows:
        return []
    rows = res.rows
    time_left = world.cfg.scenario.max_time - world.plan_t0
    xmax = max(time_left * 1.15, max(sum(r["leg_times"]) for r in rows) * 1.02, 1.0)
    for i, row in enumerate(rows):
        y = -i
        left = 0.0
        ok = row["valid"] is True
        for j, w in enumerate(row["leg_times"]):
            colour = LEG_RAMP[min(j, len(LEG_RAMP) - 1)] if ok else REJECTED
            ax.barh(y, w, left=left, height=0.62, color=colour, edgecolor="white", linewidth=2)
            left += w
        text = f"conf {row['conf']:.2f}   {row['time']:.2f} s   {row['status']}"
        ax.text(xmax * 1.03, y, text, va="center", ha="left", fontsize=7,
                color=INK if row["status"].startswith("chosen") else INK2,
                fontweight="bold" if row["status"].startswith("chosen") else "normal")
        if selected == i:
            ax.plot([0, 0], [y - 0.4, y + 0.4], color=AQUA, lw=5, solid_capstyle="butt")
    ax.axvline(time_left, color=INK, lw=1.2, ls="--")
    ax.text(time_left, 0.75, "time left", fontsize=7, color=INK, ha="center", va="bottom")
    ax.set_yticks([-i for i in range(len(rows))], [order_label(r["order"]) for r in rows], fontsize=7)
    ax.set_ylim(-len(rows) + 0.3, 1.3)
    ax.set_xlim(0, xmax * 1.6)
    ax.set_xlabel("seconds from the moment of planning (grey = rejected or only estimated)", fontsize=7, color=INK2)
    return rows


# --------------------------------------------------------------------------
# speed profile
# --------------------------------------------------------------------------
def draw_profile_static(ax, world: World) -> None:
    ax.clear()
    _style(ax, "Planned speed and what limits it")
    plan = world.plan
    if plan is None or plan.samples is None or plan.caps is None:
        return
    sm = plan.samples
    top = float(np.max(world.cfg.robot.speed_val)) * 1.25
    series = [("direction table", "direction", ORANGE), ("spin", "spin", AQUA),
              ("cornering", "corner", YELLOW), ("spin accel", "spin_accel", MAGENTA)]
    for name, key, colour in series:
        ax.plot(sm.s, np.minimum(plan.caps[key], top * 2), color=colour, lw=1.3, label=name + " cap")
    ax.plot(sm.s, sm.v, color=BLUE, lw=2.5, label="planned speed")
    for t_end in plan.leg_end_time[:-1]:
        ax.axvline(float(np.interp(t_end, sm.t, sm.s)), color=GRID, lw=1)
    ax.set_ylim(0, top * 1.3)   # headroom for the legend
    ax.set_xlim(float(sm.s[0]), float(sm.s[-1]) if sm.s[-1] > sm.s[0] else 1.0)
    ax.set_xlabel("distance along the path (in); dotted = robot now, grey = pickups", fontsize=7, color=INK2)
    ax.set_ylabel("in/s", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))


def draw_profile_moving(ax, world: World) -> list:
    """The dotted line at the robot's current place. Returns the artists."""
    plan = world.plan
    if plan is None or plan.samples is None or plan.caps is None:
        return []
    sm = plan.samples
    return [ax.axvline(float(np.interp(world.t - world.plan_t0, sm.t, sm.s)), color=INK, lw=1, ls=":")]


# --------------------------------------------------------------------------
# refinement grid
# --------------------------------------------------------------------------
def draw_refinement_grid(fig, world: World):
    """Pixel grid of total plan time over approach angle x handle length for
    the next ball in the plan."""
    res = world.result
    fig.clear()
    ax = fig.add_subplot(111)
    if res is None:
        return None
    plan = res.plan
    balls = [b for b in plan.order if b in res.ctx.tracks]
    if not balls:
        ax.text(0.5, 0.5, "No ball left to tune in the current plan", ha="center", va="center",
                color=INK, transform=ax.transAxes)
        ax.set_axis_off()
        return None
    ball = balls[0]
    angles, handles, grid = world.planner.refinement_grid(res.ctx, plan, ball)
    deg = np.degrees(angles)
    da = deg[1] - deg[0]
    dh = handles[1] - handles[0]
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap=_seq_cmap(),
                   extent=(deg[0] - da / 2, deg[-1] + da / 2, handles[0] - dh / 2, handles[-1] + dh / 2))
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("total plan time (s); grey = invalid", fontsize=8, color=INK2)
    pts = [(math.degrees(t[ball].angle), t[ball].handle) for _, t, _ in plan.trace if ball in t]
    if pts:
        px, py = zip(*pts)
        ax.plot(px, py, color=INK, lw=1.2, marker="o", ms=4, mfc="white", mec=INK)
        ax.plot(px[0], py[0], marker="s", ms=8, mfc="white", mec=INK, linestyle="none", label="refinement start")
        ax.plot(px[-1], py[-1], marker="*", ms=14, mfc=ORANGE, mec=INK, linestyle="none", label="refinement end")
    else:
        tn = plan.tune.get(ball)
        if tn is not None:
            ax.plot(math.degrees(tn.angle), tn.handle, marker="*", ms=14, mfc=ORANGE, mec=INK,
                    linestyle="none", label="current")
    ax.legend(fontsize=8, frameon=True, loc="upper right")
    ax.set_xlabel("approach direction offset (deg)", fontsize=9, color=INK2)
    ax.set_ylabel("curve handle length (scale)", fontsize=9, color=INK2)
    ax.set_title(f"Refinement grid for ball {ball} in order {order_label(plan.order)}",
                 loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=INK2, labelsize=8)
    return ball


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------
def layout(fig, viewer) -> tuple:
    """(Re)build the axes: (field, bar graph, speed chart). A chart that is
    switched off is None, and the other panels take its space."""
    fig.clear()
    shown = [viewer.show_bar_graph, viewer.show_speed_chart]
    if not any(shown):
        fig.set_size_inches(8.4, 8.8, forward=True)
        gs = fig.add_gridspec(1, 1, left=0.06, right=0.98, top=0.93, bottom=0.08)
        return fig.add_subplot(gs[0, 0]), None, None
    fig.set_size_inches(15, 8.2, forward=True)
    gs = fig.add_gridspec(sum(shown), 2, width_ratios=[1.15, 1.0], height_ratios=[1.25, 1.0][:sum(shown)],
                          left=0.04, right=0.985, top=0.93, bottom=0.08, wspace=0.22, hspace=0.3)
    field = fig.add_subplot(gs[:, 0])
    bars = fig.add_subplot(gs[0, 1]) if shown[0] else None
    speed = fig.add_subplot(gs[-1, 1]) if shown[1] else None
    return field, bars, speed


def make_figure(plt, viewer):
    fig = plt.figure(facecolor="white")
    return fig, layout(fig, viewer)


def draw_moving(axes, world: World, overlay=None) -> list:
    artists = draw_field_moving(axes[0], world, overlay)
    if axes[2] is not None:
        artists += draw_profile_moving(axes[2], world)
    return artists


def draw_all(axes, world: World, overlay=None, show_map: bool = False, selected=None) -> None:
    """Everything at once, for a single picture."""
    draw_field_static(axes[0], world, show_map)
    if axes[1] is not None:
        draw_rows(axes[1], world, selected)
    if axes[2] is not None:
        draw_profile_static(axes[2], world)
    draw_moving(axes, world, overlay)


class App:
    def __init__(self, cfg_path: str, speed: float = 1.0):
        import matplotlib.pyplot as plt
        self.plt = plt
        # matplotlib has its own shortcuts on some of the keys used here
        for name in [n for n in plt.rcParams if n.startswith("keymap.")]:
            plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in ("left", "right", "r", "l", "g", "v")]
        self.cfg_path = cfg_path
        self.world = World(config.load(cfg_path))
        self.speed = speed
        self.paused = False
        self.show_map = False
        self.overlay = None
        self.selected = None
        self.rows: list = []
        self.fig, self.axes = make_figure(plt, self.world.cfg.viewer)
        self.grid_fig = None
        self.moving: list = []        # artists redrawn on every frame
        self.background = None        # picture of everything else; None = out of date
        self.field_key = self.chart_key = None      # what the static parts were drawn from
        self.fig.canvas.mpl_connect("draw_event", self.on_draw)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.history = collections.deque(maxlen=6000)   # (snapshot, self.start) per sim step, for stepping back
        self.start: dict = {}     # ball id -> (pos, vel) at the start of the run, edits included
        self.keep_edit([b.id for b in self.world.balls])
        self.rng = np.random.default_rng()      # for the randomize key; different every time
        self.drag_id = None       # ball being dragged; the sim holds still meanwhile
        self.drag_moved = False
        self.drag_vel = False     # this drag sets the ball's velocity instead of moving it
        self.v_down = False
        self.v_up_at = -1.0
        self.frame_dt = 0.05
        self.timer = self.fig.canvas.new_timer(interval=int(self.frame_dt * 1000))
        self.timer.add_callback(self.tick)

    def redraw(self) -> None:
        """Show the current state. The static parts are drawn again only if
        what they show has changed; otherwise the moving parts are painted over
        a saved picture of them, which is many times faster."""
        w = self.world
        # the travel-time map starts at the robot, so it changes as that moves
        field_key = (w.cfg, self.show_map, tuple(w.robot.pos) if self.show_map else None)
        if self._changed(self.field_key, field_key):
            self.field_key = field_key
            self._forget_moving()
            draw_field_static(self.axes[0], w, self.show_map)
            self.background = None
        chart_key = (w.cfg, w.result, self.selected)
        if self._changed(self.chart_key, chart_key):
            self.chart_key = chart_key
            self._forget_moving()
            if self.axes[1] is not None:
                self.rows = draw_rows(self.axes[1], w, self.selected)
                self.background = None
            if self.axes[2] is not None:
                draw_profile_static(self.axes[2], w)
                self.background = None

        self._forget_moving()
        self.moving = draw_moving(self.axes, w, self.overlay)
        if self.drag_id is not None and self.drag_vel:
            ball = next((b for b in w.balls if b.id == self.drag_id), None)
            if ball is not None:
                speed = float(np.hypot(*ball.vel))
                self.moving.append(self.axes[0].annotate(
                    f"{speed / INCHES_PER_METRE:.2f} m/s ({speed:.0f} in/s)", ball.pos,
                    xytext=(5, -16), textcoords="offset points", fontsize=9, color=INK, zorder=10))
        canvas = self.fig.canvas
        if canvas.supports_blit:
            for a in self.moving:
                a.set_animated(True)      # leaves them out of the full draw; on_draw adds them
        if self.background is None or not canvas.supports_blit:
            canvas.draw_idle()
            return
        canvas.restore_region(self.background)
        self._paint_moving()
        canvas.blit(self.fig.bbox)

    @staticmethod
    def _changed(old, new) -> bool:
        # compared by identity first: configs and plans hold arrays, which have no plain ==
        return old is None or any(a is not b and (not isinstance(b, (bool, int, tuple)) or a != b)
                                  for a, b in zip(old, new))

    def _forget_moving(self) -> None:
        for a in self.moving:
            a.remove()
        self.moving = []

    def _paint_moving(self) -> None:
        for a in sorted(self.moving, key=lambda a: a.get_zorder()):
            a.axes.draw_artist(a)

    def on_draw(self, event) -> None:
        """After any full draw (also a resize, zoom or pan): save the static
        picture, then add the moving parts."""
        canvas = self.fig.canvas
        if not canvas.supports_blit or canvas.is_saving():
            return
        self.background = canvas.copy_from_bbox(self.fig.bbox)
        self._paint_moving()

    def relayout(self) -> None:
        """Rebuild the panels after the viewer options changed."""
        self._forget_moving()
        self.axes = layout(self.fig, self.world.cfg.viewer)
        self.rows = []
        self.field_key = self.chart_key = self.background = None

    def advance(self, seconds: float) -> None:
        steps = max(1, int(round(seconds / self.world.cfg.sim.dt)))
        before = self.world.result
        for _ in range(steps):
            if self.world.finished:
                break
            self.history.append((self.world.snapshot(), self.start))
            if not self.world.step():
                break
        if self.world.result is not before:
            self.overlay, self.selected = None, None

    def rewind(self, steps: int) -> None:
        before = self.world.result
        for _ in range(steps):
            if not self.history:
                break
            snap, self.start = self.history.pop()     # stepping back past an edit undoes it
            self.world.restore(snap)
        if self.world.result is not before:
            self.overlay, self.selected = None, None

    def keep_edit(self, ids) -> None:
        """Carry an edit of these balls over to the layout the r key restores.
        The other balls keep the place they had at the start of the run."""
        now = {b.id: (b.pos.copy(), b.vel.copy()) for b in self.world.free_balls()}
        start = {i: ball for i, ball in self.start.items() if i not in ids}
        start.update((i, now[i]) for i in ids if i in now)      # not in now: removed
        self.start = start

    def back_to_start(self) -> None:
        """The robot at its start position and the balls in their edited layout."""
        w = self.world
        self.history.clear()
        w.reset()
        w.balls = [SimBall(i, pos.copy(), vel.copy()) for i, (pos, vel) in sorted(self.start.items())]
        w.replan()

    def tick(self) -> None:
        if not self.paused and not self.world.finished and self.drag_id is None:
            self.advance(self.frame_dt * self.speed)
            self.redraw()

    def on_key_release(self, event) -> None:
        if event.key in ("v", "V"):
            self.v_down, self.v_up_at = False, time.monotonic()

    def v_held(self) -> bool:
        # a held key can repeat as quick release / press pairs, so a release
        # only counts once it has lasted a moment
        return self.v_down or time.monotonic() - self.v_up_at < 0.08

    def on_key(self, event) -> None:
        w = self.world
        if event.key in ("v", "V"):
            self.v_down = True
            return
        if event.key == " ":
            self.paused = not self.paused
        elif event.key in ("right", "shift+right"):
            self.paused = True
            self.advance(w.cfg.sim.dt * (10 if "shift" in event.key else 1))
        elif event.key in ("left", "shift+left"):
            self.paused = True
            self.rewind(10 if "shift" in event.key else 1)
        elif event.key == "r":
            self.back_to_start()
            self.overlay, self.selected = None, None
        elif event.key in ("R", "shift+r", "shift+R"):
            self.history.clear()
            w.reset()
            w.replan()
            self.start = {}
            self.keep_edit([b.id for b in w.balls])
            self.overlay, self.selected = None, None
        elif event.key == "l":
            try:
                shown = w.cfg.viewer
                w.apply_config(config.load(self.cfg_path))
                if w.cfg.viewer != shown:
                    self.relayout()
                print("reloaded", self.cfg_path)
            except Exception as exc:  # keep the window alive on a typo in the JSON
                print("reload failed:", exc)
        elif event.key == "t":
            w.set_refine(not w.cfg.planner.refine)
            self.overlay, self.selected = None, None
        elif event.key == "b":
            free = [b.id for b in w.free_balls()]
            # collected balls are back at their old places after r
            taken = [pos for i, (pos, _) in self.start.items() if i not in free]
            if self.drag_id is not None or not w.randomize_balls(self.rng, taken):
                return
            self.keep_edit(free)
            self.overlay, self.selected = None, None
        elif event.key == "m":
            self.show_map = not self.show_map
        elif event.key == "g":
            if self.grid_fig is None or not self.plt.fignum_exists(self.grid_fig.number):
                self.grid_fig = self.plt.figure(figsize=(7.5, 5), facecolor="white")
            draw_refinement_grid(self.grid_fig, w)
            self.grid_fig.tight_layout()
            self.grid_fig.canvas.draw_idle()
            self.grid_fig.show()
        elif event.key == "e":
            if w.plan is not None:
                with open("plan_export.json", "w") as fh:
                    json.dump(w.plan.export(w.cfg.planner.target_spacing, w.cfg.field.size), fh, indent=1)
                print("wrote plan_export.json")
        else:
            return
        self.redraw()

    def on_field_press(self, event) -> None:
        w = self.world
        pos = (event.xdata, event.ydata)
        ball = w.ball_at(pos)
        if event.button == 3:
            if ball is not None and w.remove_ball(ball.id):
                self.keep_edit([ball.id])
        elif event.button == 1:
            if ball is not None:
                self.drag_id, self.drag_moved, self.drag_vel = ball.id, False, self.v_held()
                return
            if self.v_held():
                return      # missed the ball: do not drop a new one
            ball = w.add_ball(pos)
            if ball is not None:
                self.keep_edit([ball.id])
        else:
            return
        self.overlay, self.selected = None, None
        self.redraw()

    def on_motion(self, event) -> None:
        if self.drag_id is None or event.inaxes is not self.axes[0] or event.xdata is None:
            return
        mouse = np.array([event.xdata, event.ydata])
        if self.drag_vel:
            ball = next((b for b in self.world.balls if b.id == self.drag_id), None)
            if ball is None:
                return
            arrow = mouse - ball.pos
            if float(np.hypot(*arrow)) < self.world.cfg.ball.radius:
                arrow = np.zeros(2)      # let go on the ball itself: stop it
            changed = self.world.set_ball_velocity(self.drag_id, arrow / ARROW_SECONDS, replan=False)
        else:
            changed = self.world.move_ball(self.drag_id, mouse, replan=False)
        if changed:
            self.drag_moved = True
            self.redraw()

    def on_release(self, event) -> None:
        if self.drag_id is None:
            return
        ball_id, self.drag_id = self.drag_id, None
        if self.drag_moved:
            self.world.balls_edited()
            self.keep_edit([ball_id])
            self.overlay, self.selected = None, None
            self.redraw()

    def on_click(self, event) -> None:
        if self.fig.canvas.toolbar is not None and self.fig.canvas.toolbar.mode:
            return  # zoom / pan tool is active
        if event.inaxes is self.axes[0] and event.xdata is not None:
            self.on_field_press(event)
            return
        if event.inaxes is not self.axes[1] or event.ydata is None:
            return
        i = int(round(-event.ydata))
        if 0 <= i < len(self.rows) and self.rows[i]["plan"] is not None:
            self.selected = i
            self.overlay = self.rows[i]["plan"]
        else:
            self.selected, self.overlay = None, None
        self.redraw()

    def run(self) -> None:
        self.world.replan()
        self.redraw()
        self.timer.start()
        self.plt.show()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--save", help="write one frame to this PNG instead of opening a window")
    ap.add_argument("--grid", help="write the refinement grid to this PNG instead of opening a window")
    ap.add_argument("--at", type=float, default=0.0, help="sim time for --save / --grid")
    ap.add_argument("--map", action="store_true", help="show the travel-time map in --save")
    args = ap.parse_args(argv)

    if args.save or args.grid:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        world = World(config.load(args.config))
        world.replan()
        while world.t < args.at and world.step():
            pass
        if args.save:
            fig, axes = make_figure(plt, world.cfg.viewer)
            draw_all(axes, world, show_map=args.map)
            fig.savefig(args.save, dpi=110)
            print("saved", args.save)
        if args.grid:
            fig = plt.figure(figsize=(7.5, 5), facecolor="white")
            draw_refinement_grid(fig, world)
            fig.tight_layout()
            fig.savefig(args.grid, dpi=110)
            print("saved", args.grid)
        return

    App(args.config, args.speed).run()


if __name__ == "__main__":
    main()
