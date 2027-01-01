"""Ball-collection planner.

Pipeline for one call to Planner.plan():

 1. Predict every ball's motion (BallTrack). Balls are only aimed at where they
    are inside valid_collect_region. The others are still tracked, because the
    robot can bump into them or scoop them up, but are worth nothing.
 2. Coarse search: enumerate every order of up to (capacity - held) balls with
    a cheap time estimate (route length at forward speed plus turn penalties),
    aiming at each moving ball's predicted intercept point.
 3. Full evaluation of the best few orders: build Bezier curves through the
    pickup points, compute the real speed profile, and step along it to see
    which balls the robot body touches (collected through the front, or
    knocked). Orders that hit a wall, miss or knock a ball they wanted, or take
    longer than the time left are rejected.
 4. Refinement of the top orders: per ball, tune the approach direction, the
    curve handle length and the heading offset with a halving step search.
 5. Rank by confidence sum (in steps of confidence_resolution), then by time.

The output is a Plan: Bezier curves with speed and heading targets keyed by the
Bezier parameter t, plus dense timed samples that the sim follows.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import geometry as geo
from .ballmodel import BallTrack
from .config import Config
from .grid import Grid
from .profile import compute_profile, straight_line_time


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
@dataclass
class RobotState:
    pos: np.ndarray
    heading: float
    vel: np.ndarray
    omega: float = 0.0     # heading rate, rad/s


@dataclass
class BallObs:
    id: int
    pos: np.ndarray
    vel: np.ndarray


@dataclass
class Tune:
    """The numbers refinement adjusts for one ball."""
    angle: float = 0.0     # rotation of the approach direction (rad)
    handle: float = 1.0    # scale on the Bezier handle length at the ball
    heading: float = 0.0   # heading offset from the approach direction (rad)
    face_path: bool = False # leg ending here: snap to the path tangent and follow it (else one even turn)

    def copy(self) -> "Tune":
        return Tune(self.angle, self.handle, self.heading, self.face_path)


@dataclass
class Samples:
    """Dense timed samples of a path. t is seconds from 'now'."""
    xy: np.ndarray
    tangent: np.ndarray
    heading: np.ndarray       # unwrapped
    v: np.ndarray
    t: np.ndarray
    s: np.ndarray
    curve_idx: np.ndarray
    curve_t: np.ndarray
    leg_idx: np.ndarray

    def state_at(self, tau: float) -> RobotState:
        tau = min(max(tau, float(self.t[0])), float(self.t[-1]))
        x = np.interp(tau, self.t, self.xy[:, 0])
        y = np.interp(tau, self.t, self.xy[:, 1])
        h = float(np.interp(tau, self.t, self.heading))
        v = float(np.interp(tau, self.t, self.v))
        tx = np.interp(tau, self.t, self.tangent[:, 0])
        ty = np.interp(tau, self.t, self.tangent[:, 1])
        return RobotState(np.array([x, y]), h, geo.unit([tx, ty]) * v)

    @staticmethod
    def concat(a: "Samples", b: "Samples") -> "Samples":
        """a followed by b; b's curve and leg numbers continue after a's."""
        dc = int(a.curve_idx[-1]) + 1
        dl = int(a.leg_idx[-1]) + 1
        return Samples(
            xy=np.vstack([a.xy, b.xy]), tangent=np.vstack([a.tangent, b.tangent]),
            heading=np.concatenate([a.heading, b.heading + _unwrap_offset(a.heading[-1], b.heading[0])]),
            v=np.concatenate([a.v, b.v]), t=np.concatenate([a.t, b.t]),
            s=np.concatenate([a.s, b.s + a.s[-1]]),
            curve_idx=np.concatenate([a.curve_idx, b.curve_idx + dc]),
            curve_t=np.concatenate([a.curve_t, b.curve_t]),
            leg_idx=np.concatenate([a.leg_idx, b.leg_idx + dl]))


def _unwrap_offset(prev: float, nxt: float) -> float:
    """Multiple of 2pi to add to `nxt` so it continues from `prev` without a jump."""
    return float(prev + geo.wrap(nxt - prev) - nxt)


@dataclass
class Plan:
    order: tuple
    valid: bool = False
    reason: str = ""
    late: bool = False              # only for the go-straight-to-target fallback
    total_time: float = math.inf
    conf: float = 0.0
    tier: int = 0
    collected: list = field(default_factory=list)   # (ball id, time, confidence)
    knocked: list = field(default_factory=list)     # (ball id, time, sample index)
    contact_time: dict = field(default_factory=dict)
    no_room: set = field(default_factory=set)       # balls outside the region on this route that there is no space for
    swap: set = field(default_factory=set)          # balls outside the region taken in place of a slower one inside
    curves: list = field(default_factory=list)
    curve_leg: list = field(default_factory=list)
    leg_ball: list = field(default_factory=list)    # ball id per leg, None for the target leg
    leg_style: list = field(default_factory=list)   # how the heading turns on each leg: "lerp" (evenly) or "tangent"
    leg_end_time: list = field(default_factory=list)
    samples: Samples | None = None
    caps: dict | None = None
    tune: dict = field(default_factory=dict)
    mode: str = "bisector"
    extra_vias: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)       # refinement steps, for the viewer
    frozen_curves: int = 0

    @property
    def n_wanted(self) -> int:
        """Balls collected inside the valid collect region (others are worth 0)."""
        return sum(1 for _, _, c in self.collected if c > 0)

    @property
    def key(self):
        if not self.valid:
            return (math.inf, math.inf)
        return (-self.tier, self.total_time)

    @property
    def leg_times(self) -> list[float]:
        out, prev = [], 0.0
        for t in self.leg_end_time:
            out.append(t - prev)
            prev = t
        return out

    def export(self, target_spacing: float, field_size: float) -> dict:
        """The path in the form the robot follows: cubic Bezier curves, each with
        speed targets and heading targets keyed by the Bezier parameter t.
        Positions are in inches from the centre of the field, as in the JSON."""
        sm = self.samples
        half = field_size / 2.0
        out = []
        for ci, curve in enumerate(self.curves):
            idx = np.flatnonzero(sm.curve_idx == ci)
            if len(idx) == 0:
                continue
            ts = sm.curve_t[idx].tolist()
            ii = idx.tolist()
            # the joint with the previous curve is this curve's t = 0
            if ii[0] > 0 and ts[0] > 1e-9 and sm.curve_idx[ii[0] - 1] == ci - 1:
                ii.insert(0, ii[0] - 1)
                ts.insert(0, 0.0)
            keep = [0]
            for j in range(1, len(ii) - 1):
                if sm.s[ii[j]] - sm.s[ii[keep[-1]]] >= target_spacing:
                    keep.append(j)
            if len(ii) > 1:
                keep.append(len(ii) - 1)
            out.append({
                "leg": int(self.curve_leg[ci]),
                "control_points": [[x - half, y - half] for x, y in curve.control_points()],
                "velocity_targets": [[round(ts[j], 4), round(float(sm.v[ii[j]]), 3)] for j in keep],
                "heading_targets_deg": [[round(ts[j], 4), round(math.degrees(float(sm.heading[ii[j]])), 2)]
                                        for j in keep],
            })
        return {"order": list(self.order), "total_time": self.total_time,
                "confidence": self.conf, "curves": out}


@dataclass
class FrozenLeg:
    """The rest of the leg the robot is committed to. The planner keeps it as
    is and only plans what comes after it."""
    ball_id: int
    samples: Samples
    curves: list
    conf: float = 1.0
    free: list = field(default_factory=list)   # other balls this leg collects: (ball id, time, confidence)
    style: str = "lerp"                        # its entry in Plan.leg_style

    @property
    def count(self) -> int:
        """Balls collected by the end of this leg."""
        return 1 + len(self.free)

    @property
    def total_conf(self) -> float:
        return self.conf + sum(c for _, _, c in self.free)


@dataclass
class PlanResult:
    plan: Plan
    rows: list            # ranked candidates for the plan chart
    compute_ms: float
    ctx: "_Ctx"
    n_orders: int = 0
    n_evals: int = 0
    stage_ms: dict = field(default_factory=dict)   # enumerate / evaluate / refine / other


@dataclass
class _Ctx:
    start: RobotState
    tracks: dict
    held: int
    time_left: float
    t_offset: float = 0.0
    frozen: FrozenLeg | None = None
    cache: dict = field(default_factory=dict)   # leg geometry, for one planning call
    still_xy: np.ndarray | None = None          # ball positions, if no ball is moving

    def __post_init__(self):
        if self.tracks and not any(tr.moving for tr in self.tracks.values()):
            self.still_xy = np.array([tr.pos0 for tr in self.tracks.values()])

    @property
    def start_held(self) -> int:
        """Balls on board where planning starts (after the frozen leg, if any)."""
        return self.held + (self.frozen.count if self.frozen else 0)

    @property
    def start_conf(self) -> float:
        return self.frozen.total_conf if self.frozen else 0.0


# --------------------------------------------------------------------------
# planner
# --------------------------------------------------------------------------
_FEASIBLE_OFFSETS = [0.0]
_MISS = object()
_WALL_GAP = 0.1       # in, how close the planned path may bring the robot to a wall
_LATE_RESCUE = 1.5    # s, an order this much too late is still tried in the other mode
_REFINE_GAIN = 0.3    # s, roughly what refinement saves on a plan
_STEPS: dict = {}


def _ease(s: np.ndarray, begin: float, length: float, ramp_dist: float, ramp_in: bool) -> np.ndarray:
    """0 before `begin`, 1 after begin + length, rising at an even rate between
    with short ramps at the ends (ramp_in False: already turning, no first ramp)."""
    u = np.minimum(np.maximum((s - begin) / length, 0.0), 1.0)
    ramp = min(ramp_dist / length, 1.0 / 3.0)
    rate = np.minimum(1.0, (1.0 - u) / ramp)
    if ramp_in:
        rate = np.minimum(rate, u / ramp)
    rate = np.maximum(rate, 0.0)
    frac = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * (u[1:] - u[:-1]))])
    return frac / frac[-1] if frac[-1] > 1e-12 else (u >= 1.0).astype(float)


def _unit_steps(n: int) -> np.ndarray:
    """np.linspace(0, 1, n + 1), kept so it is not rebuilt for every curve."""
    ts = _STEPS.get(n)
    if ts is None:
        ts = _STEPS[n] = np.linspace(0.0, 1.0, n + 1)
        ts.setflags(write=False)
    return ts
for _k in range(1, 9):
    _FEASIBLE_OFFSETS += [math.radians(22.5 * _k), -math.radians(22.5 * _k)]
_FEASIBLE_OFFSETS = _FEASIBLE_OFFSETS[:-1]  # +180 and -180 are the same


class Planner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.p = cfg.planner
        self.robot = cfg.robot
        self.rects = cfg.field.rects()
        self.field_size = cfg.field.size
        self.target = np.array([cfg.scenario.target_x, cfg.scenario.target_y])
        # Half-diagonal, so a free cell is safe at any heading. Pickup points
        # closer to a wall than this are allowed if the exact body check passes.
        inflate = self.robot.half_diagonal + self.p.wall_margin
        self.grid = Grid(self.field_size, self.rects, self.p.grid_size, inflate)
        self.grid.warm_up()
        self.half_l = self.robot.length / 2
        self.half_w = self.robot.width / 2
        self.radius = cfg.ball.radius
        self.standoff = self.half_l + self.radius - self.p.overdrive
        # the planner only counts on a pickup that is inside the real limits by a margin
        self.plan_intake_angle = max(self.robot.intake_angle - self.p.intake_angle_margin, math.radians(5.0))
        self._dist_cache: dict = {}
        self.n_evals = 0

    # ---- small helpers -----------------------------------------------------
    def wall_gap(self, xy: np.ndarray, heading: np.ndarray) -> np.ndarray:
        """Gap in inches between the robot rectangle and the nearest wall or
        field edge for each pose; negative if they overlap. Exact for touching
        or not, and never more than the true distance."""
        xy = np.atleast_2d(xy)
        heading = np.atleast_1d(heading)
        hl, hw = self.half_l, self.half_w
        x, y = xy[:, 0], xy[:, 1]
        c, s = np.cos(heading), np.sin(heading)
        ac, as_ = np.abs(c), np.abs(s)
        ex, ey = ac * hl + as_ * hw, as_ * hl + ac * hw      # half extents along the field axes
        size = self.field_size
        half = 0.5 * size
        gap = half - np.maximum(np.abs(x - half) + ex, np.abs(y - half) + ey)
        for xmin, ymin, xmax, ymax in self.rects:
            # two rectangles are apart if they are apart along the direction
            # of any of their sides
            wx, wy = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin)
            dx, dy = 0.5 * (xmin + xmax) - x, 0.5 * (ymin + ymax) - y
            field_axes = np.maximum(np.abs(dx) - ex - wx, np.abs(dy) - ey - wy)
            robot_axes = np.maximum(np.abs(c * dx + s * dy) - hl - ac * wx - as_ * wy,
                                    np.abs(c * dy - s * dx) - hw - as_ * wx - ac * wy)
            gap = np.minimum(gap, np.maximum(field_axes, robot_axes))
        return gap

    def body_hits_wall(self, xy: np.ndarray, heading: np.ndarray) -> np.ndarray:
        """For each pose, True if the robot rectangle leaves the field or
        overlaps a wall. Only looks at the poses given; for a path use
        path_hits_wall."""
        return self.wall_gap(xy, heading) < -1e-6

    def path_hits_wall(self, xy: np.ndarray, heading: np.ndarray) -> bool:
        """True if the robot comes within _WALL_GAP of a wall anywhere along a
        sampled path, including between the samples."""
        gap = self.wall_gap(xy, heading)
        # a robot that starts closer than that may stay as close, not closer
        limit = min(_WALL_GAP, float(gap[0]) - 1e-6)
        if (gap < limit).any():
            return True
        if len(gap) < 2:
            return False
        # No point of the body moves further than this between two samples. If
        # that is less than the gaps at both ends it cannot reach a wall.
        dxy, dh = xy[1:] - xy[:-1], heading[1:] - heading[:-1]
        travel = np.hypot(dxy[:, 0], dxy[:, 1]) + self.robot.half_diagonal * np.abs(dh)
        close = np.flatnonzero(gap[:-1] + gap[1:] < travel + 2.0 * max(limit, 0.0))
        if len(close) == 0:
            return False
        n = np.ceil(travel[close] / (2.0 * _WALL_GAP)).astype(int)
        seg = np.repeat(close, n)
        f = np.concatenate([np.arange(k) / k for k in n])
        return bool((self.wall_gap(xy[seg] + f[:, None] * dxy[seg], heading[seg] + f * dh[seg]) < limit).any())

    def _dist(self, a, b) -> float:
        key = (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2))
        d = self._dist_cache.get(key)
        if d is None:
            d = self.grid.route_length(a, b)
            if len(self._dist_cache) > 200000:
                self._dist_cache.clear()
            self._dist_cache[key] = d
        return d

    # ---- 1. coarse order search ------------------------------------------
    def _enumerate(self, ctx: _Ctx):
        """Every order of up to (capacity - held) balls, with a cheap time
        estimate. Returns dicts: order, conf, time, leg_times, guess."""
        v = self.robot.forward_speed
        a = self.robot.forward_accel
        speed0 = float(np.hypot(*ctx.start.vel))
        start_over = 0.5 * (v / a) * max(0.0, 1.0 - speed0 / v)
        stop_over = 0.5 * (v / a)
        budget = ctx.time_left * self.p.coarse_time_slack
        max_len = max(0, self.robot.capacity - ctx.start_held)
        if self.p.strategy == "greedy":
            max_len = min(max_len, 1)
        ids = [b for b, tr in ctx.tracks.items() if tr.ever_in_region()]
        tracks = ctx.tracks
        dist, hypot, isfinite = self._dist, math.hypot, math.isfinite
        conf_len = self.p.confidence_scale
        half_va = 0.5 * v / a
        tx, ty = float(self.target[0]), float(self.target[1])
        still = {b: tr.at_xy(0.0) for b, tr in tracks.items() if not tr.moving}
        hop: dict = {}    # (from ball, to ball or None for the target) -> distance and direction
        out = []

        def link(src, x, y, dst, qx, qy):
            """Route length and straight direction between two points; looked up
            by ball number when both ends stay put."""
            fixed = src in still and (dst is None or dst in still)
            if fixed and (src, dst) in hop:
                return hop[(src, dst)]
            d = dist((x, y), (qx, qy))
            dx, dy = qx - x, qy - y
            n = hypot(dx, dy)
            res = (d, dx / n, dy / n) if n >= 1e-9 else (d, 0.0, 0.0)
            if fixed:
                hop[(src, dst)] = res
            return res

        def finish(node):
            """Record the order that ends here and goes to the target; returns
            its rough total time (inf if there is no route)."""
            src, x, y, t, ux, uy, conf, order, legs, guess = node
            d, wx, wy = link(src, x, y, None, tx, ty)
            if not isfinite(d):
                return math.inf
            turn = 0.0 if ux is None else half_va * (1.0 - max(-1.0, min(1.0, ux * wx + uy * wy)))
            leg = d / v + turn + stop_over
            total = t + leg
            if total <= budget or not order:
                out.append({"order": order, "conf": conf, "time": total,
                            "leg_times": legs + [leg], "guess": guess})
            return total

        moving_start = speed0 > 5.0
        root = ("start", float(ctx.start.pos[0]), float(ctx.start.pos[1]), ctx.t_offset + start_over,
                float(ctx.start.vel[0]) / speed0 if moving_start else None,     # None: (nearly) standing still
                float(ctx.start.vel[1]) / speed0 if moving_start else None,
                ctx.start_conf, (), [], {})
        finish(root)
        level = [root]
        beam = self.p.beam_width
        res = self.p.confidence_resolution
        # Grow the orders one ball at a time. Of each length only the most
        # promising beam_width are grown further.
        for depth in range(max_len):
            grown = []
            for src, x, y, t, ux, uy, conf, order, legs, guess in level:
                for b in ids:
                    if b in order:
                        continue
                    tr = tracks[b]
                    if tr.moving:
                        bx, by = tr.at_xy(t)
                        for _ in range(3):
                            d = dist((x, y), (bx, by))
                            if not isfinite(d):
                                break
                            bx, by = tr.at_xy(t + d / v)
                    else:
                        bx, by = still[b]
                    d, wx, wy = link(src, x, y, b, bx, by)
                    if not isfinite(d):
                        continue
                    turn = 0.0 if ux is None else half_va * (1.0 - max(-1.0, min(1.0, ux * wx + uy * wy)))
                    leg = d / v + turn
                    t_arr = t + leg
                    # cannot possibly still reach the target in time
                    if t_arr + hypot(tx - bx, ty - by) / v > budget:
                        continue
                    if tr.moving and not tr.in_region(t_arr):
                        continue
                    node = (b, bx, by, t_arr, wx, wy, conf + (tr.confidence(t_arr, conf_len) if tr.moving else 1.0),
                            order + (b,), legs + [leg], {**guess, b: t_arr})
                    grown.append((finish(node), node))
            if beam > 0 and len(grown) > beam and depth < max_len - 1:
                grown.sort(key=lambda g: (-(round(g[1][6] / res) if res > 0 else g[1][6]), g[0]))
                grown = grown[:beam]
            level = [node for _, node in grown]
        return out

    def _coarse_walk(self, ctx: _Ctx, order) -> dict:
        """Rough arrival time at each ball of one order (intercept guess)."""
        v = self.robot.forward_speed
        pos, t, guess = ctx.start.pos, ctx.t_offset, {}
        for b in order:
            tr = ctx.tracks[b]
            bp = tr.at(t)
            for _ in range(3):
                d = self._dist(pos, bp)
                if not math.isfinite(d):
                    d = float(np.hypot(*(bp - pos)))
                bp = tr.at(t + d / v)
            t = t + d / v
            guess[b] = t
            pos = bp
        return guess

    # ---- 2. full evaluation -------------------------------------------------
    def _pose_ok(self, w, heading: float) -> bool:
        return not bool(self.body_hits_wall(np.asarray(w)[None, :], np.array([heading]))[0])

    def _snap_length(self, turn: float, speed: float) -> float:
        """Distance the robot covers while turning by `turn` as fast as it can."""
        w, acc = self.robot.max_spin, self.robot.spin_accel
        turn = abs(turn)
        t = 2.0 * math.sqrt(turn / acc) if turn < w * w / acc else turn / w + w / acc
        dist = min(speed * t + 0.5 * self.robot.forward_accel * t * t, self.robot.forward_speed * t)
        return max(self.p.snap_factor * dist, 2.0 * self.p.sample_spacing)

    def _face_path(self, tan, seg_s, h_cur: float, h_goal: float | None, rot_a: float, rot_b: float,
                   speed: float, omega: float, shared_first: bool):
        """Heading along one leg that snaps to the path tangent, follows it, and
        near the end moves to the pickup heading h_goal (None: stay on the
        tangent). Returns (headings, final heading)."""
        phi = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
        if shared_first and len(phi) > 1:
            phi = np.unwrap(np.arctan2(tan[1:, 1], tan[1:, 0]))   # sample 0 has the previous leg's tangent
            phi = np.concatenate([phi[:1], phi])
        at_a = float(np.interp(rot_a, seg_s, phi))
        shift = 2 * math.pi * round((h_cur - at_a) / (2 * math.pi))   # turn the short way
        phi = phi + shift
        at_a += shift
        span = rot_b - rot_a
        end_h = float(phi[-1]) if h_goal is None else float(phi[-1]) + float(geo.wrap(h_goal - phi[-1]))
        off = end_h - float(np.interp(rot_b, seg_s, phi))
        tail = 0.0 if abs(off) < 1e-3 else min(self._snap_length(off, 0.5 * self.robot.forward_speed), 0.4 * span)
        snap = min(self._snap_length(at_a - h_cur, speed), span - tail)
        ramp = self.p.heading_ramp_dist
        spinning = rot_a == 0.0 and abs(omega) > 0.2 and omega * (at_a - h_cur) > 0
        w = _ease(seg_s, rot_a, snap, ramp, not spinning)
        h = h_cur + (phi - h_cur) * w
        if tail > 0.0:
            h = h + (end_h - h) * _ease(seg_s, rot_b - tail, tail, ramp, True)
        h[seg_s >= rot_b] = end_h if h_goal is not None else h[seg_s >= rot_b]
        return h, (end_h if h_goal is not None else float(h[-1]))

    def _leg_geometry(self, poly, first_leg: bool, t_start, scale_start: float, t_end, scale_end: float,
                      start_tan, speed0: float):
        """Curves and samples for one leg's polyline. Returns (curves, xy,
        tangent, curvature, curve_t, local curve index, blocked mask). The
        mask covers the leg's samples plus, for every leg but the first, the
        point it starts from (which belongs to the previous leg's samples)."""
        p = self.p
        grid = self.grid
        segs = [geo.unit(b_ - a) for a, b_ in zip(poly[:-1], poly[1:])]
        nseg = len(segs)
        curves = []
        for i in range(nseg):
            a, b_ = poly[i], poly[i + 1]
            length = math.hypot(b_[0] - a[0], b_[1] - a[1])
            if i == 0:
                entry = t_start if t_start is not None else segs[0]
            else:
                entry = geo.unit(segs[i - 1] + segs[i])
                if not entry.any():
                    entry = segs[i]
            if i == nseg - 1:
                exit_ = t_end if t_end is not None else segs[-1]
            else:
                exit_ = geo.unit(segs[i] + segs[i + 1])
                if not exit_.any():
                    exit_ = segs[i]
            cp1 = p.handle_fraction * length * (scale_start if i == 0 else 1.0)
            cp2 = p.handle_fraction * length * (scale_end if i == nseg - 1 else 1.0)
            if first_leg and i == 0 and start_tan is not None:
                # moving start: the handle is roughly the distance needed to change direction
                stop = speed0 * speed0 / (2.0 * self.robot.forward_accel)
                cp1 = min(max(stop, 0.1 * length), 0.5 * length)
            cp1 = min(cp1, 0.6 * length)
            cp2 = min(cp2, 0.6 * length)
            curve = geo.Bezier(a, a + entry * cp1, b_ - exit_ * cp2, b_)
            # a curve bulges to the outside of a turn; pull it in if that hits something
            if grid.points_blocked(curve.sample(12)[0]).any() and grid.line_of_sight(a, b_):
                for i_try in range(4):
                    if i_try and not grid.points_blocked(curve.sample(12)[0]).any():
                        break
                    cp1 *= 0.5
                    cp2 *= 0.5
                    curve = geo.Bezier(a, a + entry * cp1, b_ - exit_ * cp2, b_)
            curves.append(curve)

        xy, tan, kap, cidx, ct = [], [], [], [], []
        for ci, curve in enumerate(curves):
            n = max(4, int(math.ceil(curve.length_estimate() / p.sample_spacing)))
            ts = _unit_steps(n)
            pts, d1, d2 = curve.sample(n)
            if not (first_leg and ci == 0):
                ts, pts, d1, d2 = ts[1:], pts[1:], d1[1:], d2[1:]
            n1 = np.hypot(d1[:, 0], d1[:, 1])
            chord_dir = geo.unit(curve.p3 - curve.p0)
            safe = np.where(n1[:, None] > 1e-6, d1 / np.maximum(n1, 1e-6)[:, None], chord_dir[None, :])
            cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            kappa = np.where(n1 > 1e-3, cross / np.maximum(n1, 1e-3) ** 3, 0.0)
            xy.append(pts)
            tan.append(safe)
            kap.append(kappa)
            cidx.append(np.full(len(ts), ci))
            ct.append(ts)
        xy = np.vstack(xy)
        mask = grid.points_blocked(xy if first_leg else np.vstack([poly[0][None, :], xy]))
        return (curves, xy, np.vstack(tan), np.concatenate(kap), np.concatenate(ct), np.concatenate(cidx), mask)

    def _build(self, ctx: _Ctx, order, ball_pos: dict, tune: dict, mode: str, extra_vias: dict,
               give_up_at: float = math.inf) -> Plan:
        """Build curves, profile and contacts for one order with fixed ball
        positions. Returns a Plan (valid or not, with the reason). A plan that
        takes give_up_at seconds or longer is returned as invalid without
        checking its contacts."""
        self.n_evals += 1
        p = self.p
        plan = Plan(order=tuple(order), tune=tune, mode=mode, extra_vias=extra_vias)
        k = len(order)
        S = ctx.start.pos
        T = self.target
        speed0 = float(np.hypot(*ctx.start.vel))
        start_tan = geo.unit(ctx.start.vel) if speed0 > 5.0 else None

        # nominal directions in and out of each ball, from routes between ball positions
        nominal = [S] + [np.asarray(ball_pos[b], dtype=float) for b in order] + [T]
        routes = []
        for i in range(k + 1):
            r = self.grid.route(nominal[i], nominal[i + 1])
            if r is None:
                plan.reason = "no route"
                return plan
            routes.append(r)

        fallback_dir = geo.from_angle(ctx.start.heading)
        dirs, way, heads = [], [S], [ctx.start.heading]
        for i, b in enumerate(order):
            d_in = geo.unit(routes[i][-1] - routes[i][-2])
            d_out = geo.unit(routes[i + 1][1] - routes[i + 1][0])
            if not d_in.any():
                d_in = d_out if d_out.any() else fallback_dir
            if not d_out.any():
                d_out = d_in
            sharp = geo.angle_between(d_in, d_out) > p.cusp_angle
            base = d_in if (mode == "straight" or sharp) else geo.unit(d_in + d_out)
            if not base.any():
                base = d_in
            tn = tune.get(b) or Tune()
            base = geo.rotate(base, tn.angle)
            chosen = None
            for off in _FEASIBLE_OFFSETS:
                d = geo.rotate(base, off)
                h = geo.angle_of(d) + tn.heading
                # stand off along the heading, not the travel direction, so the
                # middle of the collector meets the ball even when the robot
                # arrives partly sideways
                w = nominal[i + 1] - geo.from_angle(h) * self.standoff
                okey = ("pose", w.tobytes(), h)
                ok = ctx.cache.get(okey)
                if ok is None:
                    ok = ctx.cache[okey] = self._pose_ok(w, h)
                if ok:
                    chosen = (d, w, h)
                    break
            if chosen is None:
                plan.reason = f"ball {b} unreachable"
                return plan
            dirs.append(chosen[0])
            way.append(chosen[1])
            heads.append(chosen[2])
        way.append(T)

        # per-leg polylines (A* corners plus any knock-avoidance points).
        # Cached for this planning call: most candidates share legs, and a
        # refinement trial only changes the two legs that touch one ball.
        cache = ctx.cache
        polys, poly_keys = [], []
        for j in range(k + 1):
            vias = extra_vias.get(j)
            pkey = ("poly", way[j].tobytes(), way[j + 1].tobytes(),
                    tuple((sv, v.tobytes()) for sv, v in vias) if vias else None)
            clean = cache.get(pkey, _MISS)
            if clean is _MISS:
                chain = [way[j]] + [v for _, v in sorted(vias or [], key=lambda e: e[0])] + [way[j + 1]]
                poly = [chain[0]]
                for a, b_ in zip(chain[:-1], chain[1:]):
                    r = self.grid.route(a, b_)
                    if r is None:
                        poly = None
                        break
                    poly += r[1:]
                if poly is None:
                    clean = None
                else:
                    # drop repeated points
                    clean = [poly[0]]
                    for q in poly[1:]:
                        if math.hypot(q[0] - clean[-1][0], q[1] - clean[-1][1]) > 1e-6:
                            clean.append(q)
                cache[pkey] = clean
            if clean is None:
                plan.reason = "no route"
                return plan
            if len(clean) < 2:
                clean = [clean[0], clean[0] + geo.from_angle(heads[j]) * 0.5]
                pkey = None     # depends on the heading too: not cached further
            polys.append(clean)
            poly_keys.append(pkey)

        # does the robot stop and change direction at each ball?
        cusp = []
        for i in range(k):
            d_next = geo.unit(polys[i + 1][1] - polys[i + 1][0])
            ahead_blocked = self.grid.is_blocked_point(way[i + 1] + dirs[i] * 8.0)
            cusp.append(geo.angle_between(dirs[i], d_next) > p.cusp_angle or ahead_blocked)

        # heading on arrival at the target: whichever of keep / face travel /
        # face away costs least (travel at that orientation plus the time lost spinning)
        last = polys[-1]
        chord = last[-1] - last[0]
        chord_len = float(np.hypot(*chord))
        h_prev = heads[-1]
        if chord_len > 1e-6:
            travel = geo.angle_of(chord)
            best_h, best_cost = h_prev, None
            for cand in (h_prev, travel, travel + math.pi):
                cand = h_prev + float(geo.wrap(cand - h_prev))
                dot = math.cos(cand - travel)
                cost = chord_len / float(self.robot.max_speed(dot)) + abs(cand - h_prev) / self.robot.max_spin
                if best_cost is None or cost < best_cost - 1e-9:
                    best_h, best_cost = cand, cost
            heads.append(best_h)
        else:
            heads.append(h_prev)

        # Bezier curves and their samples, one cached block per leg
        curves, curve_leg = [], []
        xy, tan, kap, cidx, ct, lidx, masks = [], [], [], [], [], [], []
        zero_idx, leg_last = [], []
        count = 0
        for j, poly in enumerate(polys):
            if j == 0:
                t_start = start_tan
                scale_start = 1.0
            else:
                t_start = None if cusp[j - 1] else dirs[j - 1]
                scale_start = 1.0 if cusp[j - 1] else (tune.get(order[j - 1]) or Tune()).handle
            if j < k:
                t_end = dirs[j]
                scale_end = (tune.get(order[j]) or Tune()).handle
            else:
                t_end, scale_end = None, 1.0
            lkey = None
            if poly_keys[j] is not None:
                lkey = ("leg", poly_keys[j], j == 0, None if t_start is None else t_start.tobytes(), scale_start,
                        None if t_end is None else t_end.tobytes(), scale_end)
            g = cache.get(lkey) if lkey is not None else None
            if g is None:
                g = self._leg_geometry(poly, j == 0, t_start, scale_start, t_end, scale_end, start_tan, speed0)
                if lkey is not None:
                    cache[lkey] = g
            g_curves, g_xy, g_tan, g_kap, g_ct, g_cidx, g_mask = g
            xy.append(g_xy)
            tan.append(g_tan)
            kap.append(g_kap)
            ct.append(g_ct)
            cidx.append(g_cidx + len(curves))
            lidx.append(np.full(len(g_ct), j))
            masks.append(g_mask)
            curves.extend(g_curves)
            curve_leg.extend([j] * len(g_curves))
            count += len(g_ct)
            leg_last.append(count - 1)
        xy = np.vstack(xy)
        tan = np.vstack(tan)
        kap = np.concatenate(kap)
        cidx = np.concatenate(cidx)
        ct = np.concatenate(ct)
        lidx = np.concatenate(lidx)
        step = xy[1:] - xy[:-1]
        seg_len = np.hypot(step[:, 0], step[:, 1])
        s = np.concatenate([[0.0], np.cumsum(seg_len)])
        for i in range(k):
            if cusp[i]:
                zero_idx.append(leg_last[i])

        # Heading along each leg, taking the short way round. The turn is spread
        # evenly over the leg but finishes heading_settle_dist before the end, so
        # the robot is not still spinning when it reaches the ball. Spreading it
        # evenly matters for replanning: a replan part-way through gives the
        # same turn rate instead of restarting (and so postponing) the turn.
        heading = np.empty(len(s))
        h_cur = heads[0]
        first = 0
        leg_style = []
        for j in range(k + 1):
            last_i = leg_last[j]
            h_next = h_cur + float(geo.wrap(heads[j + 1] - h_cur))
            seg_s = s[first:last_i + 1] - s[first]
            span = float(seg_s[-1])
            settle = p.heading_settle_dist if j < k else 0.0
            # Only turn while in open space: close to a wall (pickup against a
            # wall, or backing away from one) the heading is held so the
            # corners do not swing into it.
            open_idx = np.flatnonzero(~masks[j])
            if len(open_idx):
                rot_a = float(seg_s[open_idx[0]])
                rot_b = min(float(seg_s[open_idx[-1]]), span - min(settle, 0.5 * span))
            else:
                rot_a, rot_b = 0.0, span - min(settle, 0.5 * span)
            if rot_b - rot_a < 1.0:
                rot_a, rot_b = 0.0, span
            rot_len = rot_b - rot_a
            goal = order[j] if j < k else None
            style = tune.get(goal)
            follow = style is not None and style.face_path and rot_len > 1e-9
            leg_style.append("tangent" if follow else "lerp")
            if follow:
                stopped = cusp[j - 1] if j > 0 else start_tan is None
                heading[first:last_i + 1], h_next = self._face_path(
                    tan[first:last_i + 1], seg_s, h_cur, heads[j + 1] if j < k else None, rot_a, rot_b,
                    0.0 if stopped else (speed0 if j == 0 else 0.7 * self.robot.forward_speed),
                    ctx.start.omega if j == 0 else 0.0, j > 0)
            elif rot_len > 1e-9 and abs(h_next - h_cur) > 1e-9:
                spinning = (j == 0 and rot_a == 0.0 and ctx.start.omega * (h_next - h_cur) > 0
                            and abs(ctx.start.omega) > 0.2)
                frac = _ease(seg_s, rot_a, rot_len, p.heading_ramp_dist, not spinning)
                heading[first:last_i + 1] = h_cur + (h_next - h_cur) * frac
            else:
                heading[first:last_i + 1] = h_next
            h_cur = h_next
            first = last_i
        v0 = speed0 if start_tan is not None else 0.0
        prof = compute_profile(self.robot, s, tan, kap, heading, v0, zero_idx=zero_idx, stop_at_end=True)
        t = prof.t + ctx.t_offset

        plan.curves = curves
        plan.curve_leg = curve_leg
        plan.leg_ball = list(order) + [None]
        plan.leg_style = leg_style
        plan.leg_end_time = [float(t[i]) for i in leg_last]
        plan.samples = Samples(xy=xy, tangent=tan, heading=heading, v=prof.v, t=t, s=s,
                               curve_idx=cidx, curve_t=ct, leg_idx=lidx)
        plan.caps = prof.caps
        plan.total_time = float(t[-1])

        # Orders with balls must finish deadline_margin early: later replans
        # tend to come out slightly slower than the first estimate.
        too_late = bool(order) and plan.total_time > ctx.time_left - p.deadline_margin
        if plan.total_time >= give_up_at:
            plan.reason = "over max time" if too_late else "not faster"
            return plan

        # what the robot body touches on the way, aimed at or not
        vel = tan * prof.v[:, None]
        held, conf_sum = ctx.start_held, ctx.start_conf
        got, lost = set(), set()
        for tt, i, bid, kind in self._contacts(ctx, xy, heading, t, vel, prof.omega):
            plan.contact_time[bid] = tt
            if kind == "collect" and held < self.robot.capacity:
                held += 1
                c = ctx.tracks[bid].confidence(tt, p.confidence_scale)
                conf_sum += c
                got.add(bid)
                plan.collected.append((bid, tt, c))
            else:
                lost.add(bid)
                plan.knocked.append((bid, tt, i))
                if kind == "collect":       # only refused because the robot is full
                    if not ctx.tracks[bid].in_region(tt):
                        plan.no_room.add(bid)
                    elif bid in order:      # balls from outside took its space
                        plan.no_room.update(b for b, _, c in plan.collected if c <= 0)
        plan.conf = conf_sum
        plan.tier = int(round(conf_sum / p.confidence_resolution)) if p.confidence_resolution > 0 else 0
        if p.confidence_resolution <= 0:
            plan.tier = conf_sum

        if self.path_hits_wall(xy, heading):
            plan.reason = "hits wall"
            return plan
        for b in order:
            if b not in got:
                plan.reason = f"knocks ball {b}" if b in lost else f"misses ball {b}"
                return plan
            if not ctx.tracks[b].in_region(plan.contact_time[b]):
                plan.reason = f"ball {b} outside region"
                return plan
        if too_late:
            plan.reason = "over max time"
            return plan
        if plan.total_time > ctx.time_left:
            plan.late = True
        plan.valid = True
        return plan

    def _contacts(self, ctx: _Ctx, xy, heading, t, vel, omega) -> list:
        """First contact of the robot body with every ball along a timed path,
        in time order: (time, sample index, ball id, "collect" or "knock")."""
        # Step along the path and see what the robot body touches.
        # Where the robot turns a lot between two samples (turning nearly on
        # the spot), extra poses are interpolated so a swinging corner cannot
        # pass through a ball unnoticed.
        c_xy, c_h, c_t, c_vel, c_om = xy, heading, t, vel, omega
        c_src = np.arange(len(t))
        if len(t) > 1:
            sub = np.maximum(1, np.ceil(np.abs(heading[1:] - heading[:-1]) / 0.08).astype(int))
            if sub.max() > 1:
                seg = np.repeat(np.arange(len(sub)), sub)
                first_of = np.concatenate([[0], np.cumsum(sub)[:-1]])
                pos_f = seg + (np.arange(len(seg)) - first_of[seg]) / sub[seg]
                pos_f = np.concatenate([pos_f, [len(t) - 1.0]])
                base = np.arange(len(t), dtype=float)
                c_xy = np.stack([np.interp(pos_f, base, xy[:, 0]), np.interp(pos_f, base, xy[:, 1])], axis=1)
                c_h = np.interp(pos_f, base, heading)
                c_t = np.interp(pos_f, base, t)
                c_vel = np.stack([np.interp(pos_f, base, vel[:, 0]), np.interp(pos_f, base, vel[:, 1])], axis=1)
                c_om = np.interp(pos_f, base, omega)
                c_src = np.floor(pos_f).astype(int)
        events = []
        cosh, sinh = np.cos(c_h), np.sin(c_h)
        if ctx.tracks:
            ids = list(ctx.tracks)
            trs = [ctx.tracks[b] for b in ids]
            if ctx.still_xy is not None:                 # nothing moves: one position per ball
                bx, by = ctx.still_xy[:, 0:1], ctx.still_xy[:, 1:2]
            else:
                bp = np.stack([tr.at(c_t) for tr in trs])
                bx, by = bp[:, :, 0], bp[:, :, 1]
            dx = bx - c_xy[:, 0]
            dy = by - c_xy[:, 1]
            rx = cosh * dx + sinh * dy
            ry = cosh * dy - sinh * dx
            hit = geo.circle_rect_overlap(rx, ry, self.half_l, self.half_w, self.radius)
            for m in np.flatnonzero(hit.any(axis=1)).tolist():
                i = int(hit[m].argmax())
                events.append((float(c_t[i]), i, ids[m], float(rx[m, i]), float(ry[m, i])))
        events.sort()
        out = []
        for tt, i, bid, rx, ry in events:
            tr = ctx.tracks[bid]
            # robot surface velocity at the ball, including spin, as the sim does
            off = tr.at(tt) - c_xy[i]
            v_point = c_vel[i] + c_om[i] * np.array([-off[1], off[0]])
            rel = tr.vel_at(tt) - v_point
            rvx = cosh[i] * rel[0] + sinh[i] * rel[1]
            rvy = -sinh[i] * rel[0] + cosh[i] * rel[1]
            kind = geo.classify_contact(rx, ry, rvx, rvy, self.half_l, self.half_w, self.plan_intake_angle,
                                        edge_margin=self.p.intake_edge_margin)
            out.append((tt, int(c_src[i]), bid, kind))
        return out

    def _solve(self, ctx: _Ctx, order, tune: dict, mode: str, extra_vias: dict, guess: dict | None,
               give_up_at: float = math.inf) -> Plan:
        """_build, repeated so moving balls are aimed at where they will be when
        the robot actually gets there."""
        times = dict(guess) if guess else self._coarse_walk(ctx, order)
        for b in order:
            times.setdefault(b, ctx.t_offset)
        any_moving = any(ctx.tracks[b].moving for b in order)
        plan = None
        for _ in range(3 if any_moving else 1):
            ball_pos = {b: ctx.tracks[b].at(times[b]) for b in order}
            plan = self._build(ctx, order, ball_pos, tune, mode, extra_vias, give_up_at)
            if plan.samples is None or not any_moving:
                break
            shift = 0.0
            for j, b in enumerate(order):
                new_t = plan.contact_time.get(b, plan.leg_end_time[j])
                shift = max(shift, float(np.hypot(*(ctx.tracks[b].at(new_t) - ball_pos[b]))))
                times[b] = new_t
            if shift < 1.0:
                break
            # Too slow, and re-aiming cannot win that much back. (Giving up
            # skips the contact check, so the times above were the leg ends.)
            if plan.total_time - 2.0 * len(order) * shift / self.robot.forward_speed >= give_up_at:
                break
        return plan

    def evaluate(self, ctx: _Ctx, order, tune: dict | None = None, mode: str = "bisector",
                 extra_vias: dict | None = None, guess: dict | None = None, avoid: bool = True,
                 give_up_at: float = math.inf) -> Plan:
        """Full evaluation of one order, including trying to curve around balls
        that the robot body would knock on the way."""
        tune = tune or {}
        extra_vias = extra_vias or {}
        plan = self._solve(ctx, order, tune, mode, extra_vias, guess, give_up_at)
        if not avoid:
            return plan
        no_room = plan.no_room      # on the direct route, before curving around anything
        # sideways shift needed to pass a ball: tight if the robot is square to
        # its travel direction, wide if it could be at any angle
        clears = (self.half_w + self.radius + self.p.knock_clearance,
                  self.robot.half_diagonal + self.radius + self.p.knock_clearance)
        for _ in range(2):
            if plan.samples is None or not plan.knocked or plan.reason in ("hits wall", "no route", "over max time"):
                break
            bid, tt, i = plan.knocked[0]
            if i == 0:
                break  # already touching at the start; nothing to curve around
            sm = plan.samples
            leg = int(sm.leg_idx[i])
            bp = ctx.tracks[bid].at(tt)
            normal = np.array([-sm.tangent[i, 1], sm.tangent[i, 0]])
            best = None
            for side, clear in ((1.0, clears[0]), (-1.0, clears[0]), (1.0, clears[1]), (-1.0, clears[1])):
                if best is not None and clear == clears[1]:
                    break  # the tight pass already worked
                via = bp + side * normal * clear
                if self.grid.is_blocked_point(via):
                    continue
                vias = {kk: list(vv) for kk, vv in extra_vias.items()}
                vias.setdefault(leg, []).append((float(sm.s[i]), via))
                alt = self._solve(ctx, order, tune, mode, vias, guess, give_up_at)
                if alt.samples is None or alt.reason in ("hits wall", "no route", "not faster", "over max time"):
                    continue
                if bid in {kb for kb, _, _ in alt.knocked}:
                    continue
                if len(alt.knocked) >= len(plan.knocked):
                    continue
                if plan.valid and not alt.valid:
                    continue
                if plan.valid and alt.total_time > plan.total_time + self.p.max_detour_time:
                    continue
                if best is None or alt.total_time < best.total_time:
                    best = alt
            if best is None:
                break
            plan = best
            extra_vias = plan.extra_vias
        plan.no_room = plan.no_room | no_room
        return plan

    def _most_conf(self, ctx: _Ctx) -> float:
        """The most confidence any plan can reach: a full robot of certain balls."""
        return (self.robot.capacity - ctx.start_held) + ctx.start_conf

    def _no_more_balls(self, ctx: _Ctx, plan: Plan) -> bool:
        """True if no plan can collect more balls than this one, because the
        robot ends up full or none are left. Rolling balls are worth a little
        under 1, so the confidence alone does not show this."""
        left = sum(1 for tr in ctx.tracks.values() if tr.ever_in_region())
        return plan.n_wanted >= min(self.robot.capacity - ctx.start_held, left)

    def choose_turns(self, ctx: _Ctx, plan: Plan, keep=frozenset()) -> Plan:
        """Try the other turning style on each leg in turn and keep it where
        the whole plan gets faster. Balls in `keep` must still be collected."""
        if not plan.valid:
            return plan
        best = plan
        base_knocked = {b for b, _, _ in plan.knocked}
        for goal in plan.order + (None,):
            tune = {kk: vv.copy() for kk, vv in best.tune.items()}
            tn = tune.setdefault(goal, Tune())
            tn.face_path = not tn.face_path
            limit = best.total_time if self._no_more_balls(ctx, best) else math.inf
            trial = self._solve(ctx, plan.order, tune, best.mode, best.extra_vias, best.contact_time, limit)
            if trial.valid and trial.key < best.key and not {b for b, _, _ in trial.knocked} - base_knocked \
                    and keep <= {b for b, _, _ in trial.collected}:
                best = trial
        return best

    # ---- 3. refinement ------------------------------------------------------
    def refine(self, ctx: _Ctx, plan: Plan, rounds: int | None = None, start_scale: float = 1.0,
               keep=frozenset()) -> Plan:
        """Halving step search over each ball's approach angle, handle length
        and heading offset. Keeps a change only if the plan stays valid, knocks
        nothing new, still collects the balls in `keep`, and ranks better."""
        if not plan.valid or not plan.order:
            return plan
        p = self.p
        rounds = p.refine_rounds if rounds is None else rounds
        steps = [p.refine_angle_step * start_scale, p.refine_handle_step * start_scale,
                 p.refine_heading_step * start_scale]
        max_head = 0.9 * self.plan_intake_angle
        best = plan
        base_knocked = {b for b, _, _ in plan.knocked}
        trace = [(None, {b: (best.tune.get(b) or Tune()).copy() for b in plan.order}, best.total_time)]
        for _ in range(rounds):
            for b in plan.order:
                for var in range(3):
                    for sign in (1.0, -1.0):
                        tune = {kk: vv.copy() for kk, vv in best.tune.items()}
                        tn = tune.setdefault(b, Tune())
                        if var == 0:
                            tn.angle = float(geo.wrap(tn.angle + sign * steps[0]))
                        elif var == 1:
                            new = min(max(tn.handle + sign * steps[1], 0.3), 1.8)
                            if abs(new - tn.handle) < 1e-9:
                                continue
                            tn.handle = new
                        else:
                            new = min(max(tn.heading + sign * steps[2], -max_head), max_head)
                            if abs(new - tn.heading) < 1e-9:
                                continue
                            tn.heading = new
                        # with no more balls to gain, only look at faster plans
                        limit = best.total_time if self._no_more_balls(ctx, best) else math.inf
                        trial = self._solve(ctx, plan.order, tune, best.mode, best.extra_vias,
                                            best.contact_time, limit)
                        if not trial.valid or trial.key >= best.key:
                            continue
                        if {kb for kb, _, _ in trial.knocked} - base_knocked:
                            continue
                        if not keep <= {kb for kb, _, _ in trial.collected}:
                            continue
                        best = trial
                        trace.append((b, {kk: vv.copy() for kk, vv in tune.items()}, best.total_time))
                        break
            steps = [st * 0.5 for st in steps]
        best.trace = trace
        return best

    # ---- 4. top level -----------------------------------------------------
    def make_context(self, state: RobotState, balls: list[BallObs], held: int, time_left: float,
                     frozen: FrozenLeg | None = None) -> _Ctx:
        horizon = max(time_left, 0.5) + 1.0
        tracks = {}
        for b in balls:
            if frozen is not None and b.id == frozen.ball_id:
                continue
            tracks[b.id] = BallTrack(b.id, b.pos, b.vel, self.p.model_decel, self.field_size, self.rects,
                                     self.radius, self.cfg.ball.wall_restitution, horizon,
                                     region=self.p.valid_collect_region)
        if frozen is not None:
            end = frozen.samples
            start = RobotState(end.xy[-1].copy(), float(end.heading[-1]), end.tangent[-1] * float(end.v[-1]))
            frozen = replace(frozen, free=self._free_on_leg(frozen, tracks, held, time_left))
            for b, _, _ in frozen.free:
                del tracks[b]        # on board by the time planning starts
            return _Ctx(start=start, tracks=tracks, held=held, time_left=time_left,
                        t_offset=float(end.t[-1]), frozen=frozen)
        return _Ctx(start=state, tracks=tracks, held=held, time_left=time_left)

    def _free_on_leg(self, frozen: FrozenLeg, tracks: dict, held: int, time_left: float) -> list:
        """Balls the frozen leg collects besides the one it is aimed at."""
        sm = frozen.samples
        if not tracks or len(sm.t) < 2:
            return []
        omega = np.gradient(sm.heading, np.maximum.accumulate(sm.t + 1e-9 * np.arange(len(sm.t))))
        room = self.robot.capacity - held - 1        # one space is for the ball it is aimed at
        ctx = _Ctx(start=None, tracks=tracks, held=held, time_left=time_left)
        out = []
        for tt, _, bid, kind in self._contacts(ctx, sm.xy, sm.heading, sm.t, sm.tangent * sm.v[:, None], omega):
            if kind == "collect" and len(out) < room:
                out.append((bid, tt, tracks[bid].confidence(tt, self.p.confidence_scale)))
        return out

    def _maybe_free(self, ctx: _Ctx, order: tuple) -> list:
        """Balls of `order` close enough to the straight hops between its other
        stops that they might be collected without being aimed at. A cheap
        filter only: the shorter order is always checked in full."""
        times = self._coarse_walk(ctx, order)
        out = []
        for b in order:
            q = ctx.tracks[b].at(times[b])
            pts = [ctx.start.pos] + [ctx.tracks[o].at(times[o]) for o in order if o != b] + [self.target]
            for p0, p1 in zip(pts, pts[1:]):
                d = p1 - p0
                f = float(np.clip(np.dot(q - p0, d) / max(float(np.dot(d, d)), 1e-9), 0.0, 1.0))
                if float(np.hypot(*(p0 + f * d - q))) <= self.robot.width:
                    out.append(b)
                    break
        return out

    def _drop_free(self, ctx: _Ctx, evaluated: dict, run) -> dict:
        """Stop aiming at balls that are collected anyway, by the pass at a
        neighbour or on the way to another stop. For the few best orders, try
        each one without such a ball. The contact check still counts every ball
        the robot collects, so a shorter order only ranks higher if it really
        collects as much. Orders that were too late are tried as well: one pass
        may make the deadline where two do not. Returns the order each shorter
        one came from."""
        in_time = ctx.time_left - self.p.deadline_margin + 1e-9
        good = sorted((pl for pl in evaluated.values() if pl.valid and pl.order), key=lambda pl: pl.key)
        most_got = max((pl.n_wanted for pl in evaluated.values() if pl.valid), default=0)
        late = [pl for pl in evaluated.values() if pl.reason == "over max time" and len(pl.order) > most_got]
        came_from = {}
        for base in good[:self.p.drop_top] + late[:self.p.drop_top]:
            order = base.order
            while order:
                best = min((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key, default=None)
                # if nothing can collect more than the best plan, only a faster one is of use
                full = best is not None and best.conf >= self._most_conf(ctx) - 1e-9
                limit = min(in_time, best.total_time) if full else in_time
                shorter = None
                for b in self._maybe_free(ctx, order):
                    pl = run(tuple(o for o in order if o != b), None, limit)
                    if pl.valid and set(order) <= {g for g, _, _ in pl.collected}:
                        if shorter is None or pl.total_time < shorter.total_time:
                            shorter = pl
                if shorter is None:
                    break
                order = shorter.order
                if base.valid:
                    came_from.setdefault(order, base.order)
        return came_from

    def _make_room(self, ctx: _Ctx, evaluated: dict, run, prev: Plan | None, prev_order) -> Plan | None:
        """If the best route fills the robot and passes a ball outside the
        region that it would scoop up if it had space, leave out the ball inside
        the region that costs the most time and take that one instead. Returns
        the changed plan, or None if there is nothing to swap. The robot always
        ends up just as full, and sooner."""
        best = min((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key, default=None)
        if best is None:
            return None
        room = self.robot.capacity - ctx.start_held
        limit = min(ctx.time_left - self.p.deadline_margin + 1e-9, best.total_time)

        def outside(pl):
            """Balls from outside the region it collects, if it is a usable swap."""
            if not pl.valid or len(pl.collected) < room or pl.total_time >= limit:
                return set()
            return {b for b, _, c in pl.collected if c <= 0}

        # The fastest full route may itself have been rejected, if it meets the
        # ball from outside first and then has no space for its last one.
        crowded = [pl for pl in evaluated.values() if not pl.valid and pl.no_room and pl.reason.startswith("knocks")
                   and len(pl.order) >= len(best.order)]
        base = min([best] + crowded, key=lambda pl: pl.total_time)
        chosen = None
        while base.no_room:
            shorter = None
            for b in base.order:
                order = tuple(o for o in base.order if o != b)
                if order in evaluated and evaluated[order].reason == "not faster":
                    del evaluated[order]        # given up on early, against a tighter limit
                pl = run(order, None, limit)
                if outside(pl) & base.no_room and (shorter is None or pl.total_time < shorter.total_time):
                    shorter = pl
            if shorter is None:
                break
            base = chosen = shorter
        # stick with the swap already being driven unless the new one is clearly faster
        if prev is not None and prev.swap and prev_order in evaluated:
            old = evaluated[prev_order]
            if outside(old) & prev.swap and (
                    chosen is None or old.total_time <= chosen.total_time + self.p.switch_margin_time):
                chosen = old
        if chosen is not None:
            chosen.swap = outside(chosen)
        return chosen

    def plan(self, state: RobotState, balls: list[BallObs], held: int, time_left: float,
             prev: Plan | None = None, frozen: FrozenLeg | None = None) -> PlanResult:
        """Plan from `state`. `prev` is the plan currently being followed (used
        to avoid flip-flopping and to warm-start refinement). `frozen` is the
        rest of a leg that must not change."""
        t0 = time.perf_counter()
        self.n_evals = 0
        ctx = self.make_context(state, balls, held, time_left, frozen)
        coarse = self._enumerate(ctx)
        t_enum = time.perf_counter()
        res = self.p.confidence_resolution

        def tier(c):
            return round(c / res) if res > 0 else c

        if self.p.strategy == "greedy":
            # baseline: best single ball by confidence per second, nothing after it
            def gkey(c):
                if not c["order"]:
                    return (1, 0.0)
                return (0, -c["conf"] / max(c["leg_times"][0], 1e-3))
            coarse.sort(key=gkey)
        else:
            coarse.sort(key=lambda c: (-tier(c["conf"]), c["time"]))

        prev_order = None
        hint = {}
        if prev is not None:
            skip = frozen.ball_id if frozen else None
            prev_order = tuple(b for b in prev.order if b in ctx.tracks and b != skip)
            for b, tn in prev.tune.items():
                if b is None or b in ctx.tracks:
                    # with refinement off, do not reuse values it found earlier
                    hint[b] = tn.copy() if self.p.refine else Tune()
                    hint[b].face_path = tn.face_path and self.p.face_path

        evaluated: dict[tuple, Plan] = {}
        frozen = ctx.frozen           # now also lists the balls it collects on the way

        def run(order, guess=None, give_up_at=math.inf):
            order = tuple(order)
            if order in evaluated:
                return evaluated[order]
            cands = []
            if order and order == prev_order and hint:
                cands.append(self.evaluate(ctx, order, {b: hint[b].copy() for b in order + (None,) if b in hint},
                                           prev.mode, guess=guess))
            if not cands or not cands[0].valid:
                cands.append(self.evaluate(ctx, order, guess=guess, give_up_at=give_up_at))
            # The other way through the balls can also rescue an order that is
            # only a little late, as long as no plan this long has made it yet.
            latest = time_left - self.p.deadline_margin
            hopeless = any(c.valid or c.reason == "not faster" or (c.reason == "over max time" and (
                give_up_at < latest or c.total_time > latest + _LATE_RESCUE)) for c in cands)
            if order and not hopeless:
                cands.append(self.evaluate(ctx, order, mode="straight", guess=guess, give_up_at=give_up_at))
            best = min(cands, key=lambda c: c.key)
            evaluated[order] = best
            return best

        run(())  # going straight to the target is always a candidate
        # Work down from the longest orders: evaluate the best few of each
        # length and stop at the first length that gives a usable plan. (The
        # coarse estimate is optimistic, so when the deadline is tight every
        # 4-ball order can fail and the 3-ball ones must still get a look.)
        by_len: dict[int, list] = {}
        for c in coarse:
            by_len.setdefault(len(c["order"]), []).append(c)
        for n in sorted(by_len, reverse=True):
            if n == 0:
                continue
            found = False
            # (rough confidence tier, total time) of the valid plans that
            # collect as many balls as possible. Once refine_top of them exist,
            # an order that promises no more confidence and is slower than all
            # of those can be dropped: it would not be chosen or refined.
            full = []
            n_keep = max(1, self.p.refine_top)
            latest = time_left - self.p.deadline_margin
            greedy = self.p.strategy == "greedy"
            for c in by_len[n][: self.p.eval_top]:
                rank = tier(c["conf"])
                times = sorted(tt for rk, tt in full if rk >= rank)
                limit = times[n_keep - 1] if len(times) >= n_keep else math.inf
                # the rough time leaves things out: the full one is always higher
                if c["time"] >= min(limit, latest) and not greedy:
                    continue
                pl = run(c["order"], c["guess"], min(limit, latest + 1e-9))
                found = found or pl.valid
                if pl.valid and self._no_more_balls(ctx, pl):
                    full.append((rank, pl.total_time))
                if pl.valid and greedy:
                    break
            if found:
                break
        if prev_order:
            run(prev_order)
        came_from = {}
        if self.p.strategy != "greedy":
            came_from = self._drop_free(ctx, evaluated, run)
        swapped = None
        if self.p.strategy != "greedy" and self.p.valid_collect_region is not None:
            swapped = self._make_room(ctx, evaluated, run, prev, prev_order)
        keep = swapped.swap if swapped is not None else frozenset()

        ranked = sorted((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key)
        t_eval = time.perf_counter()
        if self.p.strategy != "greedy":
            to_refine = ranked[: self.p.refine_top] if swapped is None else [swapped]
            # Fewer aim points also means less to fine-tune, so an order that
            # was shortened can end up slower than the one it came from after
            # refinement: if they are close, refine both and let the ranking decide.
            for pl in list(to_refine):
                longer = evaluated.get(came_from.get(pl.order))
                if (longer is not None and longer.total_time <= pl.total_time + _REFINE_GAIN
                        and all(longer is not q for q in to_refine)):
                    to_refine.append(longer)
            for pl in to_refine:
                order = pl.order
                if self.p.face_path:
                    pl = evaluated[order] = self.choose_turns(ctx, pl, keep)
                if not order or not self.p.refine:
                    continue
                warm = pl.order == prev_order and bool(hint)
                if warm:
                    refined = self.refine(ctx, pl, rounds=1, start_scale=0.5 ** (self.p.refine_rounds - 1),
                                          keep=keep)
                else:
                    refined = self.refine(ctx, pl, keep=keep)
                evaluated[pl.order] = refined
            ranked = sorted((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key)

        t_ref = time.perf_counter()
        if ranked:
            best = ranked[0]
        else:
            best = evaluated[()]  # nothing valid: head for the target anyway
        if self.p.strategy == "greedy" and ranked:
            with_ball = [pl for pl in ranked if pl.order]
            best = with_ball[0] if with_ball else ranked[0]

        if swapped is not None:
            best = evaluated[swapped.order]
            best.swap = keep

        # do not switch order for a marginal gain (no longer aiming at a ball
        # that is collected anyway is not a change of route, so that is fine)
        if (self.p.strategy != "greedy" and swapped is None and prev_order and not set(best.order) <= set(prev_order)
                and prev_order in evaluated):
            old = evaluated[prev_order]
            if old.valid and old.tier >= best.tier and old.total_time <= best.total_time + self.p.switch_margin_time:
                best = old

        rows = self._rows(ctx, coarse, evaluated, best)
        if frozen is not None:
            best = self._prepend_frozen(frozen, best)
        ctx.cache.clear()
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000.0
        stages = {"enumerate": (t_enum - t0) * 1e3, "evaluate": (t_eval - t_enum) * 1e3,
                  "refine": (t_ref - t_eval) * 1e3, "other": (t1 - t_ref) * 1e3}
        return PlanResult(plan=best, rows=rows, compute_ms=ms, ctx=ctx,
                          n_orders=len(coarse), n_evals=self.n_evals, stage_ms=stages)

    def _prepend_frozen(self, frozen: FrozenLeg, plan: Plan) -> Plan:
        merged = Plan(order=(frozen.ball_id,) + plan.order, valid=plan.valid, reason=plan.reason,
                      late=plan.late, total_time=plan.total_time, conf=plan.conf, tier=plan.tier,
                      collected=sorted([(frozen.ball_id, float(frozen.samples.t[-1]), frozen.conf)] + frozen.free,
                                       key=lambda c: c[1]) + plan.collected,
                      knocked=[(b, t, i + len(frozen.samples.t)) for b, t, i in plan.knocked],
                      contact_time={**{b: t for b, t, _ in frozen.free}, **plan.contact_time}, tune=plan.tune, mode=plan.mode,
                      extra_vias=plan.extra_vias, trace=plan.trace, swap=plan.swap)
        merged.curves = list(frozen.curves) + list(plan.curves)
        merged.curve_leg = [0] * len(frozen.curves) + [j + 1 for j in plan.curve_leg]
        merged.leg_ball = [frozen.ball_id] + list(plan.leg_ball)
        merged.leg_style = [frozen.style] + list(plan.leg_style)
        merged.leg_end_time = [float(frozen.samples.t[-1])] + list(plan.leg_end_time)
        merged.samples = Samples.concat(frozen.samples, plan.samples)
        merged.frozen_curves = len(frozen.curves)
        if plan.caps is not None:
            pad = len(frozen.samples.t)
            merged.caps = {kk: np.concatenate([np.full(pad, np.nan), vv]) for kk, vv in plan.caps.items()}
        return merged

    def _rows(self, ctx: _Ctx, coarse, evaluated: dict, best: Plan, limit: int = 15) -> list[dict]:
        """Ranked candidates for the plan chart: fully evaluated ones first
        (valid by rank, then rejected), then coarse-only estimates."""
        pre = [ctx.frozen.ball_id] if ctx.frozen else []
        lead = [ctx.t_offset] if ctx.frozen else []
        rows = []
        done = sorted(evaluated.values(), key=lambda pl: (not pl.valid, pl.key, pl.total_time))
        for pl in done:
            if pl.samples is None:
                times = []
            else:
                times = pl.leg_times
                if ctx.frozen and times:
                    times = [times[0] - ctx.t_offset] + times[1:]
            status = "chosen" if pl is best else ("valid" if pl.valid else pl.reason or "rejected")
            if pl.valid and pl.late:
                status += " (over max time)"
            rows.append({"order": pre + list(pl.order), "leg_times": lead + times, "conf": pl.conf,
                         "time": pl.total_time, "status": status, "valid": pl.valid, "plan": pl})
        for c in coarse:
            if len(rows) >= limit:
                break
            if c["order"] in evaluated:
                continue
            rows.append({"order": pre + list(c["order"]), "leg_times": lead + c["leg_times"], "conf": c["conf"],
                         "time": c["time"], "status": "estimate only", "valid": None, "plan": None})
        return rows[:limit]

    # ---- views ------------------------------------------------------------
    def refinement_grid(self, ctx: _Ctx, plan: Plan, ball_id: int, n_angle: int = 21, n_handle: int = 13,
                        angle_span: float = math.radians(60.0)):
        """Total plan time over a grid of approach angle x handle length for one
        ball of `plan` (everything else held fixed). NaN where the plan is
        invalid. This is the pixel-grid cost view."""
        base = plan.tune.get(ball_id) or Tune()
        angles = base.angle + np.linspace(-angle_span, angle_span, n_angle)
        handles = np.linspace(0.3, 1.8, n_handle)
        out = np.full((n_handle, n_angle), np.nan)
        order = tuple(b for b in plan.order if b in ctx.tracks)
        for i, h in enumerate(handles):
            for j, a in enumerate(angles):
                tune = {kk: vv.copy() for kk, vv in plan.tune.items()}
                tn = tune.setdefault(ball_id, Tune())
                tn.angle, tn.handle = float(a), float(h)
                trial = self._solve(ctx, order, tune, plan.mode, plan.extra_vias, plan.contact_time)
                if trial.valid:
                    out[i, j] = trial.total_time
        return angles, handles, out


def coarse_time(robot, dist: float) -> float:
    """Straight-line, rest-to-rest time at forward speed; a convenience for tests."""
    return straight_line_time(dist, robot.forward_speed, robot.forward_accel)
