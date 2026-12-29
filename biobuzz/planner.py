"""Ball-collection planner.

Pipeline for one call to Planner.plan():

 1. Predict every ball's motion (BallTrack).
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
from dataclasses import dataclass, field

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

    def copy(self) -> "Tune":
        return Tune(self.angle, self.handle, self.heading)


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
    curves: list = field(default_factory=list)
    curve_leg: list = field(default_factory=list)
    leg_ball: list = field(default_factory=list)    # ball id per leg, None for the target leg
    leg_end_time: list = field(default_factory=list)
    samples: Samples | None = None
    caps: dict | None = None
    tune: dict = field(default_factory=dict)
    mode: str = "bisector"
    extra_vias: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)       # refinement steps, for the viewer
    frozen_curves: int = 0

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

    def export(self, target_spacing: float) -> dict:
        """The path in the form the robot follows: cubic Bezier curves, each with
        speed targets and heading targets keyed by the Bezier parameter t."""
        sm = self.samples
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
                "control_points": curve.control_points(),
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


@dataclass
class PlanResult:
    plan: Plan
    rows: list            # ranked candidates for the plan chart
    compute_ms: float
    ctx: "_Ctx"
    n_orders: int = 0
    n_evals: int = 0


@dataclass
class _Ctx:
    start: RobotState
    tracks: dict
    held: int
    time_left: float
    t_offset: float = 0.0
    frozen: FrozenLeg | None = None


# --------------------------------------------------------------------------
# planner
# --------------------------------------------------------------------------
_FEASIBLE_OFFSETS = [0.0]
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
        self.half_l = self.robot.length / 2
        self.half_w = self.robot.width / 2
        self.radius = cfg.ball.radius
        self.standoff = self.half_l + self.radius - self.p.overdrive
        # the planner only counts on a pickup that is inside the real limits by a margin
        self.plan_intake_angle = max(self.robot.intake_angle - self.p.intake_angle_margin, math.radians(5.0))
        thick = min([w.thickness for w in cfg.field.walls], default=2.0)
        self._perim = self._perimeter_template(max(1.0, 0.75 * thick))
        self._dist_cache: dict = {}
        self.n_evals = 0

    # ---- small helpers -----------------------------------------------------
    def _perimeter_template(self, spacing: float) -> np.ndarray:
        """Points around the robot outline in the robot frame, close enough
        together that a wall cannot pass between two of them."""
        hl, hw = self.half_l, self.half_w
        nx = max(2, int(math.ceil(2 * hl / spacing)) + 1)
        ny = max(2, int(math.ceil(2 * hw / spacing)) + 1)
        xs = np.linspace(-hl, hl, nx)
        ys = np.linspace(-hw, hw, ny)
        pts = ([(x, hw) for x in xs] + [(x, -hw) for x in xs]
               + [(hl, y) for y in ys[1:-1]] + [(-hl, y) for y in ys[1:-1]])
        return np.array(pts)

    def body_hits_wall(self, xy: np.ndarray, heading: np.ndarray) -> np.ndarray:
        """For each pose, True if the robot rectangle leaves the field or
        overlaps a wall."""
        xy = np.atleast_2d(xy)
        heading = np.atleast_1d(heading)
        c, s = np.cos(heading)[:, None], np.sin(heading)[:, None]
        px, py = self._perim[:, 0][None, :], self._perim[:, 1][None, :]
        wx = xy[:, 0:1] + c * px - s * py
        wy = xy[:, 1:2] + s * px + c * py
        eps = 1e-6
        bad = (wx < -eps) | (wx > self.field_size + eps) | (wy < -eps) | (wy > self.field_size + eps)
        for xmin, ymin, xmax, ymax in self.rects:
            bad |= (wx > xmin) & (wx < xmax) & (wy > ymin) & (wy < ymax)
        return bad.any(axis=1)

    def _dist(self, a, b) -> float:
        key = (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2))
        d = self._dist_cache.get(key)
        if d is None:
            d = self.grid.route_length(a, b)
            if len(self._dist_cache) > 200000:
                self._dist_cache.clear()
            self._dist_cache[key] = d
        return d

    def _turn_penalty(self, d_in, d_out) -> float:
        """Rough time lost changing direction: a full reversal costs about one
        brake-and-accelerate, v / a."""
        if d_in is None:
            return 0.0
        cosang = max(-1.0, min(1.0, float(d_in @ d_out)))
        return (self.robot.forward_speed / self.robot.forward_accel) * 0.5 * (1.0 - cosang)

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
        max_len = max(0, self.robot.capacity - ctx.held)
        if self.p.strategy == "greedy":
            max_len = min(max_len, 1)
        ids = list(ctx.tracks.keys())
        target = self.target
        start_dir = geo.unit(ctx.start.vel) if speed0 > 5.0 else None
        out = []

        def visit(pos, t, d_in, conf, order, legs, guess, remaining):
            d_t = self._dist(pos, target)
            if math.isfinite(d_t):
                dir_t = geo.unit(target - pos)
                leg = d_t / v + self._turn_penalty(d_in, dir_t) + stop_over
                total = t + leg
                if total <= budget or not order:
                    out.append({"order": tuple(order), "conf": conf, "time": total,
                                "leg_times": legs + [leg], "guess": dict(guess)})
            if len(order) >= max_len:
                return
            for b in remaining:
                tr = ctx.tracks[b]
                if tr.moving:
                    t_arr = t
                    bp = tr.at(t)
                    for _ in range(3):
                        d = self._dist(pos, bp)
                        if not math.isfinite(d):
                            break
                        t_arr = t + d / v
                        bp = tr.at(t_arr)
                    d = self._dist(pos, bp)
                else:
                    bp = tr.pos0
                    d = self._dist(pos, bp)
                if not math.isfinite(d):
                    continue
                dir_b = geo.unit(bp - pos)
                leg = d / v + self._turn_penalty(d_in, dir_b)
                t_arr = t + leg
                # cannot possibly still reach the target in time
                if t_arr + float(np.hypot(*(target - bp))) / v > budget:
                    continue
                visit(bp, t_arr, dir_b, conf + tr.confidence(t_arr, self.p.confidence_length),
                      order + [b], legs + [leg], {**guess, b: t_arr}, [r for r in remaining if r != b])

        frozen_conf = ctx.frozen.conf if ctx.frozen else 0.0
        visit(ctx.start.pos, ctx.t_offset + start_over, start_dir, frozen_conf, [], [], {}, ids)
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

    def _build(self, ctx: _Ctx, order, ball_pos: dict, tune: dict, mode: str, extra_vias: dict) -> Plan:
        """Build curves, profile and contacts for one order with fixed ball
        positions. Returns a Plan (valid or not, with the reason)."""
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
                if self._pose_ok(w, h):
                    chosen = (d, w, h)
                    break
            if chosen is None:
                plan.reason = f"ball {b} unreachable"
                return plan
            dirs.append(chosen[0])
            way.append(chosen[1])
            heads.append(chosen[2])
        way.append(T)

        # per-leg polylines (A* corners plus any knock-avoidance points)
        polys = []
        for j in range(k + 1):
            chain = [way[j]] + [v for _, v in sorted(extra_vias.get(j, []), key=lambda e: e[0])] + [way[j + 1]]
            poly = [chain[0]]
            for a, b_ in zip(chain[:-1], chain[1:]):
                r = self.grid.route(a, b_)
                if r is None:
                    plan.reason = "no route"
                    return plan
                poly += r[1:]
            # drop repeated points
            clean = [poly[0]]
            for q in poly[1:]:
                if np.hypot(*(q - clean[-1])) > 1e-6:
                    clean.append(q)
            if len(clean) < 2:
                clean.append(clean[0] + geo.from_angle(heads[j]) * 0.5)
            polys.append(clean)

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

        # Bezier curves
        curves, curve_leg = [], []
        for j, poly in enumerate(polys):
            segs = [geo.unit(b_ - a) for a, b_ in zip(poly[:-1], poly[1:])]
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
            nseg = len(segs)
            for i in range(nseg):
                a, b_ = poly[i], poly[i + 1]
                length = float(np.hypot(*(b_ - a)))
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
                if j == 0 and i == 0 and start_tan is not None:
                    # moving start: the handle is roughly the distance needed to change direction
                    stop = speed0 * speed0 / (2.0 * self.robot.forward_accel)
                    cp1 = min(max(stop, 0.1 * length), 0.5 * length)
                cp1 = min(cp1, 0.6 * length)
                cp2 = min(cp2, 0.6 * length)
                curve = geo.Bezier(a, a + entry * cp1, b_ - exit_ * cp2, b_)
                # a curve bulges to the outside of a turn; pull it in if that hits something
                if self.grid.line_of_sight(a, b_):
                    probe = np.linspace(0.0, 1.0, 13)
                    for _ in range(4):
                        if not self.grid.points_blocked(curve.point(probe)).any():
                            break
                        cp1 *= 0.5
                        cp2 *= 0.5
                        curve = geo.Bezier(a, a + entry * cp1, b_ - exit_ * cp2, b_)
                curves.append(curve)
                curve_leg.append(j)

        # sample
        xy, tan, kap, cidx, ct, lidx = [], [], [], [], [], []
        zero_idx, leg_last = [], []
        count = 0
        for ci, curve in enumerate(curves):
            n = max(4, int(math.ceil(curve.length_estimate() / p.sample_spacing)))
            ts = np.linspace(0.0, 1.0, n + 1)
            if ci > 0:
                ts = ts[1:]
            pts = curve.point(ts)
            d1 = curve.deriv(ts)
            d2 = curve.deriv2(ts)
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
            lidx.append(np.full(len(ts), curve_leg[ci]))
            count += len(ts)
            if ci == len(curves) - 1 or curve_leg[ci + 1] != curve_leg[ci]:
                leg_last.append(count - 1)
        xy = np.vstack(xy)
        tan = np.vstack(tan)
        kap = np.concatenate(kap)
        cidx = np.concatenate(cidx)
        ct = np.concatenate(ct)
        lidx = np.concatenate(lidx)
        seg_len = np.hypot(*np.diff(xy, axis=0).T)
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
        for j in range(k + 1):
            last_i = leg_last[j]
            h_next = h_cur + float(geo.wrap(heads[j + 1] - h_cur))
            seg_s = s[first:last_i + 1] - s[first]
            span = float(seg_s[-1])
            settle = p.heading_settle_dist if j < k else 0.0
            # Only turn while in open space: close to a wall (pickup against a
            # wall, or backing away from one) the heading is held so the
            # corners do not swing into it.
            open_idx = np.flatnonzero(~self.grid.points_blocked(xy[first:last_i + 1]))
            if len(open_idx):
                rot_a = float(seg_s[open_idx[0]])
                rot_b = min(float(seg_s[open_idx[-1]]), span - min(settle, 0.5 * span))
            else:
                rot_a, rot_b = 0.0, span - min(settle, 0.5 * span)
            if rot_b - rot_a < 1.0:
                rot_a, rot_b = 0.0, span
            rot_len = rot_b - rot_a
            if rot_len > 1e-9 and abs(h_next - h_cur) > 1e-9:
                u = np.clip((seg_s - rot_a) / rot_len, 0.0, 1.0)
                ramp = min(p.heading_ramp_dist / rot_len, 1.0 / 3.0)
                spinning = (j == 0 and rot_a == 0.0 and ctx.start.omega * (h_next - h_cur) > 0
                            and abs(ctx.start.omega) > 0.2)
                rate = np.minimum(1.0, (1.0 - u) / ramp)
                if not spinning:
                    rate = np.minimum(rate, u / ramp)
                rate = np.maximum(rate, 0.0)
                frac = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(u))])
                frac = frac / frac[-1] if frac[-1] > 1e-12 else np.ones_like(frac)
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
        plan.leg_end_time = [float(t[i]) for i in leg_last]
        plan.samples = Samples(xy=xy, tangent=tan, heading=heading, v=prof.v, t=t, s=s,
                               curve_idx=cidx, curve_t=ct, leg_idx=lidx)
        plan.caps = prof.caps
        plan.total_time = float(t[-1])

        # Contacts: step along the path and see what the robot body touches.
        # Where the robot turns a lot between two samples (turning nearly on
        # the spot), extra poses are interpolated so a swinging corner cannot
        # pass through a ball unnoticed.
        vel = tan * prof.v[:, None]
        omega = prof.omega
        c_xy, c_h, c_t, c_vel, c_om = xy, heading, t, vel, omega
        c_src = np.arange(len(t))
        if len(t) > 1:
            sub = np.maximum(1, np.ceil(np.abs(np.diff(heading)) / 0.08).astype(int))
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
        for bid, tr in ctx.tracks.items():
            bp = tr.at(c_t)
            dx = bp[:, 0] - c_xy[:, 0]
            dy = bp[:, 1] - c_xy[:, 1]
            rx = cosh * dx + sinh * dy
            ry = -sinh * dx + cosh * dy
            hit = np.flatnonzero(geo.circle_rect_overlap(rx, ry, self.half_l, self.half_w, self.radius))
            if len(hit):
                i = int(hit[0])
                events.append((float(c_t[i]), i, bid, float(rx[i]), float(ry[i])))
        events.sort()
        held = ctx.held + (1 if ctx.frozen else 0)
        conf_sum = ctx.frozen.conf if ctx.frozen else 0.0
        got, lost = set(), set()
        for tt, i, bid, rx, ry in events:
            tr = ctx.tracks[bid]
            # robot surface velocity at the ball, including spin, as the sim does
            off = tr.at(tt) - c_xy[i]
            v_point = c_vel[i] + c_om[i] * np.array([-off[1], off[0]])
            rel = tr.vel_at(tt) - v_point
            rvx = cosh[i] * rel[0] + sinh[i] * rel[1]
            rvy = -sinh[i] * rel[0] + cosh[i] * rel[1]
            kind = geo.classify_contact(rx, ry, rvx, rvy, self.half_l, self.half_w, self.plan_intake_angle,
                                        edge_margin=p.intake_edge_margin)
            plan.contact_time[bid] = tt
            if kind == "collect" and held < self.robot.capacity:
                held += 1
                c = tr.confidence(tt, p.confidence_length)
                conf_sum += c
                got.add(bid)
                plan.collected.append((bid, tt, c))
            else:
                lost.add(bid)
                plan.knocked.append((bid, tt, int(c_src[i])))
        plan.conf = conf_sum
        plan.tier = int(round(conf_sum / p.confidence_resolution)) if p.confidence_resolution > 0 else 0
        if p.confidence_resolution <= 0:
            plan.tier = conf_sum

        if self.body_hits_wall(xy, heading).any():
            plan.reason = "hits wall"
            return plan
        for b in order:
            if b not in got:
                plan.reason = f"knocks ball {b}" if b in lost else f"misses ball {b}"
                return plan
        # Orders with balls must finish deadline_margin early: later replans
        # tend to come out slightly slower than the first estimate.
        if order and plan.total_time > ctx.time_left - p.deadline_margin:
            plan.reason = "over max time"
            return plan
        if plan.total_time > ctx.time_left:
            plan.late = True
        plan.valid = True
        return plan

    def _solve(self, ctx: _Ctx, order, tune: dict, mode: str, extra_vias: dict, guess: dict | None) -> Plan:
        """_build, repeated so moving balls are aimed at where they will be when
        the robot actually gets there."""
        times = dict(guess) if guess else self._coarse_walk(ctx, order)
        for b in order:
            times.setdefault(b, ctx.t_offset)
        any_moving = any(ctx.tracks[b].moving for b in order)
        plan = None
        for _ in range(3 if any_moving else 1):
            ball_pos = {b: ctx.tracks[b].at(times[b]) for b in order}
            plan = self._build(ctx, order, ball_pos, tune, mode, extra_vias)
            if plan.samples is None or not any_moving:
                break
            shift = 0.0
            for j, b in enumerate(order):
                new_t = plan.contact_time.get(b, plan.leg_end_time[j])
                shift = max(shift, float(np.hypot(*(ctx.tracks[b].at(new_t) - ball_pos[b]))))
                times[b] = new_t
            if shift < 1.0:
                break
        return plan

    def evaluate(self, ctx: _Ctx, order, tune: dict | None = None, mode: str = "bisector",
                 extra_vias: dict | None = None, guess: dict | None = None, avoid: bool = True) -> Plan:
        """Full evaluation of one order, including trying to curve around balls
        that the robot body would knock on the way."""
        tune = tune or {}
        extra_vias = extra_vias or {}
        plan = self._solve(ctx, order, tune, mode, extra_vias, guess)
        if not avoid:
            return plan
        # sideways shift needed to pass a ball: tight if the robot is square to
        # its travel direction, wide if it could be at any angle
        clears = (self.half_w + self.radius + self.p.knock_clearance,
                  self.robot.half_diagonal + self.radius + self.p.knock_clearance)
        for _ in range(2):
            if plan.samples is None or not plan.knocked or plan.reason in ("hits wall", "no route"):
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
                alt = self._solve(ctx, order, tune, mode, vias, guess)
                if alt.samples is None or alt.reason in ("hits wall", "no route"):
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
        return plan

    # ---- 3. refinement ------------------------------------------------------
    def refine(self, ctx: _Ctx, plan: Plan, rounds: int | None = None, start_scale: float = 1.0) -> Plan:
        """Halving step search over each ball's approach angle, handle length
        and heading offset. Keeps a change only if the plan stays valid, knocks
        nothing new, and ranks better."""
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
                        trial = self._solve(ctx, plan.order, tune, best.mode, best.extra_vias, best.contact_time)
                        if not trial.valid or trial.key >= best.key:
                            continue
                        if {kb for kb, _, _ in trial.knocked} - base_knocked:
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
                                     self.radius, self.cfg.ball.wall_restitution, horizon)
        if frozen is not None:
            end = frozen.samples
            start = RobotState(end.xy[-1].copy(), float(end.heading[-1]), end.tangent[-1] * float(end.v[-1]))
            return _Ctx(start=start, tracks=tracks, held=held, time_left=time_left,
                        t_offset=float(end.t[-1]), frozen=frozen)
        return _Ctx(start=state, tracks=tracks, held=held, time_left=time_left)

    def plan(self, state: RobotState, balls: list[BallObs], held: int, time_left: float,
             prev: Plan | None = None, frozen: FrozenLeg | None = None) -> PlanResult:
        """Plan from `state`. `prev` is the plan currently being followed (used
        to avoid flip-flopping and to warm-start refinement). `frozen` is the
        rest of a leg that must not change."""
        t0 = time.perf_counter()
        self.n_evals = 0
        ctx = self.make_context(state, balls, held, time_left, frozen)
        coarse = self._enumerate(ctx)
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
            hint = {b: tn.copy() for b, tn in prev.tune.items() if b in ctx.tracks}

        evaluated: dict[tuple, Plan] = {}

        def run(order, guess=None):
            order = tuple(order)
            if order in evaluated:
                return evaluated[order]
            cands = []
            if order and order == prev_order and hint:
                cands.append(self.evaluate(ctx, order, {b: hint[b].copy() for b in order if b in hint},
                                           prev.mode, guess=guess))
            if not cands or not cands[0].valid:
                cands.append(self.evaluate(ctx, order, guess=guess))
            if order and not any(c.valid for c in cands):
                cands.append(self.evaluate(ctx, order, mode="straight", guess=guess))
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
            for c in by_len[n][: self.p.eval_top]:
                pl = run(c["order"], c["guess"])
                found = found or pl.valid
                if pl.valid and self.p.strategy == "greedy":
                    break
            if found:
                break
        if prev_order:
            run(prev_order)

        ranked = sorted((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key)
        if self.p.strategy != "greedy":
            for pl in ranked[: self.p.refine_top]:
                if not pl.order:
                    continue
                warm = pl.order == prev_order and bool(hint)
                if warm:
                    refined = self.refine(ctx, pl, rounds=1, start_scale=0.5 ** (self.p.refine_rounds - 1))
                else:
                    refined = self.refine(ctx, pl)
                evaluated[pl.order] = refined
            ranked = sorted((pl for pl in evaluated.values() if pl.valid), key=lambda pl: pl.key)

        if ranked:
            best = ranked[0]
        else:
            best = evaluated[()]  # nothing valid: head for the target anyway
        if self.p.strategy == "greedy" and ranked:
            with_ball = [pl for pl in ranked if pl.order]
            best = with_ball[0] if with_ball else ranked[0]

        # do not switch order for a marginal gain
        if (self.p.strategy != "greedy" and prev_order and best.order != prev_order
                and prev_order in evaluated):
            old = evaluated[prev_order]
            if old.valid and old.tier >= best.tier and old.total_time <= best.total_time + self.p.switch_margin_time:
                best = old

        rows = self._rows(ctx, coarse, evaluated, best)
        if frozen is not None:
            best = self._prepend_frozen(frozen, best)
        ms = (time.perf_counter() - t0) * 1000.0
        return PlanResult(plan=best, rows=rows, compute_ms=ms, ctx=ctx,
                          n_orders=len(coarse), n_evals=self.n_evals)

    def _prepend_frozen(self, frozen: FrozenLeg, plan: Plan) -> Plan:
        merged = Plan(order=(frozen.ball_id,) + plan.order, valid=plan.valid, reason=plan.reason,
                      late=plan.late, total_time=plan.total_time, conf=plan.conf, tier=plan.tier,
                      collected=[(frozen.ball_id, float(frozen.samples.t[-1]), frozen.conf)] + plan.collected,
                      knocked=[(b, t, i + len(frozen.samples.t)) for b, t, i in plan.knocked],
                      contact_time=plan.contact_time, tune=plan.tune, mode=plan.mode,
                      extra_vias=plan.extra_vias, trace=plan.trace)
        merged.curves = list(frozen.curves) + list(plan.curves)
        merged.curve_leg = [0] * len(frozen.curves) + [j + 1 for j in plan.curve_leg]
        merged.leg_ball = [frozen.ball_id] + list(plan.leg_ball)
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
