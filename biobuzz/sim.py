"""The simulation: moves the balls and the robot in small time steps, calls the
planner, and decides for itself (from true positions) what the robot touched.

The robot follows the planned path perfectly. Balls use sim.true_decel, which
can differ from the planner's planner.model_decel, so predictions of moving
balls are deliberately a little wrong.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from .ballmodel import step_ball
from .config import INCHES_PER_METRE, Config
from .planner import BallObs, FrozenLeg, Planner, PlanResult, RobotState, Samples


@dataclass
class SimBall:
    id: int
    pos: np.ndarray
    vel: np.ndarray
    state: str = "free"            # free | collected
    knocks: int = 0
    last_knock_t: float = -1e9


@dataclass
class SimResult:
    collected: int
    finish_time: float
    met_deadline: bool
    reached_target: bool
    knocks: int
    replans: int
    plan_ms_mean: float
    plan_ms_max: float
    wall_hit_steps: int
    events: list = field(default_factory=list)


def random_spot(cfg: Config, rng: np.random.Generator, robots, others) -> np.ndarray | None:
    """One random try at a ball position. None if it lands too close to a wall,
    a robot position or another ball (both lists of positions)."""
    r = cfg.ball.radius
    p = rng.uniform(r + 1.0, cfg.field.size - r - 1.0, 2)
    if any(np.hypot(*(p - q)) < cfg.robot.half_diagonal + r + 2.0 for q in robots):
        return None
    if any(xmin - r - 1 < p[0] < xmax + r + 1 and ymin - r - 1 < p[1] < ymax + r + 1
           for xmin, ymin, xmax, ymax in cfg.field.rects()):
        return None
    if any(np.hypot(*(p - q)) < 2 * r + 1 for q in others):
        return None
    return p


def random_balls(cfg: Config, rng: np.random.Generator) -> list[SimBall]:
    spec = cfg.scenario.random
    count = int(spec.get("count", 6))
    moving_fraction = float(spec.get("moving_fraction", 0.0))
    max_speed = float(spec.get("max_ball_speed", 0.5)) * INCHES_PER_METRE   # given in m/s
    start = np.array([cfg.scenario.start_x, cfg.scenario.start_y])
    balls: list[SimBall] = []
    tries = 0
    while len(balls) < count and tries < 10000:
        tries += 1
        p = random_spot(cfg, rng, [start], [b.pos for b in balls])
        if p is None:
            continue
        if rng.random() < moving_fraction:
            ang = rng.uniform(0, 2 * math.pi)
            v = geo.from_angle(ang) * rng.uniform(0.25 * max_speed, max_speed)
        else:
            v = np.zeros(2)
        balls.append(SimBall(len(balls), p, v))
    return balls


class World:
    def __init__(self, cfg: Config, planner: Planner | None = None):
        self.cfg = cfg
        self.planner = planner or Planner(cfg)
        self.rects = cfg.field.rects()
        self.half_l = cfg.robot.length / 2
        self.half_w = cfg.robot.width / 2
        self.reset()

    # ---- setup ---------------------------------------------------------
    def reset(self) -> None:
        sc = self.cfg.scenario
        self.t = 0.0
        self.robot = RobotState(np.array([sc.start_x, sc.start_y]), sc.start_heading, np.zeros(2))
        self.omega = 0.0
        self.held = sc.held
        self.held_start = sc.held
        if sc.balls:
            self.balls = [SimBall(i, np.array([b["x"], b["y"]], dtype=float),
                                  np.array([b.get("vx", 0.0), b.get("vy", 0.0)], dtype=float))
                          for i, b in enumerate(sc.balls)]
        else:
            rng = np.random.default_rng(int(sc.random.get("seed", 0)))
            self.balls = random_balls(self.cfg, rng)
        self.result: PlanResult | None = None
        self.plan_t0 = 0.0
        self.last_plan_t = -1e9
        self.need_replan = True
        self.finished = False
        self.reached_target = False
        self.finish_time = math.nan
        self.events: list = []
        self.plan_ms: list[float] = []
        self.wall_hit_steps = 0
        self.trail: list[np.ndarray] = [self.robot.pos.copy()]
        self.committed = False
        self._skip_commit = False

    def apply_config(self, cfg: Config) -> None:
        """Swap in new parameters without moving the robot or the balls, then
        replan from this exact moment (the viewer's live reload)."""
        self.cfg = cfg
        self.planner = Planner(cfg)
        self.rects = cfg.field.rects()
        self.half_l = cfg.robot.length / 2
        self.half_w = cfg.robot.width / 2
        self.result = None
        self.replan()

    @property
    def plan(self):
        return self.result.plan if self.result else None

    def free_balls(self) -> list[SimBall]:
        return [b for b in self.balls if b.state == "free"]

    def observations(self) -> list[BallObs]:
        return [BallObs(b.id, b.pos.copy(), b.vel.copy()) for b in self.free_balls()]

    def set_refine(self, on: bool) -> None:
        """Turn path refinement on or off and replan from this exact moment. A
        leg the robot is already committed to is left alone."""
        self.cfg.planner.refine = bool(on)
        if not self.finished:
            self.need_replan = True
            self.replan()

    # ---- rewinding (the viewer) -----------------------------------------
    _SNAP_PLAIN = ("t", "omega", "held", "result", "plan_t0", "last_plan_t", "need_replan", "finished",
                   "reached_target", "finish_time", "wall_hit_steps", "committed", "_skip_commit")

    def snapshot(self) -> dict:
        """Everything that changes during a run, cheap enough to take every step."""
        snap = {k: getattr(self, k) for k in self._SNAP_PLAIN}
        r = self.robot
        snap["robot"] = (r.pos.copy(), r.heading, r.vel.copy(), r.omega)
        snap["balls"] = [(b.id, b.pos.copy(), b.vel.copy(), b.state, b.knocks, b.last_knock_t) for b in self.balls]
        snap["n_events"], snap["n_plan_ms"], snap["n_trail"] = len(self.events), len(self.plan_ms), len(self.trail)
        return snap

    def restore(self, snap: dict) -> None:
        """Go back to a snapshot taken earlier in this run."""
        for k in self._SNAP_PLAIN:
            setattr(self, k, snap[k])
        pos, heading, vel, omega = snap["robot"]
        self.robot = RobotState(pos.copy(), heading, vel.copy(), omega)
        self.balls = [SimBall(i, p.copy(), v.copy(), st, kn, lk) for i, p, v, st, kn, lk in snap["balls"]]
        del self.events[snap["n_events"]:]
        del self.plan_ms[snap["n_plan_ms"]:]
        del self.trail[snap["n_trail"]:]

    # ---- editing by hand (the viewer) -----------------------------------
    def legal_ball_pos(self, pos) -> np.ndarray | None:
        """pos pulled inside the field, or None if it is inside a wall."""
        r = self.cfg.ball.radius
        p = np.clip(np.asarray(pos, dtype=float), r, self.cfg.field.size - r)
        for x0, y0, x1, y1 in self.rects:
            if x0 - r < p[0] < x1 + r and y0 - r < p[1] < y1 + r:
                return None
        return p

    def ball_at(self, pos, slack: float = 1.5) -> SimBall | None:
        """The free ball under a point, if any."""
        best, best_d = None, self.cfg.ball.radius + slack
        for b in self.free_balls():
            d = float(np.hypot(*(b.pos - np.asarray(pos, dtype=float))))
            if d <= best_d:
                best, best_d = b, d
        return best

    def add_ball(self, pos) -> SimBall | None:
        p = self.legal_ball_pos(pos)
        if p is None:
            return None
        ball = SimBall(max((b.id for b in self.balls), default=-1) + 1, p, np.zeros(2))
        self.balls.append(ball)
        self.balls_edited()
        return ball

    def remove_ball(self, ball_id: int) -> bool:
        n = len(self.balls)
        self.balls = [b for b in self.balls if not (b.id == ball_id and b.state == "free")]
        if len(self.balls) == n:
            return False
        self.balls_edited()
        return True

    def move_ball(self, ball_id: int, pos, replan: bool = True) -> bool:
        """Put a free ball somewhere else, at rest. With replan=False the
        caller must call balls_edited() when it has finished moving."""
        ball = next((b for b in self.balls if b.id == ball_id and b.state == "free"), None)
        p = self.legal_ball_pos(pos)
        if ball is None or p is None:
            return False
        ball.pos, ball.vel = p, np.zeros(2)
        if replan:
            self.balls_edited()
        return True

    def set_ball_velocity(self, ball_id: int, vel, replan: bool = True) -> bool:
        """Set a free ball rolling (in/s). With replan=False the caller must
        call balls_edited() when it has finished changing it."""
        ball = next((b for b in self.balls if b.id == ball_id and b.state == "free"), None)
        if ball is None:
            return False
        ball.vel = np.array(vel, dtype=float)
        if replan:
            self.balls_edited()
        return True

    def randomize_balls(self, rng: np.random.Generator, taken=()) -> bool:
        """Put every free ball somewhere random, clear of the robot, of where it
        started and of the positions in `taken`. Speeds and collected balls are
        left alone. False if there is nothing to move or no room was found."""
        free = self.free_balls()
        robots = [self.robot.pos, np.array([self.cfg.scenario.start_x, self.cfg.scenario.start_y])]
        spots: list[np.ndarray] = []
        tries = 0
        while len(spots) < len(free) and tries < 10000:
            tries += 1
            p = random_spot(self.cfg, rng, robots, spots + list(taken))
            if p is not None:
                spots.append(p)
        if not free or len(spots) < len(free):
            return False
        for b, p in zip(free, spots):
            b.pos = p
        self.balls_edited()
        return True

    def balls_edited(self) -> None:
        """Replan from scratch after a hand edit: the edit is treated like a
        collect or knock event, and the current leg is not kept frozen because
        the ball it was aimed at may have moved or gone."""
        if self.finished:
            return
        self.need_replan = True
        self._skip_commit = True
        self.replan()

    # ---- planning ------------------------------------------------------
    def _frozen_leg(self) -> FrozenLeg | None:
        """If the robot is within commit_distance of the ball it is driving at,
        return the rest of that leg so the planner leaves it alone."""
        if self._skip_commit:
            self._skip_commit = False
            return None
        plan = self.plan
        if plan is None or not plan.order or plan.samples is None:
            return None
        if self.held >= self.cfg.robot.capacity:
            return None         # filled up by another ball on the way: no space for this one
        ball_id = plan.order[0]
        ball = next((b for b in self.balls if b.id == ball_id and b.state == "free"), None)
        if ball is None:
            return None
        if float(np.hypot(*(ball.pos - self.robot.pos))) > self.cfg.planner.commit_distance:
            return None
        sm = plan.samples
        tau = self.t - self.plan_t0
        rest = np.flatnonzero((sm.leg_idx == 0) & (sm.t > tau + 1e-6))
        if len(rest) < 2:
            return None
        i0 = int(rest[0])
        c0 = int(sm.curve_idx[i0])
        # current state as the first sample, then the untouched rest of the leg
        if i0 > 0 and sm.curve_idx[i0 - 1] == c0:
            ct0 = float(np.interp(tau, sm.t[i0 - 1:i0 + 1], sm.curve_t[i0 - 1:i0 + 1]))
        else:
            ct0 = 0.0
        now = sm.state_at(tau)
        speed = float(np.hypot(*now.vel))
        tan0 = geo.unit(now.vel) if speed > 1e-6 else sm.tangent[i0]
        s_now = float(np.interp(tau, sm.t, sm.s))
        frozen = Samples(
            xy=np.vstack([now.pos, sm.xy[rest]]),
            tangent=np.vstack([tan0, sm.tangent[rest]]),
            heading=np.concatenate([[now.heading], sm.heading[rest]]),
            v=np.concatenate([[speed], sm.v[rest]]),
            t=np.concatenate([[0.0], sm.t[rest] - tau]),
            s=np.concatenate([[0.0], sm.s[rest] - s_now]),
            curve_idx=np.concatenate([[0], sm.curve_idx[rest] - c0]).astype(int),
            curve_t=np.concatenate([[ct0], sm.curve_t[rest]]),
            leg_idx=np.zeros(len(rest) + 1, dtype=int))
        last_curve = int(sm.curve_idx[rest[-1]])
        return FrozenLeg(ball_id=ball_id, samples=frozen, curves=plan.curves[c0:last_curve + 1],
                         style=plan.leg_style[0])

    def replan(self) -> None:
        frozen = self._frozen_leg()
        self.committed = frozen is not None
        time_left = self.cfg.scenario.max_time - self.t
        old, old_t0, routine = self.result, self.plan_t0, not self.need_replan
        new = self.planner.plan(self.robot, self.observations(), self.held, time_left,
                                prev=self.plan, frozen=frozen)
        # No plan from here stays clear of the walls: keep driving the current
        # one, which was checked, rather than one that is known to hit.
        if (not new.plan.valid and old is not None and old.plan.valid
                and self.t - old_t0 < old.plan.total_time):
            self.last_plan_t = self.t
            self.need_replan = False
            self.plan_ms.append(new.compute_ms)
            return
        # A routine replan (nothing was collected or knocked) that keeps the
        # same order while no ball is moving, and is not faster than what
        # is left of the current plan changes nothing useful: keep driving the
        # current plan so its timing does not creep.
        if routine and old is not None and old.plan.valid and new.plan.order == old.plan.order:
            nothing_moving = all(float(np.hypot(*b.vel)) < 0.5 for b in self.free_balls())
            remaining = old.plan.total_time - (self.t - old_t0)
            if nothing_moving and remaining <= new.plan.total_time + 1e-9:
                self.last_plan_t = self.t
                self.plan_ms.append(new.compute_ms)
                return
        self.result = new
        self.plan_t0 = self.t
        self.last_plan_t = self.t
        self.need_replan = False
        self.plan_ms.append(self.result.compute_ms)

    # ---- one step ------------------------------------------------------
    def step(self) -> bool:
        """Advance by sim.dt. Returns False once the run is over."""
        if self.finished:
            return False
        sim = self.cfg.sim
        due = not sim.replan_only_on_pickup and self.t - self.last_plan_t >= sim.replan_period - 1e-9
        if self.need_replan or due:
            self.replan()

        dt = sim.dt
        self.t += dt

        # balls
        bp = self.cfg.ball
        for b in self.free_balls():
            b.pos, b.vel, _ = step_ball(b.pos, b.vel, dt, sim.true_decel, self.cfg.field.size,
                                        self.rects, bp.radius, bp.wall_restitution)

        # robot follows the plan exactly
        prev_heading = self.robot.heading
        self.robot = self.plan.samples.state_at(self.t - self.plan_t0)
        self.omega = (self.robot.heading - prev_heading) / dt
        self.robot.omega = self.omega
        self.trail.append(self.robot.pos.copy())
        if self.planner.body_hits_wall(self.robot.pos[None, :], np.array([self.robot.heading]))[0]:
            self.wall_hit_steps += 1

        self._contacts()

        # done when the path to the target has been driven to its end, even if
        # a ball on it was missed: without a pickup there is no new plan
        plan = self.plan
        tau = self.t - self.plan_t0
        target = self.planner.target
        if tau >= plan.total_time - 1e-9 and not self.need_replan:
            if float(np.hypot(*(self.robot.pos - target))) < 1.0:
                self.finished = True
                self.reached_target = True
                self.finish_time = self.t
        if self.t > 3.0 * self.cfg.scenario.max_time + 5.0:
            self.finished = True
            self.finish_time = self.t
        return not self.finished

    def _contacts(self) -> None:
        cfg = self.cfg
        r = cfg.ball.radius
        c, s = math.cos(self.robot.heading), math.sin(self.robot.heading)
        for b in self.free_balls():
            x, y = geo.to_robot_frame(b.pos, self.robot.pos, self.robot.heading)
            x, y = float(x), float(y)
            if not bool(geo.circle_rect_overlap(x, y, self.half_l, self.half_w, r)):
                continue
            # velocity of the robot surface at the ball, including spin
            offset = b.pos - self.robot.pos
            v_point = self.robot.vel + self.omega * np.array([-offset[1], offset[0]])
            rel = b.vel - v_point
            rvx = c * rel[0] + s * rel[1]
            rvy = -s * rel[0] + c * rel[1]
            kind = geo.classify_contact(x, y, rvx, rvy, self.half_l, self.half_w, cfg.robot.intake_angle)
            if kind == "collect" and self.held < cfg.robot.capacity:
                b.state = "collected"
                self.held += 1
                self.events.append((self.t, "collect", b.id))
                self.need_replan = True
                continue
            # knocked: bounce off the face it touched and push it clear
            n_r = geo.contact_normal(x, y, self.half_l, self.half_w)
            n_w = np.array([c * n_r[0] - s * n_r[1], s * n_r[0] + c * n_r[1]])
            vn = float(rel @ n_w)
            if vn < 0:
                rel = rel - (1.0 + cfg.ball.robot_restitution) * vn * n_w
                b.vel = v_point + rel
            cx = min(max(x, -self.half_l), self.half_l)
            cy = min(max(y, -self.half_w), self.half_w)
            if abs(x) <= self.half_l and abs(y) <= self.half_w:
                # centre is inside the body: move it out through the nearest face
                if self.half_l - abs(x) < self.half_w - abs(y):
                    cx = math.copysign(self.half_l, x)
                else:
                    cy = math.copysign(self.half_w, y)
            px, py = cx + n_r[0] * (r + 0.01), cy + n_r[1] * (r + 0.01)
            b.pos = self.robot.pos + np.array([c * px - s * py, s * px + c * py])
            if self.t - b.last_knock_t > cfg.sim.knock_cooldown:
                b.knocks += 1
                self.events.append((self.t, "knock", b.id))
                if not cfg.sim.replan_only_on_pickup:
                    self.need_replan = True
            b.last_knock_t = self.t

    # ---- whole run -----------------------------------------------------
    def run(self) -> SimResult:
        while self.step():
            pass
        return self.summary()

    def summary(self) -> SimResult:
        ms = self.plan_ms or [0.0]
        return SimResult(
            collected=self.held - self.held_start,
            finish_time=self.finish_time,
            met_deadline=bool(self.reached_target and self.finish_time <= self.cfg.scenario.max_time + 1e-6),
            reached_target=self.reached_target,
            knocks=sum(b.knocks for b in self.balls),
            replans=len(self.plan_ms),
            plan_ms_mean=float(np.mean(ms)), plan_ms_max=float(np.max(ms)),
            wall_hit_steps=self.wall_hit_steps, events=list(self.events))
