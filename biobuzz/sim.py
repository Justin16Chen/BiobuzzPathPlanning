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
from .config import Config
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


def random_balls(cfg: Config, rng: np.random.Generator) -> list[SimBall]:
    spec = cfg.scenario.random
    count = int(spec.get("count", 6))
    moving_fraction = float(spec.get("moving_fraction", 0.0))
    max_speed = float(spec.get("max_ball_speed", 20.0))
    r = cfg.ball.radius
    size = cfg.field.size
    rects = cfg.field.rects()
    start = np.array([cfg.scenario.start_x, cfg.scenario.start_y])
    keep_clear = cfg.robot.half_diagonal + r + 2.0
    balls: list[SimBall] = []
    tries = 0
    while len(balls) < count and tries < 10000:
        tries += 1
        p = rng.uniform(r + 1.0, size - r - 1.0, 2)
        if np.hypot(*(p - start)) < keep_clear:
            continue
        if any(xmin - r - 1 < p[0] < xmax + r + 1 and ymin - r - 1 < p[1] < ymax + r + 1
               for xmin, ymin, xmax, ymax in rects):
            continue
        if any(np.hypot(*(p - b.pos)) < 2 * r + 1 for b in balls):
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

    # ---- planning ------------------------------------------------------
    def _frozen_leg(self) -> FrozenLeg | None:
        """If the robot is within commit_distance of the ball it is driving at,
        return the rest of that leg so the planner leaves it alone."""
        plan = self.plan
        if plan is None or not plan.order or plan.samples is None:
            return None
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
        return FrozenLeg(ball_id=ball_id, samples=frozen, curves=plan.curves[c0:last_curve + 1])

    def replan(self) -> None:
        frozen = self._frozen_leg()
        self.committed = frozen is not None
        time_left = self.cfg.scenario.max_time - self.t
        old, old_t0, routine = self.result, self.plan_t0, not self.need_replan
        new = self.planner.plan(self.robot, self.observations(), self.held, time_left,
                                prev=self.plan, frozen=frozen)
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
        if self.need_replan or self.t - self.last_plan_t >= sim.replan_period - 1e-9:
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

        # done when the path to the target has been driven to its end
        plan = self.plan
        tau = self.t - self.plan_t0
        target = self.planner.target
        if not plan.order and tau >= plan.total_time - 1e-9:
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
