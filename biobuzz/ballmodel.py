"""Rolling-ball motion: constant deceleration plus bounces off edges and walls.

The sim and the planner both use step_ball(); they only differ in the
deceleration they pass in (sim.true_decel vs planner.model_decel).
"""
from __future__ import annotations

import math

import numpy as np

PREDICT_DT = 0.05


def step_ball(pos: np.ndarray, vel: np.ndarray, dt: float, decel: float, field_size: float,
              rects: np.ndarray, radius: float, restitution: float):
    """Advance one ball by dt. Returns (pos, vel, distance_rolled)."""
    vx, vy = float(vel[0]), float(vel[1])
    speed = math.hypot(vx, vy)
    if speed < 1e-9:
        return pos, np.zeros(2), 0.0
    new_speed = speed - decel * dt
    if new_speed <= 0.0:
        travel = speed * speed / (2.0 * decel) if decel > 0 else speed * dt
        new_speed = 0.0
    else:
        travel = 0.5 * (speed + new_speed) * dt
    ux, uy = vx / speed, vy / speed
    x = float(pos[0]) + ux * travel
    y = float(pos[1]) + uy * travel
    vx, vy = ux * new_speed, uy * new_speed

    # field edges
    if x < radius and ux < 0:
        x, vx = 2 * radius - x, -vx * restitution
    elif x > field_size - radius and ux > 0:
        x, vx = 2 * (field_size - radius) - x, -vx * restitution
    if y < radius and uy < 0:
        y, vy = 2 * radius - y, -vy * restitution
    elif y > field_size - radius and uy > 0:
        y, vy = 2 * (field_size - radius) - y, -vy * restitution

    # walls, grown by the ball radius
    for xmin, ymin, xmax, ymax in rects:
        xmin, ymin, xmax, ymax = xmin - radius, ymin - radius, xmax + radius, ymax + radius
        if not (xmin < x < xmax and ymin < y < ymax):
            continue
        # candidate faces the ball could have come in through: (penetration, axis, new coordinate)
        cands = []
        if vx > 0:
            cands.append((x - xmin, 0, xmin))
        if vx < 0:
            cands.append((xmax - x, 0, xmax))
        if vy > 0:
            cands.append((y - ymin, 1, ymin))
        if vy < 0:
            cands.append((ymax - y, 1, ymax))
        if not cands:
            # stopped inside (only possible if it started there): push out the nearest face
            cands = [(x - xmin, 0, xmin), (xmax - x, 0, xmax), (y - ymin, 1, ymin), (ymax - y, 1, ymax)]
        _, axis, coord = min(cands)
        if axis == 0:
            x, vx = coord, -vx * restitution
        else:
            y, vy = coord, -vy * restitution

    return np.array([x, y]), np.array([vx, vy]), travel


class BallTrack:
    """Predicted positions of one ball over time (from 'now')."""

    def __init__(self, ball_id: int, pos, vel, decel: float, field_size: float, rects: np.ndarray,
                 radius: float, restitution: float, horizon: float, stationary_speed: float = 0.5,
                 region: tuple | None = None):
        self.id = ball_id
        self.region = region      # (xmin, ymin, xmax, ymax) where it may be picked up; None: anywhere
        self._xy = None
        self.pos0 = np.asarray(pos, dtype=float).copy()
        self.vel0 = np.asarray(vel, dtype=float).copy()
        self.moving = float(np.hypot(*self.vel0)) > stationary_speed
        if not self.moving:
            self.t = np.array([0.0])
            self.xy = self.pos0[None, :]
            self.vel = np.zeros((1, 2))
            self.rolled = np.array([0.0])
            return
        n = int(math.ceil(max(horizon, PREDICT_DT) / PREDICT_DT)) + 1
        t = [0.0]
        xy = [self.pos0]
        vl = [self.vel0]
        rolled = [0.0]
        p, v = self.pos0, self.vel0
        for i in range(1, n):
            p, v, d = step_ball(p, v, PREDICT_DT, decel, field_size, rects, radius, restitution)
            t.append(i * PREDICT_DT)
            xy.append(p)
            vl.append(v)
            rolled.append(rolled[-1] + d)
            if v[0] == 0.0 and v[1] == 0.0:
                break
        self.t = np.array(t)
        self.xy = np.array(xy)
        self.vel = np.array(vl)
        self.rolled = np.array(rolled)

    def in_region(self, t: float) -> bool:
        """Is the ball's centre inside the valid collect region at time t?"""
        if self.region is None:
            return True
        x, y = self.at_xy(t)
        xmin, ymin, xmax, ymax = self.region
        return xmin <= x <= xmax and ymin <= y <= ymax

    def ever_in_region(self) -> bool:
        """Is it predicted to be inside the valid collect region at any time?"""
        if self.region is None:
            return True
        lo, hi = self.region[:2], self.region[2:]
        return bool(((self.xy >= lo) & (self.xy <= hi)).all(axis=1).any())

    def at(self, t) -> np.ndarray:
        """Position at time t (scalar -> (2,), array -> (n, 2)). Holds the last
        value after the ball stops or the horizon ends."""
        if not self.moving:
            if np.ndim(t) == 0:
                return self.pos0
            return np.broadcast_to(self.pos0, (len(t), 2))
        x = np.interp(t, self.t, self.xy[:, 0])
        y = np.interp(t, self.t, self.xy[:, 1])
        return np.stack([x, y], axis=-1)

    def at_xy(self, t: float) -> tuple[float, float]:
        """Same as at(t) for one time, as plain floats (used in tight loops)."""
        if self._xy is None:
            self._xy = self.xy.tolist()
        xy = self._xy
        if not self.moving or t <= 0.0:
            return tuple(xy[0])
        if t >= self.t[-1]:
            return tuple(xy[-1])
        i = min(int(t / PREDICT_DT), len(xy) - 2)
        f = t / PREDICT_DT - i
        (x0, y0), (x1, y1) = xy[i], xy[i + 1]
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f

    def vel_at(self, t: float) -> np.ndarray:
        if not self.moving or t >= self.t[-1]:
            return np.zeros(2)
        i = min(int(t / PREDICT_DT), len(self.t) - 1)
        return self.vel[i]

    def rolled_at(self, t: float) -> float:
        """Distance the ball is predicted to roll between now and t."""
        if not self.moving:
            return 0.0
        return float(np.interp(t, self.t, self.rolled))

    def confidence(self, t: float, length_scale: float) -> float:
        """Value of collecting this ball at time t. A ball that does not move is
        worth 1; one predicted to roll `length_scale` inches before pickup is
        worth 1/e. Only a ball outside the valid collect region is worth 0."""
        if not self.in_region(t):
            return 0.0
        if length_scale <= 0:
            return 1.0
        return math.exp(-self.rolled_at(t) / length_scale)
