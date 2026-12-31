"""Small geometry helpers: angles, cubic Bezier curves, robot rectangle tests."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    """Wrap an angle (or array) to (-pi, pi]."""
    if isinstance(a, float):        # the common case, without numpy's overhead
        return (a + math.pi) % (2 * math.pi) - math.pi
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def unit(v) -> np.ndarray:
    x, y = float(v[0]), float(v[1])
    n = math.hypot(x, y)
    if n < 1e-9:
        return np.zeros(2)
    return np.array((x / n, y / n))


def from_angle(a: float) -> np.ndarray:
    return np.array([math.cos(a), math.sin(a)])


def angle_of(v) -> float:
    return math.atan2(v[1], v[0])


def angle_between(a, b) -> float:
    """Unsigned angle between two vectors, 0..pi."""
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    n = math.hypot(ax, ay) * math.hypot(bx, by)
    return math.acos(max(-1.0, min(1.0, (ax * bx + ay * by) / n))) if n > 1e-18 else 0.5 * math.pi


def rotate(v, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


_BASIS: dict = {}     # sample count -> polynomial weights, see Bezier.sample


@dataclass
class Bezier:
    """Cubic Bezier: B(t) = u^3 P0 + 3u^2 t P1 + 3u t^2 P2 + t^3 P3."""
    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray

    def point(self, t):
        t = np.asarray(t, dtype=float)[..., None]
        u = 1.0 - t
        return u**3 * self.p0 + 3 * u**2 * t * self.p1 + 3 * u * t**2 * self.p2 + t**3 * self.p3

    def deriv(self, t):
        t = np.asarray(t, dtype=float)[..., None]
        u = 1.0 - t
        return (3 * u**2 * (self.p1 - self.p0) + 6 * u * t * (self.p2 - self.p1)
                + 3 * t**2 * (self.p3 - self.p2))

    def deriv2(self, t):
        t = np.asarray(t, dtype=float)[..., None]
        u = 1.0 - t
        return (6 * u * (self.p2 - 2 * self.p1 + self.p0)
                + 6 * t * (self.p3 - 2 * self.p2 + self.p1))

    def sample(self, n: int):
        """Points, first and second derivatives at t = 0, 1/n, ..., 1. The
        polynomial weights are kept per n, so this is three small products."""
        w = _BASIS.get(n)
        if w is None:
            t = np.linspace(0.0, 1.0, n + 1)
            u = 1.0 - t
            w = _BASIS[n] = (
                np.stack([u**3, 3 * u**2 * t, 3 * u * t**2, t**3], axis=1),
                np.stack([-3 * u**2, 3 * u**2 - 6 * u * t, 6 * u * t - 3 * t**2, 3 * t**2], axis=1),
                np.stack([6 * u, 6 * t - 12 * u, 6 * u - 12 * t, 6 * t], axis=1))
        ctrl = np.array([self.p0, self.p1, self.p2, self.p3])
        return w[0].dot(ctrl), w[1].dot(ctrl), w[2].dot(ctrl)

    def length_estimate(self) -> float:
        """Average of chord and control polygon; good enough to pick a sample count."""
        (ax, ay), (bx, by), (cx, cy), (dx, dy) = (q.tolist() for q in (self.p0, self.p1, self.p2, self.p3))
        chord = math.hypot(dx - ax, dy - ay)
        poly = math.hypot(bx - ax, by - ay) + math.hypot(cx - bx, cy - by) + math.hypot(dx - cx, dy - cy)
        return 0.5 * (chord + poly)

    def control_points(self) -> list[list[float]]:
        return [self.p0.tolist(), self.p1.tolist(), self.p2.tolist(), self.p3.tolist()]


def robot_corners(pos, heading, length: float, width: float) -> np.ndarray:
    """Corners (..., 4, 2) of the robot rectangle. Order: front-left, front-right,
    back-right, back-left. Accepts arrays of poses."""
    pos = np.asarray(pos, dtype=float)
    heading = np.asarray(heading, dtype=float)
    c, s = np.cos(heading), np.sin(heading)
    fwd = np.stack([c, s], axis=-1) * (length / 2)
    left = np.stack([-s, c], axis=-1) * (width / 2)
    return np.stack([pos + fwd + left, pos + fwd - left, pos - fwd - left, pos - fwd + left], axis=-2)


def robot_outline_points(pos, heading, length: float, width: float) -> np.ndarray:
    """Corners plus edge midpoints (..., 8, 2); used for wall collision checks so
    a thin wall cannot slip between two corners."""
    c = robot_corners(pos, heading, length, width)
    mids = 0.5 * (c + np.roll(c, -1, axis=-2))
    return np.concatenate([c, mids], axis=-2)


def to_robot_frame(points, pos, heading):
    """World points -> robot frame (x forward, y left). Broadcasts."""
    d = np.asarray(points, dtype=float) - np.asarray(pos, dtype=float)
    c, s = np.cos(heading), np.sin(heading)
    x = c * d[..., 0] + s * d[..., 1]
    y = -s * d[..., 0] + c * d[..., 1]
    return x, y


def circle_rect_overlap(x, y, half_l: float, half_w: float, radius: float):
    """True where a circle at robot-frame (x, y) overlaps the robot rectangle."""
    dx = np.maximum(np.abs(x) - half_l, 0.0)
    dy = np.maximum(np.abs(y) - half_w, 0.0)
    return dx * dx + dy * dy <= radius * radius


def classify_contact(x: float, y: float, rvx: float, rvy: float,
                     half_l: float, half_w: float, intake_angle: float, edge_margin: float = 0.0) -> str:
    """Decide what happens when a ball first touches the robot.

    (x, y) is the ball centre and (rvx, rvy) the ball's velocity relative to the
    robot, both in the robot frame (x forward, y left).

    'collect' needs the ball to be on the front face (centre within the face's
    width, ahead of it) and to be coming in within intake_angle of straight-on.
    Anything else is a 'knock'.

    edge_margin narrows the usable width of the front face. The sim uses 0;
    the planner uses a positive value so it never counts on a ball that would
    only just catch the corner.
    """
    on_front = x >= half_l - 1e-6 and abs(y) <= half_w - edge_margin
    if not on_front:
        return "knock"
    speed = math.hypot(rvx, rvy)
    if speed < 1e-6:
        return "knock"
    # straight-on means the ball moves along -x in the robot frame
    off_axis = math.acos(max(-1.0, min(1.0, -rvx / speed)))
    return "collect" if off_axis <= intake_angle + 1e-9 else "knock"


def contact_normal(x: float, y: float, half_l: float, half_w: float) -> np.ndarray:
    """Outward normal (robot frame) of the face a ball at (x, y) is touching."""
    px = abs(x) - half_l
    py = abs(y) - half_w
    if px > 0 and py > 0:  # corner
        return unit([math.copysign(px, x), math.copysign(py, y)])
    if px >= py:
        return np.array([math.copysign(1.0, x), 0.0])
    return np.array([0.0, math.copysign(1.0, y)])
