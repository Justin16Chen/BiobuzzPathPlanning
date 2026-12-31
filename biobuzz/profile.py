"""Speed profile along a sampled path, and the time it takes.

The path is a list of samples with position, unit tangent, curvature and
heading. Four caps limit speed at each sample:

  direction   speed table looked up by dot(travel direction, forward direction)
  spin        spinning uses up wheel speed, so translation shrinks linearly:
              v <= v_dir * (1 - |omega| / max_spin), with omega = dtheta/ds * v
  corner      sideways acceleration v^2 * curvature must fit in the accel budget
  spin_accel  heading acceleration ~ d2theta/ds2 * v^2 must fit in spin_accel

A forward and a backward pass then apply the acceleration limit, with braking
and cornering sharing one budget.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# The share of acceleration always left for speeding up or braking, even when
# cornering has used the whole budget. Keeps the passes from stalling.
MIN_TANGENT_SHARE = 0.15


@dataclass
class Profile:
    v: np.ndarray            # speed at each sample
    t: np.ndarray            # time at each sample (starts at 0)
    caps: dict               # name -> cap array, for the speed-profile view
    total_time: float
    omega: np.ndarray = None  # heading rate (rad/s) at each sample


def _gradient(f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """np.gradient(f, s) with h = np.diff(s), without its argument handling."""
    slope = (f[1:] - f[:-1]) / h
    out = np.empty(len(f))
    out[0], out[-1] = slope[0], slope[-1]
    out[1:-1] = (h[1:] * slope[:-1] + h[:-1] * slope[1:]) / (h[:-1] + h[1:])
    return out


def compute_profile(robot, s: np.ndarray, tangent: np.ndarray, kappa: np.ndarray,
                    heading: np.ndarray, v0: float, zero_idx=(), stop_at_end: bool = True) -> Profile:
    n = len(s)
    dot = tangent[:, 0] * np.cos(heading) + tangent[:, 1] * np.sin(heading)   # np.interp holds the ends past +-1
    v_dir = robot.max_speed(dot)
    a_dir = robot.max_accel(dot)

    if n > 1:
        gaps = s[1:] - s[:-1]
        dth = _gradient(heading, gaps)
        d2th = _gradient(dth, gaps)
    else:
        gaps = np.zeros(0)
        dth = np.zeros(n)
        d2th = np.zeros(n)

    cap_spin = v_dir / (1.0 + v_dir * np.abs(dth) / robot.max_spin)
    abs_kappa = np.abs(kappa)
    cap_corner = np.sqrt(a_dir / np.maximum(abs_kappa, 1e-9))
    cap_spin_accel = np.sqrt(robot.spin_accel / np.maximum(np.abs(d2th), 1e-9))
    vmax = np.minimum(np.minimum(v_dir, cap_spin), np.minimum(cap_corner, cap_spin_accel))

    # The passes work on w = v^2, which saves a square root per sample.
    w = (vmax * vmax).tolist()
    w[0] = min(max(v0, 0.0) ** 2, w[0])
    for i in zero_idx:
        w[i] = 0.0
    if stop_at_end:
        w[-1] = 0.0
    ds2 = (2.0 * gaps).tolist()
    a_sq = a_dir * a_dir
    budget = a_sq.tolist()
    floor = (MIN_TANGENT_SHARE * MIN_TANGENT_SHARE * a_sq).tolist()
    k_sq = (abs_kappa * abs_kappa).tolist()

    # forward pass (accelerating) then backward pass (braking); the tangential
    # acceleration is what is left of the budget after cornering, with a floor
    sqrt = math.sqrt
    wi = w[0]
    for i in range(n - 1):
        rest = budget[i] - wi * wi * k_sq[i]
        if rest < floor[i]:
            rest = floor[i]
        reach = wi + sqrt(rest) * ds2[i]
        wi = w[i + 1]
        if reach < wi:
            wi = w[i + 1] = reach
    wi = w[-1]
    for i in range(n - 1, 0, -1):
        rest = budget[i] - wi * wi * k_sq[i]
        if rest < floor[i]:
            rest = floor[i]
        reach = wi + sqrt(rest) * ds2[i - 1]
        wi = w[i - 1]
        if reach < wi:
            wi = w[i - 1] = reach

    # Time per step. A step also cannot be quicker than the robot can turn
    # through its heading change, which matters when a big turn is squeezed into
    # a short distance (the robot then nearly turns on the spot).
    v_arr = np.sqrt(np.array(w))
    d_heading = heading[1:] - heading[:-1]
    if n > 1:
        vs = v_arr[:-1] + v_arr[1:]
        step = np.where(vs > 1e-9, 2.0 * gaps / np.maximum(vs, 1e-9), 0.0)
        dt = np.maximum(step, np.abs(d_heading) / robot.max_spin)
        t_arr = np.concatenate([[0.0], np.cumsum(dt)])
    else:
        t_arr = np.zeros(1)

    caps = {"direction": v_dir, "spin": cap_spin, "corner": cap_corner, "spin_accel": cap_spin_accel}
    # heading rate actually implied by the timing
    omega = np.zeros(n)
    if n > 1:
        rate = np.where(dt > 1e-9, d_heading / np.maximum(dt, 1e-9), 0.0)
        omega[0], omega[-1] = rate[0], rate[-1]
        omega[1:-1] = 0.5 * (rate[:-1] + rate[1:])
    return Profile(v=v_arr, t=t_arr, caps=caps, total_time=float(t_arr[-1]), omega=omega)


def straight_line_time(dist: float, v_max: float, accel: float, v0: float = 0.0, v_end: float = 0.0) -> float:
    """Time to cover `dist` in a straight line with a trapezoid (or triangle)
    speed profile. Used by the coarse order search and by the tests."""
    if dist <= 0:
        return 0.0
    v0 = min(v0, v_max)
    v_end = min(v_end, v_max)
    d_acc = (v_max * v_max - v0 * v0) / (2 * accel)
    d_dec = (v_max * v_max - v_end * v_end) / (2 * accel)
    if d_acc + d_dec <= dist:
        return (v_max - v0) / accel + (v_max - v_end) / accel + (dist - d_acc - d_dec) / v_max
    # never reaches v_max: peak speed where the accel and brake ramps meet
    peak_sq = accel * dist + 0.5 * (v0 * v0 + v_end * v_end)
    peak = math.sqrt(max(peak_sq, max(v0, v_end) ** 2))
    return (peak - v0) / accel + (peak - v_end) / accel
