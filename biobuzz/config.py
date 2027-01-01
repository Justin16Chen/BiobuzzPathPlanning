"""Loads the JSON parameter file into plain dataclasses.

Everything is in inches, seconds and (in the JSON) degrees, except the JSON's
speed_table, accel_table and max_ball_speed, which are in metres and converted
to inches when read. Angles are converted to radians here so the rest of the
code never sees degrees.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Wall:
    """Axis-aligned wall. (x, y) is the centre; orientation is the long axis."""
    x: float
    y: float
    length: float
    thickness: float
    orientation: str = "x"

    def rect(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax)."""
        if self.orientation == "x":
            hx, hy = self.length / 2, self.thickness / 2
        elif self.orientation == "y":
            hx, hy = self.thickness / 2, self.length / 2
        else:
            raise ValueError(f"wall orientation must be 'x' or 'y', got {self.orientation!r}")
        return (self.x - hx, self.y - hy, self.x + hx, self.y + hy)


@dataclass
class Field:
    size: float = 144.0
    walls: list[Wall] = field(default_factory=list)

    def rects(self) -> np.ndarray:
        """Wall rectangles as an (n, 4) array of xmin, ymin, xmax, ymax."""
        if not self.walls:
            return np.zeros((0, 4))
        return np.array([w.rect() for w in self.walls], dtype=float)


@dataclass
class Robot:
    length: float = 18.0
    width: float = 18.0
    speed_dot: np.ndarray = None
    speed_val: np.ndarray = None
    accel_dot: np.ndarray = None
    accel_val: np.ndarray = None
    max_spin: float = math.radians(270.0)
    spin_accel: float = math.radians(720.0)
    intake_angle: float = math.radians(60.0)
    capacity: int = 4

    def max_speed(self, dot):
        """Max speed for a given dot(travel direction, forward direction)."""
        return np.interp(dot, self.speed_dot, self.speed_val)

    def max_accel(self, dot):
        return np.interp(dot, self.accel_dot, self.accel_val)

    @property
    def forward_speed(self) -> float:
        return float(self.max_speed(1.0))

    @property
    def forward_accel(self) -> float:
        return float(self.max_accel(1.0))

    @property
    def half_diagonal(self) -> float:
        return 0.5 * math.hypot(self.length, self.width)


@dataclass
class BallParams:
    radius: float = 2.5
    wall_restitution: float = 0.6
    robot_restitution: float = 0.4


@dataclass
class Scenario:
    start_x: float = 20.0
    start_y: float = 20.0
    start_heading: float = 0.0
    target_x: float = 124.0
    target_y: float = 124.0
    max_time: float = 12.0
    held: int = 0
    balls: list[dict] = field(default_factory=list)
    random: dict = field(default_factory=dict)


@dataclass
class PlannerParams:
    strategy: str = "enumerate"
    valid_collect_region: tuple | None = None   # (xmin, ymin, xmax, ymax) boxes where balls may be picked up; None: anywhere
    grid_size: float = 3.0
    wall_margin: float = 1.5
    model_decel: float = 12.0
    use_confidence: bool = True          # False: a rolling ball is worth as much as a still one
    confidence_length: float = 40.0
    confidence_resolution: float = 0.05
    overdrive: float = 3.0
    intake_angle_margin: float = math.radians(10.0)
    intake_edge_margin: float = 2.0
    commit_distance: float = 24.0
    switch_margin_time: float = 0.4
    max_detour_time: float = 0.6
    knock_clearance: float = 1.5
    cusp_angle: float = math.radians(100.0)
    handle_fraction: float = 0.33
    heading_settle_dist: float = 10.0
    heading_ramp_dist: float = 6.0
    sample_spacing: float = 2.0
    eval_top: int = 10
    drop_top: int = 1            # best orders checked for balls that need no aiming because they are collected anyway
    beam_width: int = 60
    face_path: bool = True
    snap_factor: float = 1.0
    refine: bool = True
    refine_top: int = 2
    refine_rounds: int = 3
    refine_angle_step: float = math.radians(20.0)
    refine_handle_step: float = 0.3
    refine_heading_step: float = math.radians(20.0)
    target_spacing: float = 6.0
    coarse_time_slack: float = 1.2
    deadline_margin: float = 0.2

    @property
    def confidence_scale(self) -> float:
        """Length scale for BallTrack.confidence; 0 makes every ball worth 1."""
        return self.confidence_length if self.use_confidence else 0.0


@dataclass
class SimParams:
    dt: float = 0.02
    true_decel: float = 15.0
    replan_only_on_pickup: bool = True   # False: also every replan_period and after every knock
    replan_period: float = 0.3           # only used when replan_only_on_pickup is False
    knock_cooldown: float = 0.5


@dataclass
class ViewerParams:
    show_bar_graph: bool = False         # candidate orders, top right
    show_speed_chart: bool = False       # planned speed and its limits, bottom right


@dataclass
class Config:
    field: Field
    robot: Robot
    ball: BallParams
    scenario: Scenario
    planner: PlannerParams
    sim: SimParams
    viewer: ViewerParams = field(default_factory=ViewerParams)
    raw: dict = None
    path: str | None = None


def _strip(d: dict) -> dict:
    """Drop keys starting with '_' (used as comments in the JSON)."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


INCHES_PER_METRE = 1.0 / 0.0254


def _table(d: dict, value_key: str) -> tuple[np.ndarray, np.ndarray]:
    dot = np.asarray(d["dot"], dtype=float)
    val = np.asarray(d[value_key], dtype=float)
    if dot.shape != val.shape or dot.size < 1:
        raise ValueError(f"lookup table needs equally long 'dot' and '{value_key}' lists")
    if np.any(np.diff(dot) <= 0):
        raise ValueError("lookup table 'dot' values must be strictly increasing")
    if np.any(val <= 0):
        raise ValueError(f"lookup table '{value_key}' values must be positive")
    return dot, val


def _region(boxes: list[dict] | dict | None, half: float) -> tuple[tuple[float, float, float, float], ...] | None:
    """A list of {x1, y1, x2, y2} boxes (or just one), each any two opposite
    corners measured from the field centre, as (xmin, ymin, xmax, ymax) boxes
    measured from the field corner."""
    if boxes is None:
        return None
    if isinstance(boxes, dict):
        boxes = [boxes]
    return tuple(_box(d, half) for d in boxes)


def _box(d: dict, half: float) -> tuple[float, float, float, float]:
    d = _strip(d)
    if set(d) != {"x1", "y1", "x2", "y2"}:
        raise ValueError(f"planner.valid_collect_region: each box needs exactly x1, y1, x2 and y2, got {sorted(d)}")
    xs = sorted(float(d[k]) + half for k in ("x1", "x2"))
    ys = sorted(float(d[k]) + half for k in ("y1", "y2"))
    return xs[0], ys[0], xs[1], ys[1]


def from_dict(raw: dict, path: str | None = None) -> Config:
    raw = _strip(raw)
    f = _strip(raw.get("field", {}))
    size = float(f.get("size", 144.0))
    # In the JSON (0, 0) is the centre of the field. Inside the planner it is
    # the bottom-left corner, so every position is shifted here, once.
    half = size / 2.0
    fld = Field(size=size, walls=[Wall(**_strip(w)) for w in f.get("walls", [])])
    for w in fld.walls:
        w.x += half
        w.y += half
        xmin, ymin, xmax, ymax = w.rect()  # also validates orientation
        if min(xmin, ymin) < 0 or max(xmax, ymax) > size:
            warnings.warn(f"wall at ({w.x - half:g}, {w.y - half:g}) sticks out of the field; "
                          f"(0, 0) is the field centre and the edges are at +/-{half:g}")

    r = _strip(raw.get("robot", {}))
    sd, sv = _table(r.get("speed_table", {"dot": [-1, 0, 1], "speed": [1.524, 1.016, 1.524]}), "speed")
    ad, av = _table(r.get("accel_table", {"dot": [-1, 0, 1], "accel": [2.032, 1.524, 2.032]}), "accel")
    # the tables are in m/s and m/s^2; everything inside the planner is in inches
    sv, av = sv * INCHES_PER_METRE, av * INCHES_PER_METRE
    robot = Robot(
        length=float(r.get("length", 18.0)), width=float(r.get("width", 18.0)),
        speed_dot=sd, speed_val=sv, accel_dot=ad, accel_val=av,
        max_spin=math.radians(r.get("max_spin_deg_s", 270.0)),
        spin_accel=math.radians(r.get("spin_accel_deg_s2", 720.0)),
        intake_angle=math.radians(r.get("intake_angle_deg", 60.0)),
        capacity=int(r.get("capacity", 4)),
    )

    ball = BallParams(**_strip(raw.get("ball", {})))

    s = _strip(raw.get("scenario", {}))
    st, tg = s.get("start", {}), s.get("target", {})
    scenario = Scenario(
        start_x=float(st.get("x", -52.0)) + half, start_y=float(st.get("y", -52.0)) + half,
        start_heading=math.radians(st.get("heading_deg", 0.0)),
        target_x=float(tg.get("x", 52.0)) + half, target_y=float(tg.get("y", 52.0)) + half,
        max_time=float(s.get("max_time", 12.0)), held=int(s.get("held", 0)),
        balls=[{**b, "x": b["x"] + half, "y": b["y"] + half} for b in s.get("balls", [])], random=_strip(s.get("random", {})),
    )

    for name, x, y in (("start", scenario.start_x, scenario.start_y), ("target", scenario.target_x, scenario.target_y)):
        if not (0 <= x <= size and 0 <= y <= size):
            warnings.warn(f"{name} ({x - half:g}, {y - half:g}) is outside the field; "
                          f"(0, 0) is the field centre and the edges are at +/-{half:g}")

    p = _strip(raw.get("planner", {}))
    deg_keys = {"cusp_angle_deg": "cusp_angle", "intake_angle_margin_deg": "intake_angle_margin", "refine_angle_step_deg": "refine_angle_step",
                "refine_heading_step_deg": "refine_heading_step"}
    pk = {}
    for k, v in p.items():
        if k in deg_keys:
            pk[deg_keys[k]] = math.radians(v)
        elif k == "valid_collect_region":
            pk[k] = _region(v, half)
        else:
            pk[k] = v
    planner = PlannerParams(**pk)
    if planner.strategy not in ("enumerate", "greedy"):
        raise ValueError("planner.strategy must be 'enumerate' or 'greedy'")

    sim = SimParams(**_strip(raw.get("sim", {})))
    viewer = ViewerParams(**_strip(raw.get("viewer", {})))
    return Config(field=fld, robot=robot, ball=ball, scenario=scenario,
                  planner=planner, sim=sim, viewer=viewer, raw=raw, path=path)


def load(path: str | Path) -> Config:
    with open(path) as fh:
        raw = json.load(fh)
    return from_dict(raw, str(path))


def set_by_path(raw: dict, dotted: str, value) -> None:
    """Set raw['a']['b'] = value from 'a.b'. Used by parameter sweeps."""
    keys = dotted.split(".")
    d = raw
    for k in keys[:-1]:
        d = d[k]
    if keys[-1] not in d:
        raise KeyError(f"unknown parameter {dotted!r}")
    d[keys[-1]] = value
