import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biobuzz import config  # noqa: E402


@pytest.fixture
def raw():
    """A fixed config as a dict, safe to edit. Separate from config/default.json
    so that tuning the robot there does not change the tests."""
    with open(ROOT / "tests" / "fixed_config.json") as fh:
        return copy.deepcopy(json.load(fh))


@pytest.fixture
def make_cfg(raw):
    """make_cfg(walls=[...], balls=[...], **{'planner.grid_size': 2}) -> Config

    Positions here are from the field's corner, as they are inside the planner."""
    def centred(d):
        return {**d, "x": d["x"] - 72, "y": d["y"] - 72}

    def build(walls=None, balls=None, start=None, target=None, max_time=None, **dotted):
        r = copy.deepcopy(raw)
        if walls is not None:
            r["field"]["walls"] = [centred(w) for w in walls]
        if balls is not None:
            r["scenario"]["balls"] = [centred(b) for b in balls]
        if start is not None:
            r["scenario"]["start"] = {"x": start[0] - 72, "y": start[1] - 72, "heading_deg": start[2]}
        if target is not None:
            r["scenario"]["target"] = {"x": target[0] - 72, "y": target[1] - 72}
        if max_time is not None:
            r["scenario"]["max_time"] = max_time
        for key, value in dotted.items():
            config.set_by_path(r, key, value)
        return config.from_dict(r)
    return build
