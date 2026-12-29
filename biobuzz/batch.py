"""Run many random layouts without a window and report how the planner did.

    python -m biobuzz.batch config/default.json --runs 50
    python -m biobuzz.batch config/default.json --runs 30 --compare-greedy
    python -m biobuzz.batch config/default.json --runs 20 \\
        --sweep planner.commit_distance=12:36:4 planner.confidence_length=10:80:4 \\
        --metric balls --out sweep.png
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from multiprocessing import Pool

import numpy as np

from . import config
from .sim import World

METRICS = {
    "balls": lambda r: r["collected"],
    "deadline": lambda r: 1.0 if r["met_deadline"] else 0.0,
    "time": lambda r: r["finish_time"],
    "knocks": lambda r: r["knocks"],
    "plan_ms": lambda r: r["plan_ms_mean"],
}


def run_one(args) -> dict:
    raw, seed = args
    raw = copy.deepcopy(raw)
    sc = raw.setdefault("scenario", {})
    sc["balls"] = []
    sc.setdefault("random", {})["seed"] = seed
    res = World(config.from_dict(raw)).run()
    return {"seed": seed, "collected": res.collected, "finish_time": res.finish_time,
            "met_deadline": res.met_deadline, "knocks": res.knocks, "replans": res.replans,
            "plan_ms_mean": res.plan_ms_mean, "plan_ms_max": res.plan_ms_max,
            "wall_hit_steps": res.wall_hit_steps}


def run_many(raw: dict, seeds, jobs: int) -> list[dict]:
    tasks = [(raw, s) for s in seeds]
    if jobs <= 1:
        return [run_one(t) for t in tasks]
    with Pool(jobs) as pool:
        return pool.map(run_one, tasks)


def summarise(rows: list[dict]) -> dict:
    return {
        "runs": len(rows),
        "balls": float(np.mean([r["collected"] for r in rows])),
        "deadline": float(np.mean([r["met_deadline"] for r in rows])),
        "time": float(np.mean([r["finish_time"] for r in rows])),
        "knocks": float(np.mean([r["knocks"] for r in rows])),
        "plan_ms": float(np.mean([r["plan_ms_mean"] for r in rows])),
        "plan_ms_max": float(np.max([r["plan_ms_max"] for r in rows])),
        "wall_hit_runs": int(sum(1 for r in rows if r["wall_hit_steps"] > 0)),
    }


def print_table(rows: list[dict]) -> None:
    print(f"{'seed':>5} {'balls':>5} {'time':>6} {'in time':>7} {'knocks':>6} {'replans':>7} "
          f"{'plan ms':>8} {'max ms':>7}")
    for r in rows:
        print(f"{r['seed']:>5} {r['collected']:>5} {r['finish_time']:>6.2f} "
              f"{'yes' if r['met_deadline'] else 'NO':>7} {r['knocks']:>6} {r['replans']:>7} "
              f"{r['plan_ms_mean']:>8.0f} {r['plan_ms_max']:>7.0f}")


def print_summary(name: str, s: dict) -> None:
    print(f"{name:<10} runs {s['runs']:>3}  balls {s['balls']:.2f}  met deadline {100 * s['deadline']:.0f}%  "
          f"time {s['time']:.2f} s  knocks {s['knocks']:.2f}  plan {s['plan_ms']:.0f} ms "
          f"(max {s['plan_ms_max']:.0f})  runs touching a wall {s['wall_hit_runs']}")


def parse_sweep(spec: str):
    name, rng = spec.split("=")
    lo, hi, n = rng.split(":")
    return name, np.linspace(float(lo), float(hi), int(n))


def sweep(raw: dict, specs: list[str], seeds, jobs: int, metric: str, out: str | None):
    (name_a, vals_a) = parse_sweep(specs[0])
    if len(specs) > 1:
        (name_b, vals_b) = parse_sweep(specs[1])
    else:
        name_b, vals_b = None, np.array([0.0])
    grid = np.zeros((len(vals_b), len(vals_a)))
    for i, vb in enumerate(vals_b):
        for j, va in enumerate(vals_a):
            r = copy.deepcopy(raw)
            config.set_by_path(r, name_a, float(va))
            if name_b:
                config.set_by_path(r, name_b, float(vb))
            rows = run_many(r, seeds, jobs)
            grid[i, j] = float(np.mean([METRICS[metric](x) for x in rows]))
            label = f"{name_a}={va:.3g}" + (f" {name_b}={vb:.3g}" if name_b else "")
            print(f"{label:<60} {metric} = {grid[i, j]:.3f}")
    if out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(vals_a)), [f"{v:.3g}" for v in vals_a])
        ax.set_xlabel(name_a)
        if name_b:
            ax.set_yticks(range(len(vals_b)), [f"{v:.3g}" for v in vals_b])
            ax.set_ylabel(name_b)
        else:
            ax.set_yticks([])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, label=f"mean {metric} over {len(seeds)} layouts")
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        print(f"saved {out}")
    return grid


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--compare-greedy", action="store_true")
    ap.add_argument("--sweep", nargs="+", metavar="PARAM=LO:HI:N")
    ap.add_argument("--metric", choices=sorted(METRICS), default="balls")
    ap.add_argument("--out", help="PNG file for the sweep grid")
    ap.add_argument("--quiet", action="store_true", help="only print the summary line")
    args = ap.parse_args(argv)

    with open(args.config) as fh:
        raw = json.load(fh)
    seeds = list(range(args.seed0, args.seed0 + args.runs))

    if args.sweep:
        sweep(raw, args.sweep, seeds, args.jobs, args.metric, args.out)
        return

    rows = run_many(raw, seeds, args.jobs)
    if not args.quiet:
        print_table(rows)
    name = raw.get("planner", {}).get("strategy", "enumerate")
    print_summary(name, summarise(rows))
    if args.compare_greedy and name != "greedy":
        g = copy.deepcopy(raw)
        g.setdefault("planner", {})["strategy"] = "greedy"
        print_summary("greedy", summarise(run_many(g, seeds, args.jobs)))


if __name__ == "__main__":
    main()
