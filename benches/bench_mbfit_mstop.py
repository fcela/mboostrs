"""Test error, chosen step count and time of `mb.fit` on six regression tables.

Each table uses the competitive held-out split of benches/bench_kumo_lead.py
(`split(tid, 5000)`: 80/20 by seed 5000, at most 4,000 training rows and
2,000 test rows) and needs the parquet files that benches/fit_heldout prepares
in benches/fit_heldout/data (`--data` points elsewhere). For each table the
script records the test root mean squared error, the family, the final step
count and whether it reached the search cap, the fits spent, the budget
degradations, and wall-clock and process CPU seconds.

    RAYON_NUM_THREADS=4 .venv/bin/python benches/bench_mbfit_mstop.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ("44980", "44957", "44977", "44971", "44973", "44976")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, default=None)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--seconds", type=float, default=None,
                        help="override the standard budget's time limit (1e-9 forces the "
                             "budget-0 fallback specification)")
    parser.add_argument("--cap", type=int, default=None,
                        help="override the final tuning's step cap")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "benches"))
    import bench_kumo_lead

    if args.data is not None:
        bench_kumo_lead.DATA = args.data
    import mboostrs as mb

    from mboostrs._procedure import _fit

    if args.seconds is not None:
        _fit._BUDGET_SECONDS["standard"] = args.seconds
    if args.cap is not None:
        _fit._FINAL_MSTOP_CAP = args.cap
    # Time the final step-count tuning separately from the search.
    final_tuning = _fit._final_tuning
    tuning_clock = {}

    def timed_final_tuning(*a, **k):
        wall0, cpu0 = time.perf_counter(), time.process_time()
        try:
            return final_tuning(*a, **k)
        finally:
            tuning_clock["wall"] = time.perf_counter() - wall0
            tuning_clock["cpu"] = time.process_time() - cpu0

    _fit._final_tuning = timed_final_tuning
    rows = []
    for tid in args.tasks:
        train, test = bench_kumo_lead.split(tid, args.seed)
        wall0, cpu0 = time.perf_counter(), time.process_time()
        result = mb.fit(train, "y", seed=0)
        wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
        pred = np.asarray(result.predict(test, type="response"), dtype=float).ravel()
        y = test["y"].to_numpy().astype(float)
        stop = next((s for s in result.trail.steps if s.get("decision") == "final_mstop"), {})
        row = {
            "task": tid,
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "sd_y": float(np.std(y)),
            "family": result.trail.final["family"],
            "mstop": result.trail.final["mstop"],
            "at_cap": stop.get("at_cap"),
            "nu": stop.get("nu"),
            "spent": result.trail.budget["spent"],
            "degradations": result.trail.budget["degradations"],
            "formula": result.trail.final["formula"],
            "wall_s": wall,
            "cpu_s": cpu,
            "tuning_wall_s": tuning_clock.pop("wall", None),
            "tuning_cpu_s": tuning_clock.pop("cpu", None),
        }
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "formula"}), flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
