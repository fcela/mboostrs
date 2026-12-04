#!/usr/bin/env python3
"""Fit time of `boost_control(selection=...)` on a 30,000-row Gaussian
gamboost with 8 main effects (bols and centered bbs) and 5 centered tensor
surfaces, two of them 20 x 20 knots.

Usage: python benches/bench_oob_selection_tensors.py [mstop] [repeats] [rules]

`rules` is a comma-separated subset of inbag,oob,cv (default all three).
Reports the best wall time and the process CPU time of that run.
"""
import sys
import time
import warnings

import numpy as np

import mboostrs as mb

mstop = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
rules = sys.argv[3].split(",") if len(sys.argv) > 3 else ["inbag", "oob", "cv"]

rng = np.random.default_rng(0)
n = 30_000
data = {f"x{j}": rng.uniform(0, 1, n) for j in range(1, 7)}
x = data
data["y"] = (np.sin(2 * np.pi * x["x1"]) + 0.5 * x["x2"] ** 2 + 0.3 * x["x3"]
             + np.sin(np.pi * x["x1"]) * np.cos(np.pi * x["x2"])
             + rng.normal(0, 0.5, n))


def tensor(a, b, knots):
    return (f"bbs({a}, knots={knots}, center=TRUE) %X% "
            f"bbs({b}, knots={knots}, center=TRUE)")


mains = []
for j in range(1, 5):
    mains += [f"bols(x{j})", f"bbs(x{j}, df=4, center=TRUE)"]
tensors = [tensor("x1", "x2", 20), tensor("x3", "x4", 20), tensor("x1", "x3", 10),
           tensor("x2", "x4", 10), tensor("x5", "x6", 10)]
formula = "y ~ " + " + ".join(mains + tensors)

rows = []
for rule in rules:
    best = None
    for _ in range(repeats):
        control = mb.boost_control(mstop, 0.3, selection=rule, selection_seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c0, t0 = time.process_time(), time.perf_counter()
            model = mb.gamboost(formula, data=data, control=control)
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        if best is None or wall < best[0]:
            best = (wall, cpu, model)
    wall, cpu, model = best
    report = model.execution_report()
    rows.append((rule, wall, cpu, report.route, report.gram_cache_bytes,
                 len(set(model._selected))))
    print(rule, f"{wall:.2f}", f"{cpu:.2f}", report.route, flush=True)

print(f"n={n} learners={len(mains) + len(tensors)} mstop={mstop} nu=0.3 "
      f"repeats={repeats}")
print("| selection | wall (s, best) | CPU (s) | route | cache (MB) | distinct learners |")
print("|---|---|---|---|---|---|")
for rule, wall, cpu, route, cache, distinct in rows:
    print(f"| {rule} | {wall:.2f} | {cpu:.2f} | {route} | {cache / 1e6:.1f} | {distinct} |")
