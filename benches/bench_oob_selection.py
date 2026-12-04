#!/usr/bin/env python3
"""Fit time of `boost_control(selection=...)` on a 20,000-row, 30-learner gamboost.

Usage: python benches/bench_oob_selection.py [mstop] [gaussian|laplace]
"""
import sys
import time
import warnings

import numpy as np

import mboostrs as mb

rng = np.random.default_rng(0)
n, p = 20_000, 30
data = {f"x{j}": rng.uniform(0, 1, n) for j in range(p)}
data["y"] = (np.sin(2 * np.pi * data["x0"]) + 0.5 * data["x1"] ** 2
             + rng.normal(0, 0.5, n))
formula = "y ~ " + " + ".join(f"bbs(x{j}, df=4)" for j in range(p))
mstop = int(sys.argv[1]) if len(sys.argv) > 1 else 100
family = sys.argv[2] if len(sys.argv) > 2 else "gaussian"
fam = mb.Gaussian() if family == "gaussian" else mb.Laplace()

rows = []
for rule in ("inbag", "oob", "cv"):
    times = []
    for _ in range(3):
        control = mb.boost_control(mstop, 0.1, selection=rule, selection_seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c0, t0 = time.process_time(), time.perf_counter()
            model = mb.gamboost(formula, data=data, control=control, family=fam)
            times.append((time.perf_counter() - t0, time.process_time() - c0))
    report = model.execution_report()
    sel = np.asarray(model._selected)
    wall, cpu = min(times)
    rows.append((rule, wall, cpu, report.route,
                 len(set(sel.tolist())), float(np.mean(sel <= 1))))
base = rows[0][1]
print(f"family={family} n={n} learners={p} mstop={mstop}")
print("| selection | fit time (s, best of 3) | CPU time (s) | ratio to inbag | route | distinct learners | share x0/x1 |")
print("|---|---|---|---|---|---|---|")
for rule, t, cpu, route, distinct, share in rows:
    print(f"| {rule} | {t:.2f} | {cpu:.2f} | {t / base:.1f} | {route} | {distinct} | {share:.2f} |")
