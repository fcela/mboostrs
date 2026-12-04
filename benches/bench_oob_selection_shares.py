#!/usr/bin/env python3
"""Selection shares of bbs(x1), a centered x1-x2 tensor and bbs(x3) on
y = sin(2 pi x1) + noise, over six data seeds, for each selection rule and
fold count.

Usage: python benches/bench_oob_selection_shares.py n mstop
"""
import sys
import warnings
import numpy as np
import mboostrs as mb

FORMULA = ("y ~ bbs(x1, df=4) + bbs(x1, center=TRUE) %X% bbs(x2, center=TRUE)"
           " + bbs(x3, df=4)")
n = int(sys.argv[1])
mstop = int(sys.argv[2])
res = {}
for seed in range(6):
    rng = np.random.default_rng(100 + seed)
    x1, x2, x3 = (rng.uniform(0, 1, n) for _ in range(3))
    d = {"x1": x1, "x2": x2, "x3": x3, "y": np.sin(2 * np.pi * x1) + rng.normal(0, 0.6, n)}
    for rule, k in (("inbag", 5), ("oob", 2), ("oob", 3), ("oob", 5), ("oob", 10), ("cv", 5)):
        c = mb.boost_control(mstop, 0.1, selection=rule, selection_folds=k, selection_seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = mb.gamboost(FORMULA, data=d, control=c)
        s = np.asarray(m._selected)
        res.setdefault((rule, k), []).append([np.mean(s == j) for j in range(3)])
for key, v in res.items():
    v = np.array(v)
    print(key, "mean shares", np.round(v.mean(0), 3), "min x1", round(v[:, 0].min(), 3))
