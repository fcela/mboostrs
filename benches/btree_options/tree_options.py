"""Six configurations of one mboostrs btree learner on one development table.

One table, one split (the competitive_heldout split for `seed`). A single
joint btree over all predictors (depth 6, minbucket 5, lambda_leaf 3,
histogram splits, nu 0.1, at most 3,000 steps) is fitted in each
configuration of `grow`, `subsample` and `random_strength`; mstop is chosen on
an inner 20% validation split of the training rows. Prints one JSON line with
each configuration's test loss.

usage: python tree_options.py DATA_DIR TASK_ID SEED
"""
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

import mboostrs as mb

DATA, tid, seed = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
task = {t["id"]: t for f in ("manifest.json", "manifest_uci.json", "manifest_mb.json")
        if (DATA / f).exists() for t in json.load(open(DATA / f))["tasks"]}[tid]
frame = pl.read_parquet(DATA / f"{tid}.parquet")
binary = task["kind"] == "binary"
strat = frame["y"].to_numpy() if binary else None
tr, te = train_test_split(np.arange(frame.height), test_size=0.2, random_state=seed, stratify=strat)
rng = np.random.default_rng(seed)
if len(tr) > 4000:
    tr = rng.choice(tr, 4000, replace=False)
if len(te) > 2000:
    te = rng.choice(te, 2000, replace=False)
for c in task["categorical"]:
    frame = frame.with_columns(pl.col(c).cast(pl.Categorical))
train, test = frame[np.sort(tr).tolist()], frame[np.sort(te).tolist()]
preds = [c for c in frame.columns if c != "y"]
# A btree needs complete numeric inputs; impute numeric NaN/null with the
# training median (CatBoost handles missing values natively).
for c in preds:
    if c not in task["categorical"]:
        med = train[c].median()
        med = 0.0 if med is None else med
        train = train.with_columns(pl.col(c).fill_null(med).fill_nan(med))
        test = test.with_columns(pl.col(c).fill_null(med).fill_nan(med))
inner = np.random.default_rng(seed + 1).permutation(train.height)
cut = int(0.8 * train.height)
fit_rows, val_rows = np.sort(inner[:cut]).tolist(), np.sort(inner[cut:]).tolist()
fit_df, val_df = train[fit_rows], train[val_rows]
y_val, y_te = val_df["y"].to_numpy(), test["y"].to_numpy()
family = mb.Binomial() if binary else mb.Gaussian()


def loss(y, p):
    if binary:
        q = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(np.mean((y - p) ** 2))


cols = ", ".join(f"`{c}`" if not c.isidentifier() else c for c in preds)
out = dict(id=tid, name=task["name"], kind=task["kind"], seed=seed, n_fit=len(fit_rows), p=len(preds))
grid = {
    "depthwise": ", grow='depthwise', subsample=1, random_strength=0",
    "dw_sub08": ", grow='depthwise', subsample=0.8, random_strength=0, random_seed=1",
    "dw_rs05": ", grow='depthwise', subsample=1, random_strength=0.5, random_seed=1",
    "dw_sub08_rs05": ", grow='depthwise', subsample=0.8, random_strength=0.5, random_seed=1",
    "symmetric": ", grow='symmetric', subsample=1, random_strength=0",
    "sym_sub08_rs05": ", grow='symmetric', subsample=0.8, random_strength=0.5, random_seed=1",
}
depth, nu, mstop = 6, 0.1, 3000
for key, extra in grid.items():
    newton = ", newton_leaf=True" if binary else ""
    formula = (f"y ~ btree({cols}, maxdepth={depth}, minbucket=5, selection=sse, "
               f"split_method=histogram, lambda_leaf=3{newton}{extra})")
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = mb.gamboost(formula, data=fit_df, family=family, na_action="impute",
                            control=mb.boost_control(mstop, nu, step="line_search" if binary else "fixed"))
            steps = sorted({int(s) for s in np.unique(np.geomspace(10, mstop, 40).astype(int))} | {mstop})
            pv = m.predict_over_mstop(steps, newdata=val_df, type="response", output="polars", unseen_levels="average")
            vl = [loss(y_val, pv[f"mstop_{s}"].to_numpy()) for s in steps]
            best = steps[int(np.argmin(vl))]
            pt = np.asarray(m.predict(newdata=test, mstop=best, type="response", unseen_levels="average"), float).ravel()
        out[key] = dict(test_loss=loss(y_te, pt), best_mstop=best, at_cap=best == mstop,
                        seconds=round(time.perf_counter() - t0, 2))
    except Exception as exc:  # report and continue with the next setting
        out[key] = dict(error=f"{type(exc).__name__}: {exc}"[:200])
print(json.dumps(out), flush=True)
