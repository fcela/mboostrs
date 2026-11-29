"""Which CatBoost ingredient carries its accuracy? One table, one split.

usage: python catboost_ablation.py DATA_DIR TASK_ID SEED  -> one JSON line
Same split, caps and categorical encoding as competitive_heldout/run_one.py.
"""
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split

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
cats = task["categorical"]
train, test = frame[np.sort(tr).tolist()], frame[np.sort(te).tolist()]
preds = [c for c in frame.columns if c != "y"]


def to_pandas(df):
    out = {}
    for c in preds:
        if c in cats:
            out[c] = ["__NA__" if v is None else str(v) for v in df[c].cast(pl.Utf8).to_list()]
        else:
            out[c] = df[c].cast(pl.Float64).to_numpy()
    return pd.DataFrame(out)


Xtr, Xte = to_pandas(train), to_pandas(test)
ytr, yte = train["y"].to_numpy(), test["y"].to_numpy()


def loss(y, p):
    if binary:
        q = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(np.mean((y - p) ** 2))


VARIANTS = {
    "default": {},
    "depth4": {"depth": 4},
    "iter300": {"iterations": 300},
    "no_random": {"random_strength": 0, "bootstrap_type": "No"},
    "depthwise": {"grow_policy": "Depthwise"},
    "no_l2": {"l2_leaf_reg": 0.0},
    "one_hot_cats": {"one_hot_max_size": 255},
}
from catboost import CatBoostClassifier, CatBoostRegressor  # noqa: E402

out = dict(id=tid, name=task["name"], kind=task["kind"], seed=seed, n=len(tr), p=len(preds), ncat=len(cats))
for name, kw in VARIANTS.items():
    if name == "one_hot_cats" and not cats:
        continue
    cls = CatBoostClassifier if binary else CatBoostRegressor
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = cls(thread_count=1, random_seed=seed, verbose=0, cat_features=cats or None,
                    allow_writing_files=False, **kw).fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1] if binary else m.predict(Xte)
        out[name] = dict(test_loss=loss(yte, p), seconds=round(time.perf_counter() - t0, 2))
    except Exception as exc:  # report and continue
        out[name] = dict(error=f"{type(exc).__name__}: {exc}"[:200])
print(json.dumps(out), flush=True)
