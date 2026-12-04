"""Shared pieces of the Kumo distillation study.

Kumo Tabular is the teacher: it runs locally through onceover's Kumo add-on
(`onceover_kumo.KumoModel.predict`, Paddock engine). The tables and splits are
those of benches/bench_kumo_lead.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benches"))
from bench_kumo_lead import TASKS, split  # noqa: E402,F401

OUT = ROOT / "benches/.cache/kumo_distill"
RESULTS = HERE / "results"
FOLDS = 5
#: Quantile levels requested from Kumo for every query.
LEVELS = [round(k / 100, 2) for k in range(1, 100)]
P = np.array(LEVELS)


def out_dir(tid, seed):
    path = OUT / f"{tid}__{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def folds(n, seed):
    """Fold of each training row; every query built from a row of fold k is
    predicted with the training rows outside fold k as Kumo's context."""
    fold = np.empty(n, dtype=int)
    fold[np.random.default_rng(seed).permutation(n)] = np.arange(n) % FOLDS
    return fold


def scales(frame, feats):
    """How each feature enters a term: `level` for a variable with at most 8
    values, `log` for a strictly positive variable spanning at least 20x,
    `raw` otherwise."""
    out = {}
    for j in feats:
        x = frame[j].to_numpy()
        n = np.unique(x).size
        if n <= 8:
            out[j] = "level"
        elif x.min() > 0 and x.max() / x.min() >= 20:
            out[j] = "log"
        else:
            out[j] = "raw"
    return out


def col(j, scale):
    """The column a term reads for feature `j` on `scale`."""
    return {"log": f"l_{j}", "level": f"f_{j}", "raw": j}[scale]


def derive(frame, scale, steps=None):
    """Add the log, level and step columns the specifications read."""
    import polars as pl

    extra = []
    for j, s in scale.items():
        if s == "log":
            extra.append(pl.col(j).clip(lower_bound=1e-12).log().alias(f"l_{j}"))
        elif s == "level":
            extra.append(pl.col(j).cast(pl.Utf8).cast(pl.Categorical).alias(f"f_{j}"))
    extra += [(pl.col(j) > c).cast(pl.Float64).alias(name) for name, (j, c) in (steps or {}).items()]
    return frame.with_columns(extra)


def crps_quantiles(Q, y):
    """CRPS estimated as twice the mean pinball loss over the 99 levels; the
    rows of Q are quantile functions at LEVELS."""
    u = y[:, None] - np.sort(Q, 1)
    return float(np.mean(2 * np.mean(np.maximum(P * u, (P - 1) * u), axis=1)))
