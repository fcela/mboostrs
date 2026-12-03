"""Designed experiments with Kumo Tabular as the oracle.

    python benches/kumo_distill/design.py TASK_ID SEED
    (run with a Python that has onceover_kumo; writes benches/.cache/kumo_distill/<task>__<seed>/)

Every query derived from training rows of fold k is predicted with the other
folds as context (5 folds), so Kumo never sees the row a query was built from
and no training outcome reaches a label built from that row. Each answer is
Kumo's mean and its 99 quantiles (levels 0.01 ... 0.99), reduced to the
normal and the logistic location and log scale fitted to those quantiles by
least squares.

Designs:
  train   the training rows themselves (cross-fitted), with their quantiles
  ale1    first-order accumulated local effects (Apley & Zhu 2020): each row
          moved to the two edges of its own quantile bin of one variable; the
          differences, averaged within bins and accumulated, give the
          variable's effect curve. Done for the mean and for the log scale.
  ale2    second-order ALE on a 6 x 6 grid for pairs among the screened
          variables: the four-corner second difference gives the pure pair
          surface, for the mean and for the log scale
  munge   MUNGE rows (Bucilua, Caruana & Niculescu-Mizil 2006): attributes
          swapped toward a nearest neighbour in the same fold
  test    the test rows, with all training rows as context
Outputs: points.parquet, train_quantiles.parquet, test.parquet, ale1.json,
ale2.json, meta.json.
"""
import json
import sys
import time

import numpy as np
import polars as pl
from scipy import stats
from scipy.interpolate import RegularGridInterpolator

from common import FOLDS, LEVELS, P, folds, out_dir, split

N_ALE1 = 2000
N_ALE2 = 800
BINS1 = 20
BINS2 = 6
SCREEN = 8
MUNGE_FACTOR = 4
MUNGE_P, MUNGE_S = 0.5, 1.0
DIST = ["kumo", "loc_normal", "logscale_normal", "loc_logistic", "logscale_logistic"]
_ZN, _ZL = stats.norm.ppf(P), stats.logistic.ppf(P)
QCOLS = [f"q{p}" for p in LEVELS]


def _project(Q, z):
    A = np.column_stack([np.ones_like(z), z])
    coef, *_ = np.linalg.lstsq(A, np.sort(Q, 1).T, rcond=None)
    return coef[0], np.log(np.maximum(coef[1], 1e-12))


class Oracle:
    """Kumo on Metal (CPU when Metal is unavailable): 8 estimators when the
    1 GiB context cache holds them, otherwise the most that fit."""

    def __init__(self, feats):
        from onceover_kumo import KumoModel
        self.model = KumoModel()
        self.feats = feats
        self.estimators = None
        self.queries = 0

    def predict(self, context, query):
        """Columns DIST, then the 99 quantiles."""
        self.queries += query.height
        for est in ([self.estimators] if self.estimators else [8, 4, 2, 1]):
            try:
                out = self.model.predict(context, query.select(self.feats), target="y", features=self.feats,
                                         num_estimators=est, seed=0, quantiles=LEVELS)
            except RuntimeError as exc:
                if "context-cache budget" not in str(exc):
                    raise
                continue
            self.estimators = est
            Q = np.sort(out.select(QCOLS).to_numpy(), 1)
            ln, sn = _project(Q, _ZN)
            ll, sl = _project(Q, _ZL)
            return np.column_stack([out["mean"].to_numpy(), ln, sn, ll, sl, Q])
        raise RuntimeError("no estimator count fits the context cache")


def crossfit(oracle, train, fold, queries, origin):
    out = np.empty((queries.height, len(DIST) + len(LEVELS)))
    for k in range(FOLDS):
        sel = np.flatnonzero(fold[origin] == k)
        if sel.size:
            out[sel] = oracle.predict(train.filter(pl.Series(fold != k)), queries[sel.tolist()])
    return out


def dist_cols(F):
    return [pl.Series(name, F[:, i]) for i, name in enumerate(DIST)]


def edges_for(x, bins):
    """Quantile bin edges; a variable with at most `bins` + 1 values uses its
    own values, so every query sits on a level the data contains."""
    levels = np.unique(x)
    if levels.size <= bins + 1:
        return levels if levels.size >= 2 else np.array([x.min(), x.max() + 1e-9])
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1), method="inverted_cdf"))


def bin_of(x, e):
    return np.clip(np.searchsorted(e, x, side="left"), 1, e.size - 1)  # bin b: (e[b-1], e[b]]


def accumulate1(d, b, e, x):
    """First-order ALE curve (on the edges) and its values at the rows `x`."""
    means = np.array([d[b == k].mean() if (b == k).any() else 0.0 for k in range(1, e.size)])
    acc = np.concatenate([[0.0], np.cumsum(means)])
    at = np.interp(x, e, acc)
    return acc - at.mean(), at - at.mean(), means


def surface2(d, bj, bk, ej, ek, xj, xk):
    """Pure second-order ALE surface from second differences `d` of rows in
    cells (bj, bk): accumulate, remove what it carries as a main effect of
    either variable, centre (Apley & Zhu, eq. 13)."""
    nj, nk = ej.size - 1, ek.size - 1
    cell, cnt = np.zeros((nj, nk)), np.zeros((nj, nk))
    np.add.at(cell, (bj - 1, bk - 1), d)
    np.add.at(cnt, (bj - 1, bk - 1), 1)
    cell = np.where(cnt > 0, cell / np.maximum(cnt, 1), 0.0)
    g = np.zeros((nj + 1, nk + 1))
    g[1:, 1:] = np.cumsum(np.cumsum(cell, 0), 1)
    wj = np.bincount(bin_of(xj, ej), minlength=nj + 1)[1:]
    wk = np.bincount(bin_of(xk, ek), minlength=nk + 1)[1:]
    main_j = ((g[:, 1:] + g[:, :-1]) / 2) @ wk / max(wk.sum(), 1)
    main_k = wj @ ((g[1:, :] + g[:-1, :]) / 2) / max(wj.sum(), 1)
    g = g - main_j[:, None] - main_k[None, :]
    at = RegularGridInterpolator((ej, ek), g, bounds_error=False, fill_value=None)(np.column_stack([xj, xk]))
    return g - at.mean(), at - at.mean(), int((cnt == 0).sum())


def ale1(oracle, train, fold, feats, base):
    X = train.select(feats)
    curves, rows = {}, []
    for j in feats:
        x = X[j].to_numpy()
        e = edges_for(x, BINS1)
        b = bin_of(x[base], e)
        lo = X[base.tolist()].with_columns(pl.Series(j, e[b - 1]))
        hi = X[base.tolist()].with_columns(pl.Series(j, e[b]))
        q = pl.concat([lo, hi])
        F = crossfit(oracle, train, fold, q, np.concatenate([base, base]))
        n = base.size
        d = F[n:, 0] - F[:n, 0]
        acc, at, means = accumulate1(d, b, e, x)
        acc_s, at_s, _ = accumulate1(F[n:, 2] - F[:n, 2], b, e, x)
        spread = np.array([d[b == k].std() if (b == k).sum() > 1 else 0.0 for k in range(1, e.size)])
        counts = np.bincount(b, minlength=e.size)[1:]
        curves[j] = {"edges": e.tolist(), "ale": acc.tolist(), "sd": float(at.std()),
                     "ale_logscale": acc_s.tolist(), "sd_logscale": float(at_s.std()),
                     "bin_means": means.tolist(), "counts": counts.tolist(),
                     "heterogeneity": float(np.sqrt(np.average(spread ** 2, weights=np.maximum(counts, 1))))}
        rows.append(q.with_columns(*dist_cols(F), pl.lit("ale1").alias("kind"),
                                   pl.Series("fold", np.concatenate([fold[base], fold[base]]))))
    return curves, rows


def ale2(oracle, train, fold, feats, pairs, base):
    X = train.select(feats)
    out, rows = {}, []
    for j, k in pairs:
        xj, xk = X[j].to_numpy(), X[k].to_numpy()
        ej, ek = edges_for(xj, BINS2), edges_for(xk, BINS2)
        bj, bk = bin_of(xj[base], ej), bin_of(xk[base], ek)
        B = X[base.tolist()]
        corners = [B.with_columns(pl.Series(j, ej[bj - dj]), pl.Series(k, ek[bk - dk]))
                   for dj in (0, 1) for dk in (0, 1)]
        q = pl.concat(corners)
        F = crossfit(oracle, train, fold, q, np.tile(base, 4))
        f, s = F[:, 0].reshape(4, base.size), F[:, 2].reshape(4, base.size)
        d = f[0] - f[1] - f[2] + f[3]          # (hi,hi) - (hi,lo) - (lo,hi) + (lo,lo)
        d_s = s[0] - s[1] - s[2] + s[3]
        g, at, empty = surface2(d, bj, bk, ej, ek, xj, xk)
        _, at_s, _ = surface2(d_s, bj, bk, ej, ek, xj, xk)
        out[f"{j}|{k}"] = {"edges_j": ej.tolist(), "edges_k": ek.tolist(), "surface": g.tolist(),
                           "sd": float(at.std()), "sd_logscale": float(at_s.std()), "cells_empty": empty}
        rows.append(q.with_columns(*dist_cols(F), pl.lit("ale2").alias("kind"),
                                   pl.Series("fold", np.tile(fold[base], 4))))
    return out, rows


def munge(train, feats, fold, n, rng):
    """MUNGE: for a training row and its nearest neighbour in the same fold,
    each attribute is, with probability p, replaced by a draw centred on the
    neighbour's value with spread |a - b| / s, kept within the training range
    (continuous), or by the neighbour's value (at most 30 distinct values)."""
    X = train.select(feats).to_numpy().astype(float)
    Zs = X / (X.std(0) + 1e-12)
    lo, hi = X.min(0), X.max(0)
    discrete = np.array([np.unique(X[:, j]).size <= 30 for j in range(X.shape[1])])
    out, origin = [], []
    reps = int(np.ceil(n / X.shape[0]))
    for k in range(FOLDS):
        idx = np.flatnonzero(fold == k)
        Zk = Zs[idx]
        d2 = (Zk ** 2).sum(1)[:, None] + (Zk ** 2).sum(1)[None, :] - 2 * Zk @ Zk.T
        np.fill_diagonal(d2, np.inf)
        nn = idx[np.argmin(d2, 1)]
        for _ in range(reps):
            a, b = X[idx].copy(), X[nn]
            swap = rng.random(a.shape) < MUNGE_P
            draw = np.clip(rng.normal(b, np.abs(a - b) / MUNGE_S), lo, hi)
            draw[:, discrete] = b[:, discrete]
            a[swap] = draw[swap]
            out.append(a)
            origin.append(idx)
    A, o = np.vstack(out), np.concatenate(origin)
    keep = rng.permutation(A.shape[0])[:n]
    return pl.DataFrame(A[keep], schema=feats), o[keep]


def main(tid, seed):
    rng = np.random.default_rng(seed)
    train, test = split(tid, seed)
    feats = [c for c in train.columns if c != "y"]
    out = out_dir(tid, seed)
    fold = folds(train.height, seed)
    oracle = Oracle(feats)
    timings = {}

    t = time.perf_counter()
    TF = oracle.predict(train, test)
    pl.DataFrame(dist_cols(TF) + [test["y"]]).hstack(test.select(feats)).hstack(
        pl.DataFrame(TF[:, len(DIST):], schema=QCOLS)).write_parquet(out / "test.parquet")
    TR = crossfit(oracle, train, fold, train.select(feats), np.arange(train.height))
    train.select(feats + ["y"]).hstack(pl.DataFrame(TR[:, len(DIST):], schema=QCOLS)).write_parquet(
        out / "train_quantiles.parquet")
    rows = [train.select(feats).with_columns(*dist_cols(TR), pl.Series("y", train["y"]),
                                             pl.lit("train").alias("kind"), pl.Series("fold", fold))]
    timings["train_test"] = time.perf_counter() - t

    t = time.perf_counter()
    base1 = np.sort(rng.choice(train.height, min(N_ALE1, train.height), replace=False))
    curves, r1 = ale1(oracle, train, fold, feats, base1)
    rows += r1
    timings["ale1"] = time.perf_counter() - t

    ranked = sorted(feats, key=lambda j: -curves[j]["sd"])
    by_het = sorted(feats, key=lambda j: -curves[j]["heterogeneity"])
    by_scale = sorted(feats, key=lambda j: -curves[j]["sd_logscale"])
    screened = list(dict.fromkeys(ranked[:3] + by_het[:3] + by_scale[:2] + ranked))[:SCREEN]
    pairs = [(a, b) for i, a in enumerate(screened) for b in screened[i + 1:]]
    t = time.perf_counter()
    base2 = np.sort(rng.choice(train.height, min(N_ALE2, train.height), replace=False))
    surfaces, r2 = ale2(oracle, train, fold, feats, pairs, base2)
    rows += r2
    timings["ale2"] = time.perf_counter() - t

    t = time.perf_counter()
    for kind, n in (("munge", MUNGE_FACTOR * train.height), ("munge_valid", 2000)):
        M, origin = munge(train, feats, fold, n, rng)
        F = crossfit(oracle, train, fold, M, origin)
        rows.append(M.with_columns(*dist_cols(F), pl.lit(kind).alias("kind"), pl.Series("fold", fold[origin])))
    timings["munge"] = time.perf_counter() - t

    pl.concat(rows, how="diagonal_relaxed").write_parquet(out / "points.parquet")
    (out / "ale1.json").write_text(json.dumps(curves))
    (out / "ale2.json").write_text(json.dumps(surfaces))
    meta = {"task": tid, "seed": seed, "estimators": oracle.estimators, "queries": oracle.queries,
            "timings": timings,
            "teacher_var_train": float(np.var(TR[:, 0])), "logscale_var_train": float(np.var(TR[:, 2])),
            "kumo_test_mse": float(np.mean((TF[:, 0] - test["y"].to_numpy()) ** 2)),
            "main_sd": {j: curves[j]["sd"] for j in ranked},
            "main_sd_logscale": {j: curves[j]["sd_logscale"] for j in ranked},
            "heterogeneity": {j: curves[j]["heterogeneity"] for j in ranked},
            "pair_sd": dict(sorted(((p, s["sd"]) for p, s in surfaces.items()), key=lambda kv: -kv[1])),
            "pair_sd_logscale": dict(sorted(((p, s["sd_logscale"]) for p, s in surfaces.items()),
                                            key=lambda kv: -kv[1]))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("task", "seed", "estimators", "queries", "kumo_test_mse", "timings")}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
