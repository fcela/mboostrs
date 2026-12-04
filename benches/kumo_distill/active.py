"""Active subspace of Kumo's mean function (Constantine 2015).

    python benches/kumo_distill/active.py TASK_ID SEED   -> active.json

Gradients by central differences at 1,000 training rows, each predicted with
the folds that exclude the row. Strictly positive variables are
differentiated on the log scale, so a direction reads as a power law (a
product of powers of the variables); the others on their own scale divided by
their standard deviation. The eigenvectors of C = E[grad grad^T] are the
directions along which Kumo's prediction changes most; a dominant one is a
candidate derived index.
"""
import json
import sys

import numpy as np
import polars as pl

from common import folds, out_dir, split
from design import Oracle, crossfit

N_BASE = 1000
H = 0.05


def main(tid, seed):
    rng = np.random.default_rng(seed + 7)
    train, _ = split(tid, seed)
    feats = [c for c in train.columns if c != "y"]
    fold = folds(train.height, seed)
    oracle = Oracle(feats)
    X = train.select(feats)
    base = np.sort(rng.choice(train.height, min(N_BASE, train.height), replace=False))
    B = X[base.tolist()]
    scale = {j: "log" if X[j].min() > 0 and X[j].n_unique() > 2 else "sd" for j in feats}
    G = np.empty((base.size, len(feats)))
    for i, j in enumerate(feats):
        x = B[j].to_numpy().astype(float)
        if scale[j] == "log":
            up, dn = x * np.exp(H), x * np.exp(-H)
        else:
            s = X[j].to_numpy().std()
            up, dn = x + H * s, x - H * s
        q = pl.concat([B.with_columns(pl.Series(j, up)), B.with_columns(pl.Series(j, dn))])
        f = crossfit(oracle, train, fold, q, np.concatenate([base, base]))[:, 0]
        G[:, i] = (f[:base.size] - f[base.size:]) / (2 * H)
    w, U = np.linalg.eigh(G.T @ G / base.size)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    res = {"features": feats, "scale": scale, "sd": {j: float(X[j].std()) for j in feats},
           "eigenvalues": w.tolist(), "share": (w / w.sum()).tolist(), "vectors": U[:, :3].T.tolist()}
    (out_dir(tid, seed) / "active.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"task": tid, "share": [round(v, 3) for v in res["share"][:4]],
                      "v1": dict(zip(feats, np.round(U[:, 0], 3).tolist(), strict=True))}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
