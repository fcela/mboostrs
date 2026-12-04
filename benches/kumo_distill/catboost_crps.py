"""CatBoost on the same splits, scored by the same CRPS estimator.

    python benches/kumo_distill/catboost_crps.py   -> results/catboost__5000.json

Two CatBoost models per table with default settings: MultiQuantile loss at
the 99 levels (its quantiles give the CRPS), and RMSE loss (point RMSE).
"""
import json
import time

import numpy as np
from catboost import CatBoostRegressor

from common import LEVELS, RESULTS, crps_quantiles, split

TABLES = ["44957", "44980", "44977", "44971", "44973", "44976"]


def main():
    out = {}
    for tid in TABLES:
        train, test = split(tid, 5000)
        feats = [c for c in train.columns if c != "y"]
        X, Xt = train.select(feats).to_numpy(), test.select(feats).to_numpy()
        y, yt = train["y"].to_numpy(), test["y"].to_numpy()
        t0 = time.perf_counter()
        q = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(map(str, LEVELS)),
                              verbose=0, random_seed=0, thread_count=4).fit(X, y)
        Q = np.asarray(q.predict(Xt))
        p = CatBoostRegressor(verbose=0, random_seed=0, thread_count=4).fit(X, y)
        out[tid] = {"crps_test": crps_quantiles(Q, yt),
                    "rmse_test": float(np.sqrt(np.mean((p.predict(Xt) - yt) ** 2))),
                    "trees": int(p.tree_count_), "depth": 6, "seconds": round(time.perf_counter() - t0, 1)}
        print(tid, out[tid], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "catboost__5000.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
