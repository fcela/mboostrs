"""Ten-task development benchmark: mb.fit vs CatBoost, LightGBM, XGBoost, EBM.

Scores 10 tasks (2 scikit-learn datasets and 8 simulated nonlinear,
interaction, heavy-tailed and binary generators) on 3 random 80/20 splits each,
recording test MSE / log-loss and wall-clock fit+predict seconds in
docs/benchmarks/unseen_heldout/results.json.

The suite was held out for its first run (0.2.7 code). The 0.2.8 change to the
specification search was tuned after seeing those results, so later runs are
development measurements, not held-out ones.
"""

from __future__ import annotations

import json
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    make_friedman1,
    make_friedman2,
    make_friedman3,
)

import mboostrs as mb

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs/benchmarks/unseen_heldout"


def _tasks():
    rng = np.random.default_rng(20261128)
    tasks = []

    # 1-2: sklearn real datasets (not in heldout_competition OpenML-CTR23/UCI list)
    diab = load_diabetes()
    tasks.append(("sklearn_diabetes", "regression", diab.data, diab.target.astype(float)))
    bc = load_breast_cancer()
    tasks.append(("sklearn_breast_cancer", "binary", bc.data, bc.target.astype(float)))

    # 3-5: Friedman 1, 2, 3 nonlinear surfaces (2,500 rows)
    X1, y1 = make_friedman1(n_samples=2500, n_features=12, noise=1.0, random_state=101)
    tasks.append(("friedman1_2500", "regression", X1, y1))
    X2, y2 = make_friedman2(n_samples=2500, noise=50.0, random_state=102)
    tasks.append(("friedman2_2500", "regression", X2, y2))
    X3, y3 = make_friedman3(n_samples=2500, noise=0.1, random_state=103)
    tasks.append(("friedman3_2500", "regression", X3, y3))

    # 6: Ishigami 3D + 9 noise covariates (2,500 rows)
    Xi = rng.uniform(-np.pi, np.pi, (2500, 12))
    yi = np.sin(Xi[:, 0]) + 7.0 * np.sin(Xi[:, 1]) ** 2 + 0.1 * (Xi[:, 2] ** 4) * np.sin(Xi[:, 0]) + rng.normal(0, 0.5, 2500)
    tasks.append(("ishigami_12d", "regression", Xi, yi))

    # 7: Heavy-tailed Student-t3 heteroscedastic interaction (2,000 rows)
    Xt = rng.uniform(-2.0, 2.0, (2000, 10))
    yt = np.sin(2 * Xt[:, 0]) + Xt[:, 1] * Xt[:, 2] + (0.3 + 0.5 * np.abs(Xt[:, 3])) * rng.standard_t(3.0, 2000)
    tasks.append(("student_t3_hetero_inter", "regression", Xt, yt))

    # 8: Binary nonlinear + pairwise XOR-product (2,500 rows, 15 features)
    Xb = rng.standard_normal((2500, 15))
    eta = 1.6 * np.sin(1.5 * Xb[:, 0]) + 1.8 * Xb[:, 1] * Xb[:, 2] - 0.9 * Xb[:, 3] ** 2 + 0.6 * Xb[:, 4]
    yb = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
    tasks.append(("binary_xor_sin_15d", "binary", Xb, yb))

    # 9: Wide sparse binary (2,000 rows, 40 features, 5 active)
    Xw = rng.standard_normal((2000, 40))
    etaw = 1.4 * Xw[:, 0] - 1.2 * Xw[:, 1] + 1.5 * (Xw[:, 2] * Xw[:, 3]) + 0.8 * np.cos(2 * Xw[:, 4])
    yw = rng.binomial(1, 1.0 / (1.0 + np.exp(-etaw))).astype(float)
    tasks.append(("binary_wide_40d", "binary", Xw, yw))

    # 10: High-n additive + interaction regression (10,000 rows, 12 features)
    Xl = rng.standard_normal((10000, 12))
    yl = 2.0 * np.sin(Xl[:, 0]) + 1.2 * Xl[:, 1] ** 2 + 0.9 * Xl[:, 2] * Xl[:, 3] + rng.normal(0, 0.8, 10000)
    tasks.append(("reg_10k_12d", "regression", Xl, yl))
    return tasks


def _loss(y_true, pred, kind):
    if kind == "binary":
        p = np.clip(pred, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    return float(np.mean((y_true - pred) ** 2))


def _run_arm(arm, X_tr, y_tr, X_te, kind, seed):
    cols = [f"x{j}" for j in range(X_tr.shape[1])]
    t0 = time.perf_counter()
    if arm == "mboostrs":
        df_tr = pl.DataFrame({c: X_tr[:, j] for j, c in enumerate(cols)}).with_columns(pl.Series("y", y_tr))
        df_te = pl.DataFrame({c: X_te[:, j] for j, c in enumerate(cols)})
        fit = mb.fit(df_tr, "y", seed=seed)
        raw = fit.predict(df_te, type="response") if kind == "binary" else fit.predict(df_te)
        if isinstance(raw, dict):
            raw = fit.model.predict(df_te, type="mean")
        pred = np.asarray(raw, float).ravel()
    elif arm == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostClassifier if kind == "binary" else CatBoostRegressor
        m = cls(thread_count=1, random_seed=seed, verbose=0, allow_writing_files=False).fit(X_tr, y_tr)
        pred = m.predict_proba(X_te)[:, 1] if kind == "binary" else m.predict(X_te)
    elif arm == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMClassifier if kind == "binary" else LGBMRegressor
        m = cls(n_jobs=1, random_state=seed, verbose=-1).fit(X_tr, y_tr)
        pred = m.predict_proba(X_te)[:, 1] if kind == "binary" else m.predict(X_te)
    elif arm == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if kind == "binary" else XGBRegressor
        m = cls(n_jobs=1, random_state=seed, tree_method="hist").fit(X_tr, y_tr)
        pred = m.predict_proba(X_te)[:, 1] if kind == "binary" else m.predict(X_te)
    elif arm == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
        cls = ExplainableBoostingClassifier if kind == "binary" else ExplainableBoostingRegressor
        m = cls(n_jobs=1, random_state=seed).fit(pd.DataFrame(X_tr, columns=cols), y_tr)
        pred = m.predict_proba(pd.DataFrame(X_te, columns=cols))[:, 1] if kind == "binary" else m.predict(pd.DataFrame(X_te, columns=cols))
    else:
        raise ValueError(arm)
    return pred, time.perf_counter() - t0


def _run_one_task(args):
    task, arms = args
    name, kind, X, y = task
    n = X.shape[0]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in (0, 1, 2):
            perm = np.random.default_rng(seed + 1000).permutation(n)
            cut = int(0.8 * n)
            tr, te = perm[:cut], perm[cut:]
            for arm in arms:
                pred, sec = _run_arm(arm, X[tr], y[tr], X[te], kind, seed)
                out.append({
                    "task": name, "kind": kind, "seed": seed, "arm": arm,
                    "loss": _loss(y[te], pred, kind), "seconds": round(sec, 3),
                })
    print(f"finished {name} ({kind}, n={n}, p={X.shape[1]})", flush=True)
    return out


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description="Fresh unseen held-out benchmark.")
    parser.add_argument(
        "--mboostrs-only", action="store_true",
        help="Refresh only the mboostrs arm, preserving recorded competitor rows verbatim.",
    )
    cli_args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_arms = ("mboostrs", "catboost", "lightgbm", "xgboost", "ebm")
    run_arms = ("mboostrs",) if cli_args.mboostrs_only else all_arms
    rows = []
    if cli_args.mboostrs_only and (OUT_DIR / "results.json").exists():
        prev = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
        rows.extend(r for r in prev.get("rows", []) if r.get("arm") != "mboostrs")

    with ProcessPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(_run_one_task, [(t, run_arms) for t in _tasks()]):
            rows.extend(chunk)

    # Aggregate mean loss per (task, arm) and rank
    arms = all_arms
    task_names = sorted({r["task"] for r in rows})
    summary = {a: {"ranks": [], "wins": 0, "med_seconds": 0.0} for a in arms}
    per_task = {}
    for t in task_names:
        scores = {}
        for a in arms:
            vals = [r["loss"] for r in rows if r["task"] == t and r["arm"] == a]
            scores[a] = float(np.mean(vals))
        per_task[t] = scores
        ordered = sorted(scores.items(), key=lambda kv: kv[1])
        summary[ordered[0][0]]["wins"] += 1
        for rk, (a, _) in enumerate(ordered, 1):
            summary[a]["ranks"].append(rk)
    for a in arms:
        summary[a]["mean_rank"] = round(float(np.mean(summary[a]["ranks"])), 2)
        summary[a]["med_seconds"] = round(float(np.median([r["seconds"] for r in rows if r["arm"] == a])), 3)
        del summary[a]["ranks"]

    out = {"mboostrs_version": mb.__version__, "tasks": task_names, "summary": summary, "per_task_mean_loss": per_task, "rows": rows}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Ten-task development benchmark",
        "",
        f"`mboostrs` `{mb.__version__}` against four libraries at their defaults on 10 tasks "
        "(3 splits each, 30 runs per library). The suite was held out only for its first run, "
        "on the 0.2.7 code, where mboostrs placed third (mean rank 2.60, behind EBM 1.70 and "
        "CatBoost 1.90). The 0.2.8 specification-search change was tuned after seeing those "
        "results, so later runs are development measurements.",
        "",
        "| Library | Mean Rank (10 tasks) | Tasks Won | Median Fit+Predict (s) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for a, st in sorted(summary.items(), key=lambda kv: kv[1]["mean_rank"]):
        lines.append(f"| {a} | {st['mean_rank']:.2f} | {st['wins']} | {st['med_seconds']:.2f} |")
    (OUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
