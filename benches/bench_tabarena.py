"""mboostrs on the 51 TabArena-v0.1 tasks.

    python benches/tabarena/download.py          # data into benches/tabarena/data
    python benches/bench_tabarena.py --workers 3 # -> docs/book/benchmarks/bench_tabarena.json

Each task is split into three folds (stratified for classification, seed 0),
the protocol of TabArena's first repeat. TabArena's own split files could not
be downloaded: OpenML's split service returned errors on 2026-12-02. Every fold
fits `mb.fit(train, target, seed=0)` and scores the test rows with TabArena's
metric: RMSE for regression, ROC AUC for binary classification and log loss
for multiclass classification. A two-level label target is recoded to 0/1 (the
second level in sorted order is 1), because `mb.fit` reads a Binomial response
only as numbers. A failed fit is recorded with its error.

`run_spec` scores a given specification (formula, family and step-count
rule) on the same folds; the hand-search study uses it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "benches/tabarena"
DATA = HERE / "data"
CACHE = ROOT / "benches/.cache/tabarena"
OUT = ROOT / "docs/book/benchmarks/bench_tabarena.json"
FOLDS = 3


def tasks():
    return {t["task_id"]: t for t in json.loads((HERE / "tasks.json").read_text())}


def load(task_id, fold):
    """Training and test frames of one fold, with the target prepared for mb.fit,
    and the task's kind and class labels."""
    import polars as pl
    from sklearn.model_selection import KFold, StratifiedKFold

    task = tasks()[task_id]
    frame = pl.read_parquet(DATA / f"{task_id}.parquet").drop(task.get("drop") or [])
    target = task["target"]
    labels = None
    if task["type"].endswith("Classification"):
        y = frame[target].cast(pl.Utf8)
        labels = sorted(y.unique().to_list())
        kind = "binary" if len(labels) == 2 else "multiclass"
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(frame.height), y.to_numpy())
        if kind == "binary":
            frame = frame.with_columns((y == labels[1]).cast(pl.Int64).alias(target))
        else:
            frame = frame.with_columns(y.cast(pl.Categorical).alias(target))
    else:
        kind = "regression"
        frame = frame.with_columns(frame[target].cast(pl.Float64))
        splitter = KFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(frame.height))
    train_rows, test_rows = list(splitter)[fold]
    return frame[train_rows.tolist()], frame[test_rows.tolist()], target, kind, labels


def score(kind, labels, y, pred, model=None):
    from sklearn.metrics import log_loss, roc_auc_score

    if kind == "regression":
        return {"rmse": float(np.sqrt(np.mean((np.asarray(pred, float).ravel() - y) ** 2)))}
    if kind == "binary":
        return {"auc": float(roc_auc_score(y, np.asarray(pred, float).ravel()))}
    prob = np.asarray(pred, float)
    order = list(getattr(model, "classes_", None) or getattr(model, "levels", None) or labels)
    prob = prob[:, [order.index(c) for c in labels]]
    return {"log_loss": float(log_loss(y, np.clip(prob, 1e-15, 1), labels=labels))}


def _predict(fit, test, kind):
    pred = fit.predict(test, type="response")
    if isinstance(pred, dict):
        pred = fit.model.predict(test, type="mean")
    return pred


def run_job(spec):
    import mboostrs as mb

    method, task_id, fold = spec[0], int(spec[1]), int(spec[2])
    train, test, target, kind, labels = load(task_id, fold)
    y = test[target].to_numpy() if kind != "multiclass" else test[target].cast(str).to_numpy()
    out = {"method": method, "task_id": task_id, "name": tasks()[task_id]["name"], "kind": kind,
           "fold": fold, "n_train": train.height, "n_test": test.height, "p": train.width - 1}
    start = time.perf_counter()
    try:
        fit = mb.fit(train, target, seed=0)
        out["final"] = fit.to_dict()["final"]
        out["scores"] = score(kind, labels, y, _predict(fit, test, kind), fit.model)
        out["status"] = "ok"
    except Exception as exc:
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    out["seconds"] = time.perf_counter() - start
    return out


def main():
    sys.path.insert(0, str(ROOT / "benches"))
    from _jobs import provenance, run_jobs

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    specs = [("mb.fit", task_id, fold) for task_id in sorted(tasks()) for fold in range(FOLDS)]
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1"}
    rows = run_jobs("bench_tabarena", specs, CACHE, workers=args.workers, timeout=3600, env=env)
    protocol = {"suite": "TabArena-v0.1 (51 tasks; github.com/autogluon/tabarena)",
                "splits": "3 folds, stratified for classification, seed 0 (TabArena's split files "
                          "were unavailable from OpenML)",
                "call": "mb.fit(train, target, seed=0)",
                "metrics": {"regression": "RMSE", "binary": "ROC AUC", "multiclass": "log loss"},
                "binary target": "two-level labels recoded to 0/1, second level in sorted order is 1"}
    OUT.write_text(json.dumps({"provenance": provenance(protocol=protocol, repeats={"folds": FOLDS},
                                                        uncertainty="per-fold scores"),
                               "protocol": protocol, "results": rows}, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(r.get('status') == 'ok' for r in rows)} of {len(rows)} ok")


if __name__ == "__main__":
    main()
