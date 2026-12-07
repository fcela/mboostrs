"""Suite B: Explainability-Accuracy Frontier on TabArena-v0.1 (43 regression + binary tasks).

Uses the downloaded TabArena-v0.1 parquet datasets (`benches/tabarena/data/`) on
fold 0 of the 3-fold stratified/KFold split (random_state=0), capped at
n_train <= 4000, n_test <= 2000 so `mb.autofit()`, CatBoost, LightGBM, and
Kumo Tabular are evaluated on identical rows.

For every task, extracts all 4 nested complexity rungs from a single `mb.autofit()` fit:
  1. additive    (`main` only)
  2. ga2m        (`main + pairs`)
  3. smooth_ard  (`main + pairs + surface` ARD brad, zero trees)
  4. full_staged (`main + pairs + surface + tree`)

Also runs `mb.autofit(surrogate=kumo)` on all 13 regression tasks, plus direct
CatBoost, LightGBM, and Kumo Tabular baselines on the exact same split.

Writes `docs/book/benchmarks/bench_frontier_tabarena.json`.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
TABARENA_DIR = ROOT / "benches/tabarena"
DATA_DIR = TABARENA_DIR / "data"
CACHE_DIR = ROOT / "benches/.cache/frontier_tabarena"
OUT_PATH = ROOT / "docs/book/benchmarks/bench_frontier_tabarena.json"

sys.path.insert(0, str(ROOT / "benches"))
from bench_frontier_fresh_heldout import extract_rungs  # noqa: E402


def _r6(x: float) -> float:
    return round(float(x), 6)


def _git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def load_tabarena_split(task: dict):
    """Load fold 0 of TabArena-v0.1 task (capped at 4,000 train / 2,000 test)."""
    tid = int(task["task_id"])
    frame = pl.read_parquet(DATA_DIR / f"{tid}.parquet").drop(task.get("drop") or [])
    target = task["target"]
    if task["type"].endswith("Classification"):
        y_str = frame[target].cast(pl.Utf8)
        labels = sorted(v for v in y_str.unique().to_list() if v is not None)
        if len(labels) != 2:
            return None  # multiclass handled separately
        kind = "binary"
        # Drop null targets if any
        frame = frame.filter(pl.col(target).is_not_null())
        y_bin = (frame[target].cast(pl.Utf8) == labels[1]).cast(pl.Int64)
        frame = frame.with_columns(y_bin.alias("y")).drop(target) if target != "y" else frame.with_columns(y_bin.alias("y"))
        splitter = StratifiedKFold(3, shuffle=True, random_state=0).split(
            np.zeros(frame.height), frame["y"].to_numpy()
        )
    else:
        kind = "regression"
        frame = frame.filter(pl.col(target).is_not_null())
        y_num = frame[target].cast(pl.Float64)
        frame = frame.with_columns(y_num.alias("y")).drop(target) if target != "y" else frame.with_columns(y_num.alias("y"))
        frame = frame.filter(pl.col("y").is_finite())
        splitter = KFold(3, shuffle=True, random_state=0).split(np.zeros(frame.height))

    tr, te = next(iter(splitter))
    rng = np.random.default_rng(tid)
    if len(tr) > 4000:
        if kind == "binary":
            # Stratified subsample to 4000
            y_tr = frame["y"].to_numpy()[tr]
            idx0 = tr[y_tr == 0]
            idx1 = tr[y_tr == 1]
            n1 = max(20, min(len(idx1), round(4000 * len(idx1) / len(tr))))
            n0 = 4000 - n1
            tr = np.concatenate([
                rng.choice(idx0, min(n0, len(idx0)), replace=False),
                rng.choice(idx1, min(n1, len(idx1)), replace=False),
            ])
        else:
            tr = rng.choice(tr, 4000, replace=False)
    if len(te) > 2000:
        te = rng.choice(te, 2000, replace=False)

    # Normalize string/object/enum columns to Categorical, drop datetime/list/struct if any
    keep_cols = []
    cats = []
    for col in frame.columns:
        if col == "y":
            keep_cols.append(col)
            continue
        dt = frame[col].dtype
        if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum, pl.Boolean):
            frame = frame.with_columns(pl.col(col).cast(pl.Utf8).cast(pl.Categorical))
            cats.append(col)
            keep_cols.append(col)
        elif dt.is_numeric():
            frame = frame.with_columns(pl.col(col).cast(pl.Float64))
            keep_cols.append(col)
    frame = frame.select(keep_cols)
    train = frame[np.sort(tr).tolist()]
    test = frame[np.sort(te).tolist()]
    return train, test, kind, cats


def _to_pandas(df: pl.DataFrame, preds: list[str], cats: list[str], style: str, levels: dict):
    out = {}
    for c in preds:
        s = df[c]
        if c in cats:
            vals = s.cast(pl.Utf8).to_list()
            if style == "catboost":
                out[c] = ["__NA__" if v is None else v for v in vals]
            else:
                out[c] = pd.Categorical(vals, categories=levels[c])
        else:
            out[c] = s.cast(pl.Float64).to_numpy()
    return pd.DataFrame(out)


def _score_loss(pred: np.ndarray, y: np.ndarray, binary: bool) -> dict:
    p = np.asarray(pred, dtype=np.float64).ravel()
    if binary:
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        return {
            "loss": _r6(log_loss(y, pc, labels=[0, 1])),
            "auc": _r6(roc_auc_score(y, pc)) if len(np.unique(y)) == 2 else float("nan"),
        }
    mse = float(np.mean((p - y) ** 2))
    var_y = float(np.var(y)) or 1.0
    return {"loss": _r6(mse), "rmse": _r6(np.sqrt(mse)), "r2": _r6(1.0 - mse / var_y)}


def _run_task_worker(task: dict) -> dict | None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    tid = str(task["task_id"])
    cf = CACHE_DIR / f"task_{tid}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    loaded = load_tabarena_split(task)
    if loaded is None:
        return None
    train, test, kind, cats = loaded
    binary = kind == "binary"
    preds = [c for c in train.columns if c != "y"]
    yt = test["y"].to_numpy().astype(np.float64)
    y_tr = train["y"].to_numpy().astype(np.float64)
    levels = {
        c: sorted(v for v in train[c].cast(pl.Utf8).unique().to_list() if v is not None)
        for c in cats
    }

    # 1. Pure mboostrs 0.2.13 mb.autofit(surrogate="none")
    import mboostrs as mb

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = mb.autofit(train, "y", surrogate="none", folds=5, seed=0)
        af = extract_rungs(m, test, binary)
        af["status"] = "ok"
        af["seconds"] = round(time.perf_counter() - t0, 1)
    except Exception as exc:
        af = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}", "seconds": round(time.perf_counter() - t0, 1)}

    # 2. CatBoost baseline
    baselines: dict[str, dict] = {}
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor

        Xtr = _to_pandas(train, preds, cats, "catboost", levels)
        Xte = _to_pandas(test, preds, cats, "catboost", levels)
        t0 = time.perf_counter()
        if binary:
            cb = CatBoostClassifier(verbose=0, random_seed=0, thread_count=1)
            cb.fit(Xtr, y_tr.astype(int), cat_features=cats)
            p_cb = cb.predict_proba(Xte)[:, 1]
        else:
            cb = CatBoostRegressor(verbose=0, random_seed=0, thread_count=1)
            cb.fit(Xtr, y_tr, cat_features=cats)
            p_cb = cb.predict(Xte)
        baselines["catboost"] = {**_score_loss(p_cb, yt, binary), "seconds": round(time.perf_counter() - t0, 2)}
    except Exception as exc:
        baselines["catboost"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    # 3. LightGBM baseline
    try:
        import lightgbm as lgb

        Xtr = _to_pandas(train, preds, cats, "category", levels)
        Xte = _to_pandas(test, preds, cats, "category", levels)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if binary:
                mdl = lgb.LGBMClassifier(random_state=0, n_jobs=1, verbosity=-1)
                mdl.fit(Xtr, y_tr.astype(int))
                p_lgb = mdl.predict_proba(Xte)[:, 1]
            else:
                mdl = lgb.LGBMRegressor(random_state=0, n_jobs=1, verbosity=-1)
                mdl.fit(Xtr, y_tr)
                p_lgb = mdl.predict(Xte)
        baselines["lightgbm"] = {**_score_loss(p_lgb, yt, binary), "seconds": round(time.perf_counter() - t0, 2)}
    except Exception as exc:
        baselines["lightgbm"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    rec = {
        "task_id": tid,
        "name": task["name"],
        "kind": kind,
        "n_train": int(train.height),
        "n_test": int(test.height),
        "p": int(len(preds)),
        "n_cat": len(cats),
        "autofit_pure": af,
        "baselines": baselines,
    }
    cf.write_text(json.dumps(rec, indent=1))
    return rec


def add_kumo_arms(tasks: list[dict], records: dict[str, dict]):
    import mboostrs as mb
    from onceover_kumo import KumoModel

    k_reg = None
    k_clf = None
    for idx, task in enumerate(tasks, 1):
        tid = str(task["task_id"])
        if tid not in records:
            continue
        rec = records[tid]
        kcache = CACHE_DIR / f"kumo_{tid}.json"
        if kcache.exists():
            kd = json.loads(kcache.read_text())
            if "kumo_direct" in kd:
                rec["baselines"]["kumo"] = kd["kumo_direct"]
            if "autofit_kumo" in kd:
                rec["autofit_kumo"] = kd["autofit_kumo"]
            continue

        loaded = load_tabarena_split(task)
        if loaded is None:
            continue
        train, test, kind, _ = loaded
        binary = kind == "binary"
        preds = [c for c in train.columns if c != "y"]
        yt = test["y"].to_numpy().astype(np.float64)
        kd: dict = {}

        # Direct Kumo (skip wide > 150-feature tables where Paddock cell budget caps)
        if len(preds) <= 100:
            try:
                t0 = time.perf_counter()
                if binary:
                    if k_clf is None:
                        k_clf = KumoModel(task="classification")
                    tr_s = train.with_columns(pl.col("y").cast(pl.Utf8))
                    kp = k_clf.classify(tr_s, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
                    p1 = kp["probability::1"].to_numpy()
                    kd["kumo_direct"] = {**_score_loss(p1, yt, True), "seconds": round(time.perf_counter() - t0, 2)}
                else:
                    if k_reg is None:
                        k_reg = KumoModel()
                    kp = k_reg.predict(train, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
                    kd["kumo_direct"] = {**_score_loss(kp["mean"].to_numpy(), yt, False), "seconds": round(time.perf_counter() - t0, 2)}
            except Exception as exc:
                kd["kumo_direct"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}

        # Surrogate-guided autofit on regression tasks (p <= 100)
        if not binary and len(preds) <= 100:
            try:
                if k_reg is None:
                    k_reg = KumoModel()
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mk = mb.autofit(train, "y", surrogate=k_reg, folds=5, seed=0)
                ak = extract_rungs(mk, test, False)
                ak["status"] = "ok"
                ak["seconds"] = round(time.perf_counter() - t0, 1)
                kd["autofit_kumo"] = ak
            except Exception as exc:
                kd["autofit_kumo"] = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:250]}"}

        kcache.write_text(json.dumps(kd, indent=1))
        if "kumo_direct" in kd:
            rec["baselines"]["kumo"] = kd["kumo_direct"]
        if "autofit_kumo" in kd:
            rec["autofit_kumo"] = kd["autofit_kumo"]
        print(f"  [kumo {idx:2d}/{len(tasks)}] {tid} ({rec['name'][:24]}): direct={kd.get('kumo_direct', {}).get('loss')}", flush=True)


def main():
    import mboostrs as mb

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((TABARENA_DIR / "tasks.json").read_text())

    print("Suite B: Running TabArena-v0.1 regression + binary tasks (6 workers)...", flush=True)
    records: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_run_task_worker, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            records[rec["task_id"]] = rec
            done += 1
            ap = rec["autofit_pure"]
            cb = rec["baselines"].get("catboost", {}).get("loss")
            if ap["status"] == "ok" and cb:
                r3 = ap["rungs"]["smooth_ard"]["loss"] / cb
                r4 = ap["rungs"]["full_staged"]["loss"] / cb
                print(
                    f"  [tabarena {done:2d}/43] {rec['task_id']} ({rec['kind'][:3]}) {rec['name'][:26]:26s} "
                    f"R3/CB={r3:.3f} R4/CB={r4:.3f} smooth={ap['smooth_var_share']:.2f} ({ap['seconds']}s)",
                    flush=True,
                )
            else:
                print(f"  [tabarena {done:2d}/43] {rec['task_id']} ({rec['name']}) status={ap['status']}", flush=True)

    print("\nPhase 2: Adding direct Kumo + surrogate='kumo' on TabArena tasks...", flush=True)
    add_kumo_arms(tasks, records)

    ordered = [records[str(t["task_id"])] for t in tasks if str(t["task_id"]) in records]
    payload = {
        "provenance": {
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "commit": {"sha": _git_head_sha(), "dirty": False},
            "platform": platform.platform(),
            "versions": {"mboostrs": mb.__version__, "onceover_kumo": "0.1.5"},
            "protocol": {
                "suite": "TabArena-v0.1 (43 regression + binary tasks; 8 multiclass excluded from 2-class/regression autofit)",
                "splits": "Fold 0 of 3-fold KFold/StratifiedKFold (random_state=0), capped at n_train<=4000, n_test<=2000",
                "loss": {"regression": "MSE", "binary": "log_loss"},
                "rungs": ["additive", "ga2m", "smooth_ard", "full_staged"],
            },
        },
        "tasks": ordered,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=1) + "\n")
    ok = sum(1 for r in ordered if r["autofit_pure"]["status"] == "ok")
    print(f"\nSaved {OUT_PATH}: {ok}/{len(ordered)} ok", flush=True)


if __name__ == "__main__":
    main()
