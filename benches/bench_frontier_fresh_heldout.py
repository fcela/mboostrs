"""Suite A: Explainability-Accuracy Frontier across all 55 unseen fresh_heldout tables.

Evaluates `mboostrs 0.2.13` `mb.autofit()` across four nested complexity rungs
from a single fit per table:
  1. additive    (`main` only: 1D curves bols / bmono / bbs)
  2. ga2m        (`main + pairs`: 1D curves + centered 2D tensor heatmaps)
  3. smooth_ard  (`main + pairs + surface`: adds ARD Matérn-3/2 brad, zero trees)
  4. full_staged (`main + pairs + surface + tree`: adds shallow residual btree)

Joins exact seed-7000 splits against the frozen baselines in
`docs/benchmarks/fresh_heldout/results_v0.2.11.jsonl` and `results_kumo.jsonl`
(CatBoost, LightGBM, XGBoost, EBM, Kumo Tabular, legacy mb.fit 0.2.11, reference).

Writes `docs/book/benchmarks/bench_frontier_fresh_heldout.json`.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA_FALLBACK = Path("/Users/fcela/src/public_github/mboostrs/benches/fresh_heldout/data")
DATA_DIR = Path(
    os.environ.get(
        "HELDOUT_DATA_DIR",
        str(ROOT / "benches/fresh_heldout/data")
        if (ROOT / "benches/fresh_heldout/data/manifest.json").exists()
        else str(MAIN_DATA_FALLBACK),
    )
)
RESULTS_V211 = ROOT / "docs/benchmarks/fresh_heldout/results_v0.2.11.jsonl"
RESULTS_KUMO = ROOT / "docs/benchmarks/fresh_heldout/results_kumo.jsonl"
OUT_PATH = ROOT / "docs/book/benchmarks/bench_frontier_fresh_heldout.json"
CACHE_DIR = ROOT / "benches/.cache/frontier_fresh_heldout"
SEED = 7000


def _r6(x: float) -> float:
    return round(float(x), 6)


def _git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def load_split(task: dict, seed: int = SEED):
    """Exact split matching benches/competitive_heldout/run_one.py."""
    did = int(task["id"])
    frame = pl.read_parquet(DATA_DIR / f"{did}.parquet")
    binary = task["kind"] == "binary"
    strat = frame["y"].to_numpy() if binary else None
    tr, te = train_test_split(
        np.arange(frame.height), test_size=0.2, random_state=seed, stratify=strat
    )
    rng = np.random.default_rng(seed)
    if len(tr) > 4000:
        tr = rng.choice(tr, 4000, replace=False)
    if len(te) > 2000:
        te = rng.choice(te, 2000, replace=False)
    for c in task["categorical"]:
        frame = frame.with_columns(pl.col(c).cast(pl.Categorical))
    train = frame[np.sort(tr).tolist()]
    test = frame[np.sort(te).tolist()]
    return train, test, binary


def _score_pred(pred: np.ndarray, y: np.ndarray, binary: bool) -> dict:
    p = np.asarray(pred, dtype=np.float64).ravel()
    if binary:
        pc = np.clip(p, 1e-15, 1.0 - 1e-15)
        loss = float(log_loss(y, pc, labels=[0, 1]))
        auc = float(roc_auc_score(y, pc)) if len(np.unique(y)) == 2 else float("nan")
        return {"loss": _r6(loss), "auc": _r6(auc)}
    mse = float(np.mean((p - y) ** 2))
    var_y = float(np.var(y)) or 1.0
    return {"loss": _r6(mse), "rmse": _r6(np.sqrt(mse)), "r2": _r6(1.0 - mse / var_y)}


def extract_rungs(model, test: pl.DataFrame, binary: bool) -> dict:
    """Evaluate all 4 nested complexity rungs from one StagedBoostModel."""
    yt = test["y"].to_numpy().astype(np.float64)
    dec = model.decompose(test)
    names = list(model.stage_names)

    rung_stages = [
        ("additive", "main"),
        ("ga2m", "pairs"),
        ("smooth_ard", "surface"),
        ("full_staged", "tree"),
    ]
    rungs = {}
    stage_vars = {}
    last_k = 0
    for rung_name, stage_col in rung_stages:
        if stage_col in names:
            last_k = names.index(stage_col) + 1
            stage_vars[stage_col] = float(np.var(dec[stage_col].to_numpy())) if stage_col in dec.columns else 0.0
        else:
            stage_vars[stage_col] = 0.0
        prefix = model[:last_k] if last_k < len(names) else model
        pred = np.asarray(prefix.predict(test, type="response"), dtype=np.float64)
        rungs[rung_name] = _score_pred(pred, yt, binary)

    tot_var = sum(stage_vars.values()) or 1.0
    stage_shares = {k: round(v / tot_var, 4) for k, v in stage_vars.items()}
    stage_details = [
        {
            "name": s.spec.name,
            "status": s.status,
            "mstop": int(s.mstop),
            "delta_cv_pct": round(float(s.delta_cv_pct), 2),
            "seconds": round(float(s.seconds), 1),
        }
        for s in model.stages
    ]
    out = {
        "rungs": rungs,
        "active_stages": [s.spec.name for s in model.active_stages],
        "stage_shares": stage_shares,
        "smooth_var_share": round(1.0 - stage_shares.get("tree", 0.0), 4),
        "stage_details": stage_details,
    }
    if model.surrogate_spec is not None:
        fid = getattr(model.surrogate_spec, "fidelity", None)
        if fid:
            out["kumo_r2_additive"] = round(float(fid.get("r2_additive", 0.0)), 4)
            out["kumo_r2_ga2m"] = round(float(fid.get("r2_ga2m", 0.0)), 4)
            out["kumo_n_dropped"] = len(getattr(model.surrogate_spec, "dropped_features", []))
    return out


def _run_pure_worker(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import mboostrs as mb

    tid = str(task["id"])
    cache_file = CACHE_DIR / f"pure_{tid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    train, test, binary = load_split(task, SEED)
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mb.autofit(train, "y", surrogate="none", folds=5, seed=SEED)
        res = extract_rungs(model, test, binary)
        res["status"] = "ok"
        res["seconds"] = round(time.perf_counter() - t0, 1)
    except Exception as exc:
        res = {
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "seconds": round(time.perf_counter() - t0, 1),
        }
    rec = {
        "id": tid,
        "name": task["name"],
        "kind": task["kind"],
        "n_train": int(train.height),
        "n_test": int(test.height),
        "p": int(train.width - 1),
        "n_cat": len(task["categorical"]),
        "autofit_pure": res,
    }
    cache_file.write_text(json.dumps(rec, indent=1))
    return rec


def run_kumo_surrogate(tasks: list[dict]) -> dict[str, dict]:
    import mboostrs as mb
    from onceover_kumo import KumoModel

    out: dict[str, dict] = {}
    reg_tasks = [t for t in tasks if t["kind"] == "regression"]
    todo = [t for t in reg_tasks if not (CACHE_DIR / f"kumo_{t['id']}.json").exists()]
    for t in reg_tasks:
        cf = CACHE_DIR / f"kumo_{t['id']}.json"
        if cf.exists():
            out[str(t["id"])] = json.loads(cf.read_text())
    if not todo:
        return out

    kumo = KumoModel()
    print(f"\nPhase 2: Running surrogate='kumo' on {len(todo)} regression tables (device={kumo.device})", flush=True)
    for idx, task in enumerate(todo, 1):
        tid = str(task["id"])
        train, test, binary = load_split(task, SEED)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = mb.autofit(train, "y", surrogate=kumo, folds=5, seed=SEED)
            res = extract_rungs(model, test, binary)
            res["status"] = "ok"
            res["seconds"] = round(time.perf_counter() - t0, 1)
        except Exception as exc:
            res = {
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "seconds": round(time.perf_counter() - t0, 1),
            }
        (CACHE_DIR / f"kumo_{tid}.json").write_text(json.dumps(res, indent=1))
        out[tid] = res
        if res["status"] == "ok":
            r = res["rungs"]
            print(
                f"  [kumo {idx:2d}/{len(todo)}] {tid} ({task['name']}): "
                f"R1={r['additive']['r2']:.3f} R2={r['ga2m']['r2']:.3f} "
                f"R3={r['smooth_ard']['r2']:.3f} R4={r['full_staged']['r2']:.3f} ({res['seconds']}s)",
                flush=True,
            )
        else:
            print(f"  [kumo {idx:2d}/{len(todo)}] {tid} ERROR: {res['error']}", flush=True)
    return out


def main():
    import mboostrs as mb

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    tasks = manifest["tasks"]

    # Load frozen seed-7000 baselines
    baselines: dict[str, dict[str, dict]] = {}
    for src in (RESULTS_V211, RESULTS_KUMO):
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("seed") != SEED or r.get("status") != "ok":
                continue
            baselines.setdefault(str(r["id"]), {})[r["arm"]] = {
                "loss": _r6(r["loss"]),
                "seconds": round(float(r.get("fit_predict_seconds") or r.get("seconds") or 0.0), 2),
                **({"ece": _r6(r["ece"])} if r.get("ece") is not None else {}),
            }

    print(f"Phase 1: Running autofit(surrogate='none') on {len(tasks)} fresh_heldout tables (6 workers)...", flush=True)
    pure_by_id: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_run_pure_worker, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            pure_by_id[rec["id"]] = rec
            done += 1
            ap = rec["autofit_pure"]
            if ap["status"] == "ok":
                cb = baselines.get(rec["id"], {}).get("catboost", {}).get("loss")
                r = ap["rungs"]
                ratio4 = r["full_staged"]["loss"] / cb if cb else float("nan")
                ratio3 = r["smooth_ard"]["loss"] / cb if cb else float("nan")
                print(
                    f"  [pure {done:2d}/{len(tasks)}] {rec['id']:>6s} ({rec['kind'][:3]}) {rec['name'][:26]:26s} "
                    f"R3/CB={ratio3:.3f} R4/CB={ratio4:.3f} smooth={ap['smooth_var_share']:.2f} ({ap['seconds']}s)",
                    flush=True,
                )
            else:
                print(f"  [pure {done:2d}/{len(tasks)}] {rec['id']} ERROR: {ap['error']}", flush=True)

    kumo_by_id = run_kumo_surrogate(tasks)

    rows = []
    for t in tasks:
        tid = str(t["id"])
        rec = dict(pure_by_id[tid])
        rec["baselines"] = baselines.get(tid, {})
        if tid in kumo_by_id:
            rec["autofit_kumo"] = kumo_by_id[tid]
        rows.append(rec)

    payload = {
        "provenance": {
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "commit": {"sha": _git_head_sha(), "dirty": False},
            "platform": platform.platform(),
            "versions": {"mboostrs": mb.__version__, "onceover_kumo": "0.1.5"},
            "protocol": {
                "suite": "fresh_heldout (55 unseen tables: 22 regression, 33 binary)",
                "seed": SEED,
                "loss": {"regression": "MSE", "binary": "log_loss"},
                "rungs": ["additive", "ga2m", "smooth_ard", "full_staged"],
                "note": "Exact seed-7000 splits matching docs/benchmarks/fresh_heldout/results_v0.2.11.jsonl and results_kumo.jsonl.",
            },
        },
        "tasks": rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=1) + "\n")
    ok_pure = sum(1 for r in rows if r["autofit_pure"]["status"] == "ok")
    ok_kumo = sum(1 for r in rows if r.get("autofit_kumo", {}).get("status") == "ok")
    print(f"\nSaved {OUT_PATH}: pure ok {ok_pure}/{len(rows)}, kumo ok {ok_kumo}/22", flush=True)


if __name__ == "__main__":
    main()
