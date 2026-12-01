"""Where Kumo Tabular's held-out lead comes from: ensemble, kernel and sample-size ablations.

The study for docs/book/benchmarks/kumo_lead.ipynb. It needs the held-out tables
that benches/fit_heldout prepares in benches/fit_heldout/data, and the Kumo
environment of benches/bench_libraries_kumo.py (structured-data-models==0.2.1
and torch). Kumo jobs run in that environment, the other jobs in the repository
venv, and the assembly step joins both caches:

    K=~/.cache/mboostrs-venvs/kumo/bin/python
    $K benches/bench_kumo_lead.py --part kumo
    .venv/bin/python benches/bench_kumo_lead.py --part local
    .venv/bin/python benches/bench_kumo_lead.py --assemble

Each job reproduces the competitive held-out split of benches/competitive_heldout
(80/20 split by seed, training rows capped at 4,000 and test rows at 2,000) and
optionally subsamples the training rows. The loss is test mean squared error.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "benches/fit_heldout/data"
CACHE = ROOT / "benches/.cache/kumo_lead"
OUT = ROOT / "docs/book/benchmarks/bench_kumo_lead.json"
HELDOUT = ROOT / "docs/benchmarks/competitive_heldout"
#: Planted-truth tables written by benches/competitive_heldout/prep_synth.py.
PLANTED_DATA = ROOT / "benches/competitive_heldout/data"

#: Regression tables where Kumo's lead over every other library was large
#: (airfoil, kin8nm, grid stability, sarcos) or moderate (California, white wine).
TASKS = {
    "44957": "airfoil_self_noise", "44980": "kin8nm", "44977": "california_housing",
    "44971": "white_wine", "44973": "grid_stability", "44976": "sarcos",
}
#: Training-row counts below the full 80% split, for the sample-size curves.
CURVE = {"44957": (250, 500), "44980": (250, 1000), "44977": (250, 1000)}
SEEDS = (5000, 5001, 5002)
#: Regression generators of prep_synth.py, five draws each, with the variance
#: of their noise: the lowest mean squared error any predictor can reach.
#: S3's noise sd is 0.25 + 1.5 u with u = (x2 + 1) / 2 uniform on (0, 1).
PLANTED = {"S1": 0.25, "S2": 0.25, "S3": 0.0625 + 0.375 + 0.75, "S4": 1.0, "S5": 0.25, "S6": 0.25}
DRAWS = range(5)
KUMO_REVISION = "v1.0.1"


def split(tid, seed, n_train=0):
    """Training and test frames of the competitive held-out split; `n_train`
    > 0 keeps a seeded subsample of that many training rows. A planted table
    (S*_g) has fixed rows: the first `n_train` of its manifest are training."""
    import polars as pl
    from sklearn.model_selection import train_test_split

    if tid.startswith("S"):
        frame = pl.read_parquet(PLANTED_DATA / f"{tid}.parquet")
        manifest = json.loads((PLANTED_DATA / "manifest_synth.json").read_text())
        rows = {t["id"]: t["n_train"] for t in manifest["tasks"]}[tid]
        return frame[:rows], frame[rows:]
    frame = pl.read_parquet(DATA / f"{tid}.parquet")
    tr, te = train_test_split(np.arange(frame.height), test_size=0.2, random_state=seed)
    rng = np.random.default_rng(seed)
    if len(tr) > 4000:
        tr = rng.choice(tr, 4000, replace=False)
    if len(te) > 2000:
        te = rng.choice(te, 2000, replace=False)
    if n_train and n_train < len(tr):
        tr = np.random.default_rng(seed + 1).choice(tr, n_train, replace=False)
    return frame[np.sort(tr).tolist()], frame[np.sort(te).tolist()]


def _kumo(train, test, predictors, seed, estimators):
    import pandas as pd
    import sdm
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = sdm.models.KumoTabular(task="regression", size="small", device="cpu")

    def table(df):
        return sdm.TableTensor.from_pandas(
            pd.DataFrame(df.select(predictors).to_numpy(), columns=predictors),
            stypes={c: "numerical" for c in predictors}, device="cpu")

    target = sdm.TableTensor.from_pandas(
        pd.DataFrame({"target": train["y"].to_numpy()}), stypes={"target": "numerical"}, device="cpu")
    with torch.inference_mode():
        out = model(x_context=table(train), y_context=target, x_query=table(test),
                    num_estimators=estimators, estimator_batch_size=1,
                    generator=torch.Generator(device="cpu").manual_seed(seed))
    # The mean of the 999 predictive quantiles is the predictive mean.
    return out.numerical.mean(dim=-1).cpu().numpy().ravel()


def _gaussian_process(train, test, predictors, seed):
    """Gaussian process with one RBF length scale per predictor plus white
    noise, on rank-Gaussian predictors (one of Kumo's own feature transforms).
    Hyperparameters are fitted by marginal likelihood on at most 1,000 training
    rows, then the process is conditioned on all training rows."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.preprocessing import QuantileTransformer

    X = train.select(predictors).to_numpy().astype(float)
    Xt = test.select(predictors).to_numpy().astype(float)
    y = train["y"].to_numpy().astype(float)
    q = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal").fit(X)
    Z, Zt = q.transform(X), q.transform(Xt)
    kernel = ConstantKernel(1.0) * RBF(np.ones(Z.shape[1]), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-6, 1e1))
    sub = np.random.default_rng(seed).choice(len(Z), min(1000, len(Z)), replace=False)
    fitted = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2,
                                      random_state=seed).fit(Z[sub], y[sub])
    model = GaussianProcessRegressor(fitted.kernel_, normalize_y=True, optimizer=None).fit(Z, y)
    return model.predict(Zt)


def run_job(spec):
    """One job: ("kumo", task, seed, n_train, estimators), ("mboostrs", task,
    seed, n_train) or ("gp", task, seed). `n_train` 0 means the full split."""
    method, tid, seed = spec[0], spec[1], int(spec[2])
    n_train = int(spec[3]) if method in ("kumo", "mboostrs") else 0
    train, test = split(tid, seed, n_train)
    predictors = [c for c in train.columns if c != "y"]
    start = time.perf_counter()
    if method == "kumo":
        pred = _kumo(train, test, predictors, seed, int(spec[4]))
    elif method == "mboostrs":
        import mboostrs as mb

        result = mb.fit(train, "y", seed=seed)
        pred = result.predict(test, type="response")
        if isinstance(pred, dict):  # a distributional fit: score its predictive mean
            pred = result.model.predict(test, type="mean")
        pred = np.asarray(pred, dtype=float).ravel()
    elif method == "gp":
        pred = _gaussian_process(train, test, predictors, seed)
    else:
        raise ValueError(f"unknown method {method!r}")
    y = test["y"].to_numpy().astype(float)
    return {"method": method, "task": tid, "dataset": TASKS.get(tid, tid), "seed": seed,
            "n_train": train.height, "estimators": int(spec[4]) if method == "kumo" else None,
            "loss": float(np.mean((pred - y) ** 2)), "seconds": time.perf_counter() - start}


def specs(part):
    out = []
    for tid in TASKS:
        for seed in SEEDS:
            if part == "kumo":
                out += [("kumo", tid, seed, 0, 1), ("kumo", tid, seed, 0, 8)]
                out += [("kumo", tid, seed, n, 1) for n in CURVE.get(tid, ())]
            else:
                out += [("mboostrs", tid, seed, 0), ("gp", tid, seed)]
                out += [("mboostrs", tid, seed, n) for n in CURVE.get(tid, ())]
    for generator in PLANTED:
        for draw in DRAWS:
            tid = f"{generator}_{draw}"
            out.append(("kumo", tid, 5000, 0, 8) if part == "kumo" else ("mboostrs", tid, 5000, 0))
    return out


def run_part(part, workers):
    sys.path.insert(0, str(ROOT / "benches"))
    from _jobs import run_jobs

    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "RAYON_NUM_THREADS": "1"}
    rows = run_jobs("bench_kumo_lead", specs(part), CACHE / part, workers=workers,
                    timeout=3600, env=env, uses_mboostrs=lambda s: s[0] == "mboostrs")
    packages = (("structured-data-models", "torch") if part == "kumo" else ("scikit-learn",))
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "polars", *packages)}
    (CACHE / f"part_{part}.json").write_text(json.dumps(
        {"versions": versions, "python": sys.version.split()[0], "results": rows}, indent=1) + "\n")
    failed = [r for r in rows if r.get("_status") != "success"]
    print(f"{part}: {len(rows) - len(failed)} of {len(rows)} jobs succeeded")
    return not failed


def _heldout_rows():
    rows = []
    for name in ("results.jsonl", "results_kumo.jsonl"):
        rows += [json.loads(line) for line in (HELDOUT / name).read_text().splitlines() if line.strip()]
    return rows


def survey():
    """Per real regression table of the competitive held-out study that Kumo
    ran on: mean test loss by library over the seeds every library finished,
    and the share of test rows whose predictor values occur exactly in the
    training rows (seed 5000 split)."""
    import polars as pl

    rows = [r for r in _heldout_rows() if r.get("status") == "ok"]
    by = {(r["id"], r["seed"], r["arm"]): r for r in rows}
    tables = sorted({r["id"] for r in rows if r["arm"] == "kumo" and r["kind"] == "regression"
                     and not str(r["id"]).startswith("S")}, key=int)
    arms = ("kumo", "mboostrs", "catboost", "lightgbm", "xgboost", "ebm")
    out = []
    for tid in tables:
        seeds = [s for s in SEEDS if all((tid, s, a) in by for a in ("kumo", "mboostrs"))]
        train, test = split(tid, 5000)
        key = lambda df: set(map(tuple, df.drop("y").cast(pl.Utf8).rows()))
        seen = key(train)
        shared = float(np.mean([tuple(r) in seen for r in test.drop("y").cast(pl.Utf8).rows()]))
        y = pl.read_parquet(DATA / f"{tid}.parquet")["y"].to_numpy().astype(float)
        losses = {a: float(np.mean([by[(tid, s, a)]["loss"] for s in seeds]))
                  for a in arms if all((tid, s, a) in by for s in seeds)}
        out.append({"task": tid, "dataset": by[(tid, seeds[0], "kumo")]["name"],
                    "n_train": by[(tid, seeds[0], "kumo")]["n_train"], "p": train.width - 1,
                    "seeds": seeds, "response_variance": float(y.var()),
                    "shared_test_rows": shared, "loss": losses})
    return out


def planted(results):
    """Test loss on each planted draw: Kumo and the current mboostrs from this
    study's jobs, the tree libraries from the competitive held-out record
    (which also holds that study's mboostrs, as `mboostrs (heldout record)`)."""
    rows = [r for r in _heldout_rows() if r.get("status") == "ok" and str(r["id"]).startswith("S")]
    recorded = {(r["id"], r["arm"]): r["loss"] for r in rows}
    own = {(r["task"], r["method"]): r["loss"] for r in results if r["task"].startswith("S")}
    out = []
    for generator, noise in PLANTED.items():
        for draw in DRAWS:
            tid = f"{generator}_{draw}"
            loss = {"kumo": own[(tid, "kumo")], "mboostrs": own[(tid, "mboostrs")]}
            loss.update({a: recorded[(tid, a)] for a in ("catboost", "lightgbm", "xgboost", "ebm")
                         if (tid, a) in recorded})
            if (tid, "mboostrs") in recorded:
                loss["mboostrs (heldout record)"] = recorded[(tid, "mboostrs")]
            out.append({"generator": generator, "draw": draw, "task": tid,
                        "noise_variance": noise, "loss": loss})
    return out


def assemble():
    sys.path.insert(0, str(ROOT / "benches"))
    from _jobs import provenance

    parts = {p: json.loads((CACHE / f"part_{p}.json").read_text()) for p in ("kumo", "local")}
    results = parts["kumo"]["results"] + parts["local"]["results"]
    if any(r.get("_status") != "success" for r in results):
        raise RuntimeError("a job failed; rerun its part before assembling")
    protocol = {
        "tasks": TASKS, "curve_sizes": CURVE, "seeds": list(SEEDS),
        "split": "competitive held-out: 80/20 by seed, train capped at 4,000, test at 2,000",
        "subsample": "training rows drawn with seed + 1 from the full training split",
        "loss": "test mean squared error",
        "kumo": {"model": "nvidia/Kumo-Tabular", "revision": KUMO_REVISION, "size": "small",
                 "device": "cpu", "point": "mean of q001 through q999",
                 "estimators": "1 or 8 (8 is the held-out study's setting)"},
        "mboostrs": "mb.fit(train, 'y', seed=seed), predict(type='response')",
        "gaussian_process": "ARD RBF + white noise on rank-Gaussian predictors; "
                            "hyperparameters on <=1,000 training rows, 2 optimizer restarts",
        "planted": {"generators": PLANTED, "draws": list(DRAWS),
                    "source": "benches/competitive_heldout/prep_synth.py (fixed training and test rows)"},
        "heldout_source": "docs/benchmarks/competitive_heldout/results.jsonl and results_kumo.jsonl",
    }
    versions = {**parts["local"]["versions"],
                **{f"kumo env {k}": v for k, v in parts["kumo"]["versions"].items()},
                "kumo env python": parts["kumo"]["python"]}
    document = {
        "provenance": provenance(protocol=protocol, repeats={"seeds": len(SEEDS)},
                                 uncertainty="per-seed losses; the page reports seed means "
                                             "and seed-to-seed ranges", versions=versions),
        "protocol": protocol, "results": results, "survey": survey(), "planted": planted(results),
    }
    OUT.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(results)} jobs, {len(document['survey'])} "
          f"surveyed tables, {len(document['planted'])} planted generators")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("kumo", "local"))
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.part:
        sys.exit(0 if run_part(args.part, args.workers) else 1)
    if args.assemble:
        assemble()
        return
    ap.error("give --part kumo, --part local or --assemble")


if __name__ == "__main__":
    main()
