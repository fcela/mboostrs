"""Kumo Tabular as a teacher for mboostrs's specification search.

On each training split, Kumo Tabular predicts every training row from the other
four fifths of the training rows (5-fold cross-fitting, so no row is in its own
context); these predictions are the teacher's labels. `mb.fit` searches for a
specification with the teacher's labels as the response, and that formula is
then fitted to the real responses with its step count tuned by 5-fold
cross-validation. The test rows score:

- `kumo`: Kumo with all training rows as context;
- `mb.fit`: `mb.fit` on the real responses (its own specification search);
- `teacher spec`: the formula chosen on the teacher's labels, fitted to the real
  responses;
- `distilled`: the same formula fitted to the teacher's labels (how much of
  Kumo's accuracy an mboostrs model of that form reproduces).

The tables and splits are those of benches/bench_kumo_lead.py. Kumo jobs run in
the Kumo environment, the others in the repository venv:

    K=~/.cache/mboostrs-venvs/kumo/bin/python
    $K benches/bench_kumo_teacher.py --part kumo
    .venv/bin/python benches/bench_kumo_teacher.py --part local
    .venv/bin/python benches/bench_kumo_teacher.py --assemble
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_kumo_lead import SEEDS, TASKS, split  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "benches/.cache/kumo_teacher"
OUT = ROOT / "docs/book/benchmarks/bench_kumo_teacher.json"
FOLDS = 5


_MODEL = []


def _kumo(train, test, predictors, seed, estimators):
    """Kumo's predictive mean for the rows of `test` with `train` as context.
    Torch's thread pools can be set once per process and the model is loaded
    once, so both happen on the first call."""
    import pandas as pd
    import sdm
    import torch

    if not _MODEL:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _MODEL.append(sdm.models.KumoTabular(task="regression", size="small", device="cpu"))

    def table(df):
        return sdm.TableTensor.from_pandas(
            pd.DataFrame(df.select(predictors).to_numpy(), columns=predictors),
            stypes={c: "numerical" for c in predictors}, device="cpu")

    target = sdm.TableTensor.from_pandas(
        pd.DataFrame({"target": train["y"].to_numpy()}), stypes={"target": "numerical"}, device="cpu")
    with torch.inference_mode():
        out = _MODEL[0](x_context=table(train), y_context=target, x_query=table(test),
                        num_estimators=estimators, estimator_batch_size=1,
                        generator=torch.Generator(device="cpu").manual_seed(seed))
    return out.numerical.mean(dim=-1).cpu().numpy().ravel()


def teacher_labels(tid, seed):
    """Kumo's cross-fitted predictions of the training rows and its predictions
    of the test rows, as plain lists."""
    train, test = split(tid, seed)
    predictors = [c for c in train.columns if c != "y"]
    order = np.random.default_rng(seed + 2).permutation(train.height)
    fold = np.empty(train.height, dtype=np.int64)
    fold[order] = np.arange(train.height) % FOLDS
    crossfit = np.empty(train.height)
    for k in range(FOLDS):
        inside, outside = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        crossfit[outside] = _kumo(train[inside.tolist()], train[outside.tolist()], predictors, seed, 8)
    return {"train": crossfit.tolist(), "test": _kumo(train, test, predictors, seed, 8).tolist()}


def _fit_formula(formula, family, data, seed):
    import mboostrs as mb

    tuned = mb.tune_mstop(formula, data, family=family, seed=seed)
    return tuned.model, int(tuned.mstop)


def student(tid, seed):
    """The four forecasts' test mean squared errors for one split."""
    import mboostrs as mb
    import polars as pl

    train, test = split(tid, seed)
    labels = json.loads((CACHE / "labels" / f"{tid}__{seed}.json").read_text())
    taught = train.with_columns(pl.Series("y", labels["train"]))
    y = test["y"].to_numpy().astype(float)

    def mse(pred):
        return float(np.mean((np.asarray(pred, dtype=float).ravel() - y) ** 2))

    def predict(fit):
        pred = fit.predict(test, type="response")
        return fit.model.predict(test, type="mean") if isinstance(pred, dict) else pred

    start = time.perf_counter()
    own = mb.fit(train, "y", seed=seed)
    teacher = mb.fit(taught, "y", seed=seed)
    final = teacher.to_dict()["final"]
    family = getattr(mb.families, final["family"])() if hasattr(mb.families, final["family"]) else None
    refit, refit_mstop = _fit_formula(final["formula"], family, train, seed)
    distilled, distilled_mstop = _fit_formula(final["formula"], family, taught, seed)
    return {
        "task": tid, "dataset": TASKS[tid], "seed": seed, "n_train": train.height,
        "mb.fit formula": own.to_dict()["final"]["formula"],
        "teacher formula": final["formula"], "teacher family": final["family"],
        "refit mstop": refit_mstop, "distilled mstop": distilled_mstop,
        "teacher label mse on train": float(np.mean((np.asarray(labels["train"]) -
                                                     train["y"].to_numpy()) ** 2)),
        "loss": {"kumo": mse(labels["test"]), "mb.fit": mse(predict(own)),
                 "teacher spec": mse(refit.predict(test, type="response")),
                 "distilled": mse(distilled.predict(test, type="response"))},
        "seconds": time.perf_counter() - start,
    }


def run_job(spec):
    part, tid, seed = spec
    if part == "kumo":
        labels = teacher_labels(tid, int(seed))
        path = CACHE / "labels" / f"{tid}__{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(labels))
        return {"task": tid, "seed": int(seed), "n_train": len(labels["train"])}
    return student(tid, int(seed))


def run_part(part, workers):
    from _jobs import run_jobs

    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "RAYON_NUM_THREADS": "1"}
    specs = [(part, tid, seed) for tid in TASKS for seed in SEEDS]
    rows = run_jobs("bench_kumo_teacher", specs, CACHE / part, workers=workers, timeout=7200,
                    env=env, uses_mboostrs=lambda s: s[0] == "local")
    packages = ("structured-data-models", "torch") if part == "kumo" else ("scikit-learn",)
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "polars", *packages)}
    (CACHE / f"part_{part}.json").write_text(json.dumps(
        {"versions": versions, "python": sys.version.split()[0], "results": rows}, indent=1) + "\n")
    failed = [r for r in rows if r.get("_status") != "success"]
    print(f"{part}: {len(rows) - len(failed)} of {len(rows)} jobs succeeded")
    return not failed


def assemble():
    from _jobs import provenance

    parts = {p: json.loads((CACHE / f"part_{p}.json").read_text()) for p in ("kumo", "local")}
    if any(r.get("_status") != "success" for p in parts.values() for r in p["results"]):
        raise RuntimeError("a job failed; rerun its part before assembling")
    protocol = {"tasks": TASKS, "seeds": list(SEEDS), "teacher_folds": FOLDS,
                "split": "as benches/bench_kumo_lead.py", "loss": "test mean squared error",
                "kumo": "small, revision v1.0.1, CPU, 8 estimators, mean of 999 quantiles",
                "spec search": "mb.fit(train with the teacher's labels as y, 'y', seed=seed)",
                "refit": "mb.tune_mstop(teacher formula, data, family, seed=seed).model"}
    versions = {**parts["local"]["versions"],
                **{f"kumo env {k}": v for k, v in parts["kumo"]["versions"].items()}}
    document = {"provenance": provenance(protocol=protocol, repeats={"seeds": len(SEEDS)},
                                         uncertainty="per-split losses", versions=versions),
                "protocol": protocol, "results": parts["local"]["results"]}
    OUT.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(document['results'])} splits")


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
