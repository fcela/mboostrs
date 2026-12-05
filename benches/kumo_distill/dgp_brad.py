"""Kumo's `discover_dgp_spec` specification, fitted by mboostrs with and without
an ARD-weighted radial surface (`brad`).

    python benches/kumo_distill/dgp_brad.py <task id>

Kumo (onceover_kumo >= 0.1.3, run locally) reads the training split and
returns a specification: per-feature learners and transforms, ranked pairwise
interactions, and per-feature ARD relevance weights. Three formulas are fitted
with a Gaussian gamboost, nu = 0.1, step count from 5-fold `tune_mstop` (at most 20,000):

  spec        spec.to_mboostrs_formula(include_interactions=True)
  spec+brad   the same plus one brad over up to ten numeric features, scaled,
              density centres, weighted by spec.ard_weights
  spec+brad0  the same brad without the ARD weights

Scoring matches mbfit_crps.py: test RMSE, and test CRPS of the prediction plus
the 99 quantiles of residuals on a 20% hold-out of the training rows (the
hold-out model uses the step count tuned on all training rows).
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
from common import P, RESULTS, crps_quantiles, split

import mboostrs as mb


def fit_score(formula, train, test, hold, env):
    t0 = time.perf_counter()
    tuned = mb.tune_mstop(formula, train, folds=5, nu=0.1, seed=0, max_mstop=20000,
                          extrapolation="allow", env=env)
    m = int(tuned.mstop)
    ctrl = mb.boost_control(mstop=m, nu=0.1)
    full = mb.gamboost(formula, train, control=ctrl, env=env)
    part = mb.gamboost(formula, train.filter(~hold), control=ctrl, env=env)
    y, yt = train["y"].to_numpy(), test["y"].to_numpy()
    r = y[hold] - np.asarray(part.predict(train.filter(hold), extrapolation="allow")).ravel()
    mu = np.asarray(full.predict(test, extrapolation="allow")).ravel()
    Q = mu[:, None] + np.quantile(r, P)[None, :]
    return {"mstop": m, "at_boundary": bool(getattr(tuned, "at_boundary", False)),
            "rmse_test": float(np.sqrt(np.mean((mu - yt) ** 2))),
            "crps_test": crps_quantiles(Q, yt), "seconds": round(time.perf_counter() - t0, 1)}


def main(tid):
    from onceover_kumo import KumoModel

    train, test = split(tid, 5000)
    t0 = time.perf_counter()
    spec = KumoModel().discover_dgp_spec(train, target="y", seed=0)
    spec_seconds = round(time.perf_counter() - t0, 1)
    tr = spec.apply_transforms(train, include_indices=False)
    te = spec.apply_transforms(test, include_indices=False)
    hold = np.random.default_rng(11).random(train.height) < 0.2
    # spec.ard_weights is keyed by the original feature name; the formula reads
    # log_<name> for a log-transformed feature, and brad uses weight 1.0 for a
    # name it does not find, so register each weight under both names.
    ard = dict(spec.ard_weights)
    env = {"ard": {**ard, **{f"log_{k}": v for k, v in ard.items()}}}
    formulas = {
        "spec": spec.to_mboostrs_formula(include_interactions=True),
        "spec+brad": spec.to_mboostrs_formula(include_interactions=True, include_radial=True,
                                              radial_weights="ard"),
        "spec+brad0": spec.to_mboostrs_formula(include_interactions=True, include_radial=True),
    }
    res = {"task": tid, "spec_seconds": spec_seconds, "ard_weights": ard,
           "fidelity": spec.fidelity, "distribution": spec.distribution,
           "dropped": spec.dropped_features, "formulas": formulas, "fits": {}}
    print(f"{tid}: spec in {spec_seconds}s; fidelity {spec.fidelity}", flush=True)
    for name, formula in formulas.items():
        if name != "spec" and formula == formulas["spec"]:
            res["fits"][name] = {"skipped": "no radial term (fewer than two numeric features)"}
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res["fits"][name] = fit_score(formula, tr, te, hold, env)
            except Exception as exc:  # report and continue with the next variant
                res["fits"][name] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        print(f"{tid} {name}: {res['fits'][name]}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"dgp_brad_{tid}__5000.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
