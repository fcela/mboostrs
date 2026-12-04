"""mb.fit (automated specification) on the same splits, scored by CRPS.

    python benches/kumo_distill/mbfit_crps.py TASK_ID   -> results/mbfit_<tid>__5000.json

mb.fit returns a point model (the mean of the family it chose). Three
predictive distributions are scored, all calibrated on the residuals of
mb.fit refitted on 80% of the training rows and scored on the other 20%:
  normal     the prediction plus a normal with the hold-out residual sd;
  empirical  the prediction plus the 99 quantiles of the hold-out residuals
             (no shape assumed);
  family     the family mb.fit chose: Gamma with shape fitted to the hold-out
             ratios y / prediction for GammaReg, otherwise the normal above.
"""
import json
import sys
import time

import numpy as np
from scipy import stats

from common import P, RESULTS, crps_quantiles, split

import mboostrs as mb


def predict(fit, frame):
    return np.asarray(fit.predict(frame)).ravel()


def main(tid):
    train, test = split(tid, 5000)
    y, yt = train["y"].to_numpy(), test["y"].to_numpy()
    t0 = time.perf_counter()
    hold = np.random.default_rng(11).random(train.height) < 0.2
    part = mb.fit(train.filter(~hold), "y", seed=0)
    ph = predict(part, train.filter(hold))
    r = y[hold] - ph
    sd = float(np.std(r))
    full = mb.fit(train, "y", seed=0)
    mu = predict(full, test)
    family = type(full.model.family).__name__
    Qn = mu[:, None] + sd * stats.norm.ppf(P)[None, :]
    Qe = mu[:, None] + np.quantile(r, P)[None, :]
    if family == "GammaReg" and np.all(ph > 0):
        shape = float(stats.gamma.fit(y[hold] / ph, floc=0)[0])
        Qf = mu[:, None] * stats.gamma.ppf(P, shape, scale=1 / shape)[None, :]
    else:
        Qf = Qn
    res = {"task": tid, "family": family, "crps_test": crps_quantiles(Qn, yt),
           "crps_test_empirical": crps_quantiles(Qe, yt), "crps_test_family": crps_quantiles(Qf, yt), "rmse_test": float(np.sqrt(np.mean((mu - yt) ** 2))),
           "sd": sd, "spec": str(getattr(full.model, "formula", repr(full.model)))[:3000],
           "seconds": round(time.perf_counter() - t0, 1)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"mbfit_{tid}__5000.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("task", "family", "crps_test", "crps_test_empirical", "crps_test_family", "rmse_test")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
