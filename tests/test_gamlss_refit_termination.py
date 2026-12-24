"""gamlss_refit stops in bounded time when the penalized likelihood degenerates.

The data imitate a designed experiment: covariates on coarse grids, a
response that is a smooth function of them plus small logistic noise. The
LogisticLSS mean uses three centred tensor products and a by-factor smooth
over the same variables, enough flexibility to interpolate some rows. At small
smoothing parameters the scale's linear predictor at those rows then falls
toward minus infinity, and the penalized likelihood has no regular maximum.
Before the fix every REML criterion evaluation ran the inner Newton iteration
to its 200-iteration limit there, and the refit ran for more than 40 minutes;
with the fix it converges after about 450 inner iterations (50 seconds on a
loaded laptop).
"""

import time
import warnings

import numpy as np
import polars as pl

import mboostrs as mb

TENSOR = "bbs({a}, knots=10, knot_placement='quantile', center=TRUE) %X% " \
         "bbs({b}, knots=10, knot_placement='quantile', center=TRUE)"


def _data(n=600, seed=1, noise=0.3):
    rng = np.random.default_rng(seed)
    x0 = rng.choice(np.linspace(5.3, 9.9, 21), n)
    x1 = rng.choice(np.linspace(0.0, 22.0, 27), n)
    f2 = rng.integers(0, 6, n)
    f3 = rng.integers(0, 4, n)
    x4 = -7.0 + 0.15 * x1 - 0.4 * f2 + rng.normal(0, 0.3, n)
    s1 = np.sin(x0) + 0.05 * x1 + 0.2 * f3
    mu = (120 + 4 * s1 + 2 * np.sin(x0 + x4) + 0.3 * (f2 + 1) * np.cos(x0)
          + 0.1 * x1 * x4 / 7)
    y = mu + noise * rng.logistic(0, 1, n) * np.exp(-0.5 + 0.02 * x1)
    return pl.DataFrame({
        "y": y, "x0": x0, "x1": x1, "x4": x4, "s1": s1,
        "f2": pl.Series(f2.astype(str)).cast(pl.Categorical),
        "f3": pl.Series(f3.astype(str)).cast(pl.Categorical),
    })


def test_gamlss_refit_of_overlapping_tensors_and_by_smooths_terminates():
    data = _data()
    mean = " + ".join([
        "bbs(s1, knot_placement='quantile', knots=20)",
        TENSOR.format(a="x0", b="x4"),
        TENSOR.format(a="x0", b="x1"),
        TENSOR.format(a="x4", b="x1"),
        "bbs(x0, by=f2, df=12)",
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mb.gamboostLSS({"mu": "y ~ " + mean, "sigma": "y ~ bbs(x1, by=f3, df=8)"},
                             data, families=mb.LogisticLSS(), mstop=500,
                             method="noncyclic")
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        refit = mb.gamlss_refit(fit, which="all")
    seconds = time.perf_counter() - started
    conv = refit.convergence
    # The work is bounded whatever the machine: before the fix a single
    # criterion evaluation could take 200 inner iterations, and the refit
    # took tens of thousands of them. The wall-clock bound is loose, for
    # slow or busy machines. A search that stops short is repeated from heavier
    # smoothing, which adds its iterations to the count.
    assert conv["inner_iterations"] < 4000, conv
    assert seconds < 600, (seconds, conv)
    assert np.isfinite(refit.reml_score)
    pred = refit.predict(data)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in pred.values())
    # A refit that did not converge says so.
    if not conv["converged"]:
        assert any("gamlss_refit's smoothing-parameter iteration did not converge"
                   in str(w.message) for w in caught), conv
