"""`Fit.predict` returns response-scale predictions for every family.

A fit that chooses (or is given) a family with a non-identity link, such as
GammaReg (log link) or Binomial (logit link), must predict the mean of the
response, not the linear predictor; `type="link"` still gives the latter.
"""
import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=400)
    return pl.DataFrame({
        "x": x,
        "y_pos": np.exp(0.5 + x) * rng.gamma(5, 1 / 5, size=400),
        "y_bin": (rng.uniform(size=400) < x).astype(int),
    })


def test_gamma_fit_predicts_the_mean_not_its_log(frame):
    data = frame.select("x", pl.col("y_pos").alias("y"))
    fit = mb.fit(data, "y", family=mb.GammaReg(), seed=0)
    response = np.asarray(fit.predict(data)).ravel()
    link = np.asarray(fit.predict(data, type="link")).ravel()
    np.testing.assert_allclose(np.exp(link), response, rtol=1e-10)
    assert abs(response.mean() - data["y"].mean()) < 0.1 * data["y"].mean()


def test_binomial_fit_predicts_probabilities(frame):
    data = frame.select("x", pl.col("y_bin").alias("y"))
    fit = mb.fit(data, "y", family=mb.Binomial(), seed=0)
    p = np.asarray(fit.predict(data)).ravel()
    assert p.min() >= 0.0 and p.max() <= 1.0
    link = np.asarray(fit.predict(data, type="link")).ravel()
    assert link.min() < 0.0 or link.max() > 1.0
