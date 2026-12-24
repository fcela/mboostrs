"""Trees in the scale parameter overfit silently when mstop is large (issue #280)."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

MESSAGE = "the fitted sigma of some training rows"


def _data(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    mu = np.where(x[:, 0] > 0, 1.0, -1.0)
    sd = np.exp(-0.25 + 0.28 * np.minimum(np.abs(x[:, 2]), 2))
    return pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2],
                         "y": mu + sd * rng.standard_normal(n)})


def _loss(model, data):
    p = model.predict(data, type="response")
    return float(np.mean(np.log(p["sigma"])
                         + (data["y"].to_numpy() - p["mu"]) ** 2 / (2 * p["sigma"] ** 2)))


def _fit(data, mstop, sigma="btree(x1, x2, x3, maxdepth=2)"):
    return mb.gamboostLSS(
        {"mu": "y ~ btree(x1, x2, x3, maxdepth=3)", "sigma": f"~ {sigma}"},
        data, family=mb.GaussianLSS(), control=mb.boost_control(mstop, 0.1))


def test_a_long_fit_warns_and_its_advice_works():
    train, test = _data(7, 600), _data(8, 4000)
    with pytest.warns(RuntimeWarning, match=MESSAGE):
        long = _fit(train, 500)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=MESSAGE)
        tuned = long.update(mstop=long.cvrisk().optimal_mstop)
    assert _loss(tuned, test) < _loss(long, test) - 0.5


@pytest.mark.parametrize("mstop, sigma", [(30, "btree(x1, x2, x3, maxdepth=2)"),
                                          (500, "bbs(x3)")])
def test_short_fits_and_scales_without_trees_do_not_warn(mstop, sigma):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=MESSAGE)
        _fit(_data(7, 600), mstop, sigma)
