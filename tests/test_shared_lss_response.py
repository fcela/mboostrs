"""Per-parameter formulas may name the response once (issue #284)."""

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._names import share_response


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    return pl.DataFrame({"x": x, "y": 1 + np.tanh(x) + 0.5 * rng.normal(size=200)})


SHORT = {"mu": "y ~ bols(x)", "sigma": "~ bols(x)"}
FULL = {"mu": "y ~ bols(x)", "sigma": "y ~ bols(x)"}


def _linear(formulas):
    return {k: f.replace("bols(x)", "x") for k, f in formulas.items()}


def _predict(model, data):
    return model.predict(data, type="response")


@pytest.mark.parametrize("fit", [
    lambda f, d: mb.gamlss(f, d, family=mb.GaussianLSS()),
    lambda f, d: mb.gamboostLSS(f, d, family=mb.GaussianLSS()),
    lambda f, d: mb.glmboostLSS(_linear(f), d, family=mb.GaussianLSS()),
])
def test_a_response_named_once_gives_the_same_fit(fit, data):
    short, full = _predict(fit(SHORT, data), data), _predict(fit(FULL, data), data)
    for name in ("mu", "sigma"):
        np.testing.assert_array_equal(short[name], full[name])


def test_cross_validation_accepts_it(data):
    control = mb.boost_control(10, 0.1)
    for run, change in ((mb.cvrisk_gamboostLSS, dict), (mb.cvrisk_glmboostLSS, _linear)):
        short, full = (run(change(f), data, family=mb.GaussianLSS(), control=control,
                           folds=mb.cv_weights(data.height, "kfold", 3))
                       for f in (SHORT, FULL))
        assert str(short) == str(full)


def test_the_response_may_be_named_by_any_parameter():
    assert share_response({"mu": "~ x", "sigma": "Surv(t, d) ~ z"}) == {
        "mu": "Surv(t, d) ~ x", "sigma": "Surv(t, d) ~ z"}


def test_two_responses_and_none_are_still_refused(data):
    with pytest.raises(ValueError, match="same response"):
        mb.gamlss({"mu": "y ~ bols(x)", "sigma": "x ~ bols(x)"}, data, family=mb.GaussianLSS())
    with pytest.raises(ValueError, match="no formula names a response"):
        mb.gamlss({"mu": "~ bols(x)", "sigma": "~ bols(x)"}, data, family=mb.GaussianLSS())
