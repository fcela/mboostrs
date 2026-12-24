"""`fit.oof_predictions` without the call must not become a scalar (issue #300)."""

import pickle

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def fit():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 2))
    y = rng.poisson(np.exp(0.5 + 0.5 * x[:, 0]))
    return mb.autofit(pl.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1]}), "y")


def test_calling_it_gives_one_prediction_per_row(fit):
    assert fit.oof_predictions().shape == (200,)
    assert fit.oof_predictions(type="link").shape == (200,)


@pytest.mark.parametrize("use", [np.asarray, len, list, lambda v: v[0]])
def test_using_the_method_as_an_array_says_to_call_it(fit, use):
    with pytest.raises(TypeError, match=r"call it: oof_predictions\(\)"):
        use(fit.oof_predictions)


def test_it_still_looks_like_a_method(fit):
    assert callable(fit.oof_predictions)
    assert "Out-of-fold" in fit.oof_predictions.__doc__
    assert "Out-of-fold" in type(fit).oof_predictions.__doc__
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(fit)).oof_predictions(), fit.oof_predictions())
