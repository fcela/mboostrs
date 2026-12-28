"""The pairs stage of autofit: products of two columns, and missing values."""
import contextlib
import importlib

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def test_the_pairs_stage_fits_a_product():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 1500))
    data = pl.DataFrame({"a": a, "b": b, "c": c, "y": a * b + c + 0.5 * rng.normal(size=1500)})
    model = mb.autofit(data, "y", surrogate="none")
    pairs = next(stage for stage in model.stages if stage.spec.name == "pairs")
    assert pairs.status == "kept"
    assert pairs.cv_risk < 0.4  # the noise variance is 0.25; 1.17 without the product


def test_a_pair_term_from_a_specification_is_not_centered():
    uncenter = importlib.import_module("mboostrs.staged")._uncenter_tensors
    rhs = "bbs(a, knots=8, center=TRUE) %X% bbs(b, knots=8, center=TRUE) + bbs(c, center=TRUE)"
    assert uncenter(rhs) == "bbs(a, knots=8) %X% bbs(b, knots=8) + bbs(c, center=TRUE)"


@pytest.mark.parametrize("policy", ["clip", "warn"])
def test_clipping_keeps_the_imputed_values_of_a_factor_by_smooth(policy):
    rng = np.random.default_rng(1)
    n = 600
    data = pl.DataFrame({"x": rng.normal(size=n), "a": rng.normal(size=n), "b": rng.normal(size=n),
                         "g": rng.choice(["p", "q", "r"], n), "y": rng.normal(size=n)})
    data = data.with_columns(x=pl.when(pl.int_range(n) % 11 == 0).then(None).otherwise("x"))
    model = mb.gamboost("y ~ bbs(x, by=g, df=6) + bbs(a, knots=5) %X% bbs(b, knots=5)", data,
                        na_action="impute", control=mb.boost_control(20))
    median = data["x"].median()
    new = data.head(3).with_columns(x=pl.Series([9.0, None, 0.1]))
    filled = new.with_columns(pl.col("x").fill_null(median))
    with pytest.warns(Warning) if policy == "warn" else contextlib.nullcontext():
        got = np.asarray(model.predict(new, extrapolation=policy))
    assert np.isfinite(got).all()
    if policy == "clip":
        np.testing.assert_allclose(got[[0, 2]], np.asarray(
            model.predict(filled, extrapolation="clip"))[[0, 2]])
