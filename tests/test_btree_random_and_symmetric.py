"""`btree(subsample=, random_strength=, random_seed=, grow=)`.

Row subsampling grows each step's tree on a random fraction of the rows
(stochastic gradient boosting); `random_strength` multiplies each candidate
split's gain by `exp(random_strength * z)`; `grow="symmetric"` splits every
node of a level at the same column and cut (an oblivious tree, CatBoost's
default). Each random option is reproducible from `random_seed`.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs.learners import Btree


def _data(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 4))
    y = np.sin(X[:, 0]) * X[:, 1] + (X[:, 2] > 0.5) + 0.3 * rng.normal(size=n)
    return pl.DataFrame({f"x{j}": X[:, j] for j in range(4)}).with_columns(pl.Series("y", y))


COLS = "x0, x1, x2, x3"
BASE = f"btree({COLS}, maxdepth=4, minbucket=5, selection='sse', split_method='histogram', lambda_leaf=1"
# The plain greedy CART tree, which the random and symmetric options modify.
CART = ", subsample=1, random_strength=0, grow='depthwise'"


def _fit(extra, df, mstop=120):
    return mb.gamboost(f"y ~ {BASE}{extra})", data=df, control=mb.boost_control(mstop, 0.1))


def _pred(model, df):
    return np.asarray(model.predict(newdata=df)).ravel()


def test_formula_arguments_reach_the_learner():
    m = _fit(", subsample=0.7, random_strength=0.5, random_seed=3, grow='symmetric'", _data(300))
    (learner,) = [lr for lr in m._learners_spec if isinstance(lr, Btree)]
    assert learner.subsample == 0.7
    assert learner.random_strength == 0.5
    assert learner.random_seed == 3
    assert learner.grow == "symmetric"


def test_off_settings_ignore_the_seed():
    df = _data(600)
    a = _pred(_fit(CART + ", random_seed=1", df), df)
    b = _pred(_fit(CART + ", random_seed=9", df), df)
    np.testing.assert_array_equal(a, b)


def test_defaults_are_the_measured_configuration():
    learner = Btree(["a"])
    assert (learner.maxdepth, learner.minbucket, learner.lambda_leaf) == (6, 5, 3.0)
    assert (learner.selection, learner.split_method) == ("sse", "histogram")
    assert (learner.grow, learner.subsample, learner.random_strength) == ("symmetric", 0.8, 0.5)
    mboost = Btree(["a"], **Btree.MBOOST_DEFAULTS)
    assert (mboost.maxdepth, mboost.selection, mboost.grow) == (1, "ctree", "depthwise")


@pytest.mark.parametrize(
    "option",
    [
        ", subsample=0.6, random_strength=0, grow='depthwise'",
        ", subsample=1, random_strength=1.0, grow='depthwise'",
        ", subsample=1, random_strength=0, grow='symmetric'",
    ],
)
def test_each_option_changes_the_fit_and_is_reproducible(option):
    df = _data(600)
    plain = _pred(_fit(CART, df), df)
    a = _pred(_fit(option + ", random_seed=5", df), df)
    b = _pred(_fit(option + ", random_seed=5", df), df)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, plain)
    assert np.all(np.isfinite(a))


@pytest.mark.parametrize("extra", [", subsample=0.6", ", random_strength=1.0"])
def test_a_different_seed_gives_a_different_random_fit(extra):
    df = _data(600)
    a = _pred(_fit(", grow='depthwise'" + extra + ", random_seed=1", df), df)
    b = _pred(_fit(", grow='depthwise'" + extra + ", random_seed=2", df), df)
    assert not np.array_equal(a, b)


def test_symmetric_tree_learns_the_signal_out_of_sample():
    df = _data(2000, seed=1)
    tr, te = df[:1500], df[1500:]
    m = _fit(", grow='symmetric'", tr, mstop=400)
    resid = te["y"].to_numpy() - _pred(m, te)
    assert np.mean(resid**2) < 0.5 * np.var(te["y"].to_numpy())


def test_an_explicit_rule_a_symmetric_tree_cannot_honour_selects_depthwise():
    assert Btree(["a", "b"], selection="ctree").grow == "depthwise"
    assert Btree(["a", "b"], split_method="exact").grow == "depthwise"


def test_explicit_symmetric_refuses_rules_it_cannot_honour():
    with pytest.raises(ValueError, match="grow='depthwise'"):
        Btree(["a", "b"], grow="symmetric", selection="ctree")
    with pytest.raises(ValueError, match="grow='depthwise'"):
        Btree(["a", "b"], grow="symmetric", split_method="exact")


def test_presets():
    classic = Btree(["a"], preset="classic")
    assert (classic.maxdepth, classic.selection, classic.split_method, classic.grow) == (1, "sse", "exact", "depthwise")
    assert (classic.subsample, classic.random_strength, classic.lambda_leaf) == (1.0, 0.0, 0.0)
    assert Btree(["a"], preset="mboost").selection == "ctree"
    assert Btree(["a", "b"], preset="classic", maxdepth=3).maxdepth == 3
    with pytest.raises(ValueError, match="preset"):
        Btree(["a"], preset="catboost")


def test_subsampled_tree_reports_no_hat_based_aic():
    df = _data(300)
    m = _fit(", subsample=0.5, random_seed=1, grow='depthwise'", df, mstop=30)
    with pytest.raises(NotImplementedError):
        m.aic()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"subsample": 0.0},
        {"subsample": 1.5},
        {"random_strength": -1.0},
        {"random_seed": -1},
        {"grow": "levelwise"},
    ],
)
def test_invalid_arguments_are_refused(kwargs):
    with pytest.raises(ValueError):
        Btree(["a"], **kwargs)


def test_repr_round_trips_through_eq():
    learner = Btree(["a", "b"], subsample=0.7, random_strength=0.2, random_seed=4, grow="depthwise")
    text = repr(learner)
    for token in ("subsample=0.7", "random_strength=0.2", "random_seed=4", "grow='depthwise'"):
        assert token in text
    assert "maxdepth" not in repr(Btree(["a"]))
    assert learner == Btree(["a", "b"], subsample=0.7, random_strength=0.2, random_seed=4, grow="depthwise")


def test_symmetric_tree_routes_an_unseen_level_to_the_heavier_side():
    """As in a depthwise tree, a level the fit never saw follows the child
    that held more training weight at each node."""
    rng = np.random.default_rng(3)
    n = 1500
    g = rng.choice(["a", "b", "c", "d", "e"], n, p=[0.1, 0.25, 0.1, 0.3, 0.25])
    y = np.where(np.isin(g, ["a", "c"]), 2.0, -1.0) + rng.normal(0, 0.2, n)
    model = mb.gamboost("y ~ btree(g, maxdepth=1, subsample=1, random_strength=0)",
                        data={"g": g, "y": y}, control=mb.boost_control(100, 0.3))
    pred = np.asarray(model.predict(newdata={"g": np.array(["a", "b", "z"])},
                                    unseen_levels="zero_effect"))
    assert pred[0] > 1.5 and pred[1] < -0.5
    # b, d and e hold 80% of the rows: the unseen label goes with them.
    assert pred[2] < -0.5
