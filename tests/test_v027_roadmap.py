"""Unit and integration tests for v0.2.7 roadmap features."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

import mboostrs as mb


def test_quantile_boost_residual_tree_and_fit_uncertainty_quantile():
    """residual_tree=True captures interactions and mb.fit(uncertainty='quantile') attaches intervals."""
    rng = np.random.default_rng(42)
    n = 600
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    y = x1 * x2 + (0.25 + 0.35 * np.abs(x1)) * rng.standard_normal(n)
    df = pl.DataFrame({"x1": x1, "x2": x2, "y": y})
    tr, te = df[:450], df[450:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mq_add = mb.quantile_boost("y ~ bbs(x1) + bbs(x2)", tr, quantiles=(0.1, 0.5, 0.9), max_mstop=120, seed=0)
        mq_tree = mb.quantile_boost(
            "y ~ bbs(x1) + bbs(x2)", tr, quantiles=(0.1, 0.5, 0.9),
            max_mstop=120, residual_tree=True, tree_depth=4, seed=0,
        )
        obs = te["y"].to_numpy()
        mae_add = float(np.mean(np.abs(obs - np.asarray(mq_add.predict(te).predictions, float)[:, 1])))
        mae_tree = float(np.mean(np.abs(obs - np.asarray(mq_tree.predict(te).predictions, float)[:, 1])))
        assert mae_tree < mae_add

        fit = mb.fit(tr, "y", budget="quick", uncertainty="quantile", seed=0)
        assert fit.quantile_model is not None
        assert fit.trail.uncertainty["method"] == "quantile"
        iv = fit.predict_interval(te, level=0.90)
        assert np.all(np.asarray(iv["lower"]) <= np.asarray(iv["upper"]))


def test_gam_refit_simultaneous_whole_curve_bands():
    """Simultaneous Bayesian bands are wider than pointwise bands and deterministic."""
    rng = np.random.default_rng(7)
    n = 600
    x = rng.uniform(-2.0, 2.0, n)
    y = np.sin(2.0 * x) + rng.normal(0.0, 0.4, n)
    df = pl.DataFrame({"x": x, "y": y})
    m = mb.gamboost("y ~ bbs(x)", data=df, control=mb.boost_control(100, 0.1))
    ref = mb.gam_refit(m)
    grid = pl.DataFrame({"x": np.linspace(-2.0, 2.0, 80)})

    pw = ref.effects(grid, level=0.90, simultaneous=False)["bbs(x)"]
    sim1 = ref.effects(grid, level=0.90, simultaneous=True, n_sim=1500, seed=123)["bbs(x)"]
    sim2 = ref.effects(grid, level=0.90, simultaneous=True, n_sim=1500, seed=123)["bbs(x)"]

    np.testing.assert_allclose(sim1[1], sim2[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim1[2], sim2[2], rtol=0, atol=1e-12)
    assert np.all(sim1[1] < pw[1])
    assert np.all(sim1[2] > pw[2])
