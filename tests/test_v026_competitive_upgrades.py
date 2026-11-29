"""Regression and integration tests for v0.2.6 competitive-gap upgrades."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

import mboostrs as mb


def test_global_bins_skips_high_cardinality_brandom_without_error():
    """Model-level bins=256 must not crash when brandom has >256 factor levels."""
    rng = np.random.default_rng(7)
    n = 1_200
    levels = np.array([f"lvl_{i % 350}" for i in range(n)])
    x = rng.standard_normal(n)
    y = ((x > 0).astype(float) + rng.normal(0, 0.3, n) > 0.5).astype(float)
    df = pl.DataFrame({"g": levels, "x": x, "y": y})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mb.gamboost(
            "y ~ bbs(x) + brandom(g, df=4)",
            data=df,
            family=mb.Binomial(),
            control=mb.boost_control(30, 0.1),
            bins=256,
        )
        t = mb.tune_mstop(
            "y ~ brandom(g, df=4)",
            data=df,
            family=mb.Binomial(),
            folds=3,
            max_mstop=40,
            nu=0.1,
            bins=256,
        )
    assert len(m.selected) == 30
    assert t.mstop >= 1


def test_btree_newton_leaf_improves_binary_logloss_and_supports_poisson_gamma():
    """newton_leaf=True accelerates Binomial/Poisson/GammaReg btree convergence."""
    rng = np.random.default_rng(11)
    n = 1_200
    X = rng.standard_normal((n, 6))
    eta = 3.0 * (X[:, 0] * X[:, 1]) + 1.5 * X[:, 2]
    y_bin = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
    df = pl.DataFrame({f"x{j}": X[:, j] for j in range(6)}).with_columns(pl.Series("y", y_bin))
    tr, te = df[:900], df[900:]
    cols = ", ".join(f"x{j}" for j in range(6))

    m_fo = mb.gamboost(
        f"y ~ btree({cols}, maxdepth=4, split_method=histogram, lambda_leaf=1.0, newton_leaf=False)",
        data=tr, family=mb.Binomial(), control=mb.boost_control(60, 0.1),
    )
    m_nw = mb.gamboost(
        f"y ~ btree({cols}, maxdepth=4, split_method=histogram, lambda_leaf=1.0, newton_leaf=True)",
        data=tr, family=mb.Binomial(), control=mb.boost_control(60, 0.1),
    )
    y_te = te["y"].to_numpy()
    p_fo = np.clip(np.asarray(m_fo.predict(te, type="response"), float).ravel(), 1e-7, 1 - 1e-7)
    p_nw = np.clip(np.asarray(m_nw.predict(te, type="response"), float).ravel(), 1e-7, 1 - 1e-7)
    ll_fo = float(-np.mean(y_te * np.log(p_fo) + (1 - y_te) * np.log(1 - p_fo)))
    ll_nw = float(-np.mean(y_te * np.log(p_nw) + (1 - y_te) * np.log(1 - p_nw)))
    assert ll_nw < ll_fo

    # Poisson and GammaReg also run cleanly with newton_leaf=True
    y_pois = rng.poisson(np.exp(0.4 * X[:, 0] + 0.3 * X[:, 1])).astype(float)
    df_p = pl.DataFrame({f"x{j}": X[:, j] for j in range(4)}).with_columns(pl.Series("y", y_pois))
    mp = mb.gamboost(
        "y ~ btree(x0, x1, x2, x3, maxdepth=3, lambda_leaf=2.0, newton_leaf=True)",
        data=df_p, family=mb.Poisson(), control=mb.boost_control(20, 0.1),
    )
    assert np.all(np.isfinite(np.asarray(mp.predict(type="response"), float)))

    y_gam = rng.gamma(shape=4.0, scale=np.exp(0.3 * X[:, 0]) / 4.0)
    df_g = pl.DataFrame({f"x{j}": X[:, j] for j in range(4)}).with_columns(pl.Series("y", y_gam))
    mg = mb.gamboost(
        "y ~ btree(x0, x1, x2, x3, maxdepth=3, lambda_leaf=2.0, newton_leaf=True)",
        data=df_g, family=mb.GammaReg(), control=mb.boost_control(20, 0.1),
    )
    assert np.all(np.isfinite(np.asarray(mg.predict(type="response"), float)))


def test_gam_refit_accepts_binned_and_quantile_knot_bbs_models():
    """gam_refit should work seamlessly on models fitted with bins= or knot_placement=."""
    rng = np.random.default_rng(19)
    n = 600
    x = rng.standard_normal(n)
    z = rng.uniform(-2, 2, n)
    y = np.sin(x) + 0.5 * z ** 2 + rng.normal(0, 0.4, n)
    df = pl.DataFrame({"x": x, "z": z, "y": y})

    m = mb.gamboost(
        "y ~ bbs(x, bins=128, knot_placement='quantile') + bbs(z, bins=128)",
        data=df, control=mb.boost_control(80, 0.1),
    )
    ref = mb.gam_refit(m)
    assert np.isfinite(ref.reml_score)
    pred = np.asarray(ref.predict(df), float).ravel()
    assert pred.shape == (n,) and np.all(np.isfinite(pred))
