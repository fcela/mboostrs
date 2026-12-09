"""Tests for epistemic vs. aleatoric uncertainty decomposition across GamRefit, GamlssRefit, and StagedBoostModel."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs.uncertainty import EmpiricalCopulaWarp, student_t_quantile


def _assert_variance_identity(df: pl.DataFrame, atol: float = 1e-11) -> None:
    std = df["std"].to_numpy()
    epi = df["epistemic"].to_numpy()
    ale = df["aleatoric"].to_numpy()
    share = df["epistemic_share"].to_numpy()
    np.testing.assert_allclose(std**2, epi**2 + ale**2, rtol=1e-10, atol=atol)
    expected_share = np.where(std**2 > 0, (epi**2) / (std**2), 0.0)
    np.testing.assert_allclose(share, expected_share, rtol=1e-10, atol=atol)
    assert np.all(epi >= 0.0)
    assert np.all(ale >= 0.0)
    assert np.all((share >= 0.0) & (share <= 1.0 + 1e-12))
    assert np.all(df["mean_lower"].to_numpy() <= df["mean_upper"].to_numpy())
    assert np.all(df["pred_lower"].to_numpy() <= df["pred_upper"].to_numpy())


def test_student_t_quantile_matches_analytic_and_asymptotic():
    # Cauchy (df=1): exact analytical tan(pi * (p - 0.5))
    for p in (0.05, 0.25, 0.75, 0.95, 0.99):
        assert abs(student_t_quantile(p, 1.0) - np.tan(np.pi * (p - 0.5))) < 1e-11
    # Symmetry
    for df in (2.0, 5.0, 20.0):
        assert abs(student_t_quantile(0.05, df) + student_t_quantile(0.95, df)) < 1e-11
        assert abs(student_t_quantile(0.5, df)) < 1e-14
    # Strictly wider than Normal for finite df, converging to Normal for large df
    assert student_t_quantile(0.95, 5.0) > student_t_quantile(0.95, 30.0) > 1.6448536
    assert abs(student_t_quantile(0.95, 1e8) - 1.6448536269514722) < 1e-10


def test_gam_brad_refit_uncertainty_and_joint_cov():
    df = mb.datasets.bodyfat()
    tr, te = df[:55], df[55:]
    g = mb.gam(
        "DEXfat ~ bbs(waistcirc, knots=8) + brad(waistcirc, hipcirc, knots=15, scale=True, kernel='matern32')",
        tr,
    )
    # Exact joint covariance matches Rust core pointwise SEs to float64 precision
    cov = g.predict_cov(te, corrected=True)
    pi = g.predict(te, interval=True, corrected=True)
    assert cov.shape == (te.height, te.height)
    np.testing.assert_allclose(cov, cov.T, atol=1e-13)
    assert float(np.min(np.linalg.eigvalsh(cov))) >= -1e-10
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), pi["se"].to_numpy(), rtol=1e-11, atol=1e-12)

    cov_tot = g.predict_cov(te, corrected=True, include_aleatoric=True)
    u = g.predict_uncertainty(te, decompose_epistemic=True, distribution="t")
    _assert_variance_identity(u)
    np.testing.assert_allclose(np.sqrt(np.diag(cov_tot)), u["std"].to_numpy(), rtol=1e-11, atol=1e-12)

    # Per-term epistemic breakdown columns sum (with remainder) to total epistemic variance
    term_cols = [c for c in u.columns if c.startswith("epi_var::")]
    assert len(term_cols) == 3  # bbs, brad, intercept_and_cov
    total_from_parts = sum(u[c].to_numpy() for c in term_cols)
    np.testing.assert_allclose(total_from_parts, u["epistemic"].to_numpy() ** 2, rtol=1e-11, atol=1e-12)

    # Student-t predictive interval strictly wider than Normal on small n=55
    u_norm = g.predict_uncertainty(te, distribution="normal")
    t_width = (u["pred_upper"] - u["pred_lower"]).to_numpy()
    n_width = (u_norm["pred_upper"] - u_norm["pred_lower"]).to_numpy()
    assert np.all(t_width > n_width)


def test_epistemic_grows_in_sparse_extrapolation_and_shrinks_with_n():
    rng = np.random.default_rng(123)
    # Compare small-n vs large-n on identical DGP: epistemic_share must drop sharply with n
    shares = []
    for n in (60, 600):
        x = rng.uniform(-2.0, 2.0, n)
        y = np.sin(x) + rng.normal(0.0, 0.5, n)
        d = pl.DataFrame({"x": x, "y": y})
        g = mb.gam("y ~ bbs(x, knots=10)", d)
        in_grid = pl.DataFrame({"x": np.linspace(-1.5, 1.5, 25)})
        u_in = g.predict_uncertainty(in_grid, extrapolation="allow")
        _assert_variance_identity(u_in)
        shares.append(float(u_in["epistemic_share"].mean()))
    assert shares[0] > 3.0 * shares[1]

    # Extrapolating far outside training range inflates epistemic SD while homoscedastic aleatoric stays flat
    d_small = pl.DataFrame({"x": rng.uniform(-1.0, 1.0, 80), "y": rng.normal(0.0, 0.4, 80)})
    g_ext = mb.gam("y ~ bbs(x, knots=8)", d_small)
    probe = pl.DataFrame({"x": np.array([0.0, 2.5])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u_ext = g_ext.predict_uncertainty(probe, extrapolation="allow")
    assert float(u_ext["epistemic"][1]) > 2.0 * float(u_ext["epistemic"][0])
    assert float(u_ext["epistemic_share"][1]) > float(u_ext["epistemic_share"][0])
    assert abs(float(u_ext["aleatoric"][1]) - float(u_ext["aleatoric"][0])) < 1e-12
    assert bool(u_ext["outside_range"][0]) is False
    assert bool(u_ext["outside_range"][1]) is True


def test_gamlss_refit_heteroscedastic_uncertainty():
    mc = mb.datasets.motorcycle()
    gl = mb.gamlss(
        {"mu": "accel ~ bbs(times, knots=12)", "sigma": "accel ~ bbs(times, knots=8)"},
        mc,
        family=mb.GaussianLSS(),
    )
    u = gl.predict_uncertainty(mc, n_draws=300, seed=0)
    _assert_variance_identity(u)
    # Motorcycle crash is quiet before t=12ms and noisy around t=20-35ms
    quiet = u.filter(pl.Series(mc["times"].to_numpy() < 12.0))["aleatoric"].mean()
    impact = u.filter(pl.Series((mc["times"].to_numpy() > 18.0) & (mc["times"].to_numpy() < 35.0)))["aleatoric"].mean()
    assert impact > 3.0 * quiet


def test_gam_refit_heteroscedastic_aleatoric_tracks_variance():
    rng = np.random.default_rng(7)
    n = 400
    x = rng.uniform(0.0, 4.0, n)
    sigma_true = 0.2 + 0.8 * (x / 4.0) ** 2
    y = np.sin(x) + rng.normal(0.0, sigma_true)
    df = pl.DataFrame({"x": x, "y": y})
    g = mb.gam("y ~ bbs(x, knots=10)", df)
    grid = pl.DataFrame({"x": np.array([0.3, 3.7])})
    u_het = g.predict_uncertainty(grid, aleatoric="heteroscedastic")
    _assert_variance_identity(u_het)
    assert float(u_het["aleatoric"][1]) > 1.8 * float(u_het["aleatoric"][0])


def test_staged_autofit_reml_and_fold_ensemble_uncertainty():
    rng = np.random.default_rng(11)
    n = 360
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    x3 = rng.uniform(-2.0, 2.0, n)
    y = 2.0 * np.sin(x1) + 1.5 * ((x1 > 0.0) & (x2 > 0.0)).astype(float) + rng.normal(0.0, 0.5, n)
    df = pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})
    tr, te = df[:260], df[260:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mb.autofit(tr, "y", surrogate="none", folds=5, max_mstop=400, retain_fold_models=True, seed=0)
        u_fe = m.predict_uncertainty(te, method="fold_ensemble", decompose_epistemic=True, conformal=True)
        u_reml = m.predict_uncertainty(te, method="reml", decompose_epistemic=True, conformal=True)
        cov_fe = m.predict_cov(te, method="fold_ensemble")
        cov_reml = m.predict_cov(te, method="reml")

    _assert_variance_identity(u_fe)
    _assert_variance_identity(u_reml)
    assert any(c.startswith("epi_var::stage_") for c in u_fe.columns)
    assert any(c.startswith("epi_var::stage_") for c in u_reml.columns)
    assert float(np.min(np.linalg.eigvalsh(cov_fe))) >= -1e-10
    assert float(np.min(np.linalg.eigvalsh(cov_reml))) >= -1e-10

    # Conformal 90% coverage on 100 unseen test rows should be close to 90%
    y_te = te["y"].to_numpy()
    cov90 = float(np.mean((y_te >= u_fe["pred_lower"].to_numpy()) & (y_te <= u_fe["pred_upper"].to_numpy())))
    assert 0.80 <= cov90 <= 0.99

    # Freezing drops fold_models cleanly
    frozen = m.freeze()
    assert frozen.retain_fold_models is False
    with pytest.raises(RuntimeError, match="retain_fold_models=True"):
        frozen.predict_uncertainty(te, method="fold_ensemble")


def test_autofit_copula_warp_respects_support_and_identity():
    rng = np.random.default_rng(29)
    n = 340
    x1 = rng.uniform(-1.5, 1.5, n)
    x2 = rng.uniform(-1.5, 1.5, n)
    y = np.exp(1.2 + 0.8 * x1 - 0.5 * x2 + rng.normal(0.0, 0.35, n))
    df = pl.DataFrame({"x1": x1, "x2": x2, "y": y})
    tr, te = df[:240], df[240:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mb.autofit(tr, "y", surrogate="none", folds=5, max_mstop=400, copula=True, seed=0)
        u = m.predict_uncertainty(te, conformal=True)

    assert isinstance(m.copula_warp, EmpiricalCopulaWarp)
    _assert_variance_identity(u)
    assert float(u["pred_lower"].min()) >= 0.0
    assert float(m.predict(te).min()) >= 0.0
    y_te = te["y"].to_numpy()
    cov90 = float(np.mean((y_te >= u["pred_lower"].to_numpy()) & (y_te <= u["pred_upper"].to_numpy())))
    assert 0.78 <= cov90 <= 0.99


def test_misspecification_check_warns_when_interaction_omitted():
    rng = np.random.default_rng(5)
    n = 300
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    # Pure strong XOR interaction omitted from 1D additive GAM
    y = 3.0 * np.sign(x1 * x2) + rng.normal(0.0, 0.2, n)
    df = pl.DataFrame({"x1": x1, "x2": x2, "y": y})
    g = mb.gam("y ~ bbs(x1, knots=8) + bbs(x2, knots=8)", df)
    with pytest.warns(UserWarning, match="Residual structure detected"):
        g.predict_uncertainty(df.head(10), check_misspecification=True)
