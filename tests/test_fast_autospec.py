"""Tests for the unified fast `autospec(..., search='fast')` pipeline."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _make_additive(n: int = 800, p: int = 15, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 2.0 * X[:, 0] + np.sin(2.0 * X[:, 1]) + 0.5 * X[:, 2] ** 2 + rng.normal(scale=0.5, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_xor(n: int = 1000, p: int = 12, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 2.0 * X[:, 0] * X[:, 1] + rng.normal(scale=0.5, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_null(n: int = 600, p: int = 12, seed: int = 2) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.normal(size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def _make_heteroscedastic(n: int = 1000, p: int = 12, *, product: bool = False, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    scale = np.exp(0.65 * X[:, 2] * X[:, 3]) if product else np.exp(0.65 * X[:, 2])
    y = 1.5 * X[:, 0] + np.sin(X[:, 1]) + rng.normal(scale=scale, size=n)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})


def test_fast_autospec_additive_weeds_noise_and_fits():
    df = _make_additive()
    rec = mb.autospec(df, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    radar = rec.evidence["fast_radar"]
    assert len(radar["dropped_columns"]) >= 5
    for col in ("x0", "x1", "x2"):
        assert col in radar["kept_columns"]
    assert isinstance(rec.family, mb.Gaussian)
    assert "btree(" not in rec.formula
    fit = rec.fit(df)
    preds = np.asarray(fit.predict(type="response"), dtype=float)
    r2 = 1.0 - float(np.mean((df["y"].to_numpy() - preds) ** 2)) / float(np.var(df["y"].to_numpy()))
    assert r2 > 0.85


def test_fast_autospec_pure_xor_adopts_interaction_tree():
    df = _make_xor()
    tr, te = df[:800], df[800:]
    rec = mb.autospec(tr, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    assert "x0" in rec.evidence["fast_radar"]["kept_columns"]
    assert "x1" in rec.evidence["fast_radar"]["kept_columns"]
    assert rec.evidence.get("fast_interaction", {}).get("adopted") is True
    assert ("bspatial(" in rec.formula) or ("btree(" in rec.formula)
    fit = rec.fit(tr)
    preds = np.asarray(fit.predict(newdata=te.drop("y"), type="response"), dtype=float)
    y_te = te["y"].to_numpy()
    r2 = 1.0 - float(np.mean((y_te - preds) ** 2)) / float(np.var(y_te))
    assert r2 > 0.85


def test_fast_autospec_null_refuses_interactions_and_lss():
    df = _make_null()
    rec = mb.autospec(df, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    assert isinstance(rec.family, mb.Gaussian)
    assert not rec.evidence.get("fast_interaction", {}).get("adopted", False)
    assert not rec.evidence.get("fast_lss", {}).get("adopted", False)


@pytest.mark.parametrize("product", [False, True])
def test_fast_autospec_heteroscedastic_adopts_gaussian_lss(product):
    df = _make_heteroscedastic(product=product)
    rec = mb.autospec(df, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    allowed = ("GaussianLSS", "StudentTLSS") if product else ("GaussianLSS",)
    assert type(rec.family).__name__ in allowed
    assert isinstance(rec.formula, dict) and "sigma" in rec.formula
    fit = rec.fit(df)
    mu = np.asarray(fit.predict(parameter="mu", type="response"), dtype=float)
    sigma = np.asarray(fit.predict(parameter="sigma", type="response"), dtype=float)
    assert np.all(np.isfinite(mu)) and np.all(sigma > 0)


def test_fast_autospec_ga2m_smooth_main_plus_pair():
    rng = np.random.default_rng(11)
    n, p = 1000, 10
    X = rng.uniform(-2.0, 2.0, size=(n, p))
    y = 2.0 * np.sin(X[:, 0]) + X[:, 1] ** 2 + 1.5 * X[:, 2] * X[:, 3] + rng.normal(scale=0.5, size=n)
    df = pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})
    tr, te = df[:800], df[800:]
    rec = mb.autospec(tr, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    fi = rec.evidence.get("fast_interaction") or {}
    assert fi.get("adopted") is True
    assert fi.get("winner") == "ga2m"
    assert "bspatial(" in rec.formula
    fit = rec.fit(tr)
    preds = np.asarray(fit.predict(newdata=te.drop("y"), type="response", extrapolation="clip"), dtype=float)
    y_te = te["y"].to_numpy()
    r2 = 1.0 - float(np.mean((y_te - preds) ** 2)) / float(np.var(y_te))
    assert r2 > 0.90


def test_fast_autospec_scores_tree_when_pairs_gain_a_lot():
    # A pair plus a three-way product: the pairwise smooth cuts CV risk by
    # about half, but only a joint tree can represent the three-way term. The
    # tree must still be scored, and it should win.
    rng = np.random.default_rng(13)
    n, p = 1200, 6
    X = rng.uniform(-2.0, 2.0, size=(n, p))
    y = 2.0 * X[:, 0] * X[:, 1] + 1.5 * X[:, 0] * X[:, 1] * X[:, 2] + rng.normal(scale=0.5, size=n)
    df = pl.DataFrame({f"x{i}": X[:, i] for i in range(p)} | {"y": y})
    rec = mb.autospec(df, "y", budget=200, interactions="adopt", residual_tree=True, search="fast", seed=0)
    fi = rec.evidence.get("fast_interaction") or {}
    assert fi.get("adopted") is True
    assert fi.get("ga2m_risk") is not None
    assert fi.get("btree_risk") is not None
    assert fi["btree_risk"] < fi["ga2m_risk"]
    assert fi.get("winner") == "btree"


def test_predict_offset_multicolumn_btree():
    rng = np.random.default_rng(12)
    n = 300
    X = rng.normal(size=(n, 5))
    off = 0.5 * X[:, 0]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(off + X[:, 1] * X[:, 2])))).astype(float)
    df = pl.DataFrame({f"x{i}": X[:, i] for i in range(5)} | {"y": y})
    tr, te = df[:240], df[240:]
    m = mb.gamboost(
        "y ~ btree(x0, x1, x2, x3, x4, maxdepth=3, split_method='histogram', newton_leaf=True)",
        data=tr, family=mb.Binomial(), offset=off[:240], control=mb.boost_control(20, 0.1),
    )
    probs = np.asarray(m.predict(newdata=te.drop("y"), type="response", offset=off[240:]), dtype=float)
    assert probs.shape == (60,)
    assert np.all((probs > 0.0) & (probs < 1.0))


def test_fast_autospec_preserves_mandatory_and_declared():
    df = _make_additive()
    rec = mb.autospec(
        df, "y", budget=200, search="fast", seed=0,
        mandatory=["x14"], monotone={"x13": "increasing"},
    )
    assert "x14" in rec.evidence["fast_radar"]["kept_columns"]
    assert "x13" in rec.evidence["fast_radar"]["kept_columns"]
    assert "bmono(x13" in rec.formula


def test_fast_autospec_binary_classification():
    rng = np.random.default_rng(7)
    n = 600
    X = rng.normal(size=(n, 10))
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1] ** 2
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)
    df = pl.DataFrame({f"x{i}": X[:, i] for i in range(10)} | {"y": y})
    rec = mb.autospec(df, "y", budget=200, search="fast", seed=0)
    assert isinstance(rec.family, mb.Binomial)
    fit = rec.fit(df)
    probs = np.asarray(fit.predict(type="response"), dtype=float)
    assert np.all((probs > 0) & (probs < 1))


def _make_separable_binary(n: int = 800, seed: int = 21) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (2.0 * X[:, 0] - X[:, 1] > 0).astype(float)
    return pl.DataFrame({f"x{i}": X[:, i] for i in range(4)} | {"y": y})


def test_fast_autospec_separable_binary_chooses_line_search_by_cv():
    df = _make_separable_binary()
    rec = mb.autospec(df, "y", budget=200, search="fast", seed=0)
    ev = rec.evidence.get("fast_step")
    assert ev is not None
    assert ev["line_search_risk"] < ev["fixed_risk"]
    assert ev["chosen"] == "line_search"
    assert rec.control.step == "line_search"


def test_fast_autospec_explicit_fixed_step_is_kept():
    df = _make_separable_binary()
    rec = mb.autospec(df, "y", budget=200, search="fast", seed=0, step="fixed")
    assert "fast_step" not in rec.evidence
    assert rec.control.step == "fixed"
