"""Unit tests for `mboostrs.staged`, `mboostrs.autofit`, and `mboostrs.fit` deprecation."""
from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _make_synthetic_frames(seed: int = 0, n: int = 360):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    noise = rng.normal(0.0, 1.0, n)
    grp = rng.choice(["a", "b"], size=n)
    y_add = 5.0 + 2.0 * x1 - 1.5 * x2 + np.where(grp == "b", 1.2, 0.0) + rng.normal(0.0, 0.4, n)
    y_int = 5.0 + 2.0 * x1 - 1.5 * x2 + 3.0 * np.sin(x1 * x2) + rng.normal(0.0, 0.3, n)
    df_add = pl.DataFrame({"x1": x1, "x2": x2, "noise": noise, "grp": grp, "y": y_add})
    df_int = pl.DataFrame({"x1": x1, "x2": x2, "noise": noise, "grp": grp, "y": y_int})
    return df_add, df_int


def test_staged_immutability_branching_and_cv_gate():
    df_add, df_int = _make_synthetic_frames(seed=1)

    # Pure additive DGP: residual tree stage must be CV-gated out (mstop=0)
    m1 = mb.staged(df_add[:260], "y", "bbs(x1, df=4) + bbs(x2, df=4) + bols(grp)", folds=5, seed=0)
    m2 = m1.boost("btree(x1, x2, noise, maxdepth=4)", name="tree", gate="cv")
    assert len(m1.stages) == 1
    assert len(m2.stages) == 2
    assert m2.stages[1].status == "skipped"
    assert m2.stages[1].mstop == 0

    # Non-additive DGP: branch brad vs btree off the exact same m1 without mutating m1
    b1 = mb.staged(df_int[:260], "y", "bbs(x1, df=4) + bbs(x2, df=4)", folds=5, seed=0)
    b_rad = b1.boost("brad(x1, x2, df=24, kernel='matern32', scale=True)", name="surface")
    b_tree = b1.boost("btree(x1, x2, maxdepth=4)", name="tree")
    assert len(b1.stages) == 1
    assert b_rad.stages[1].status == "kept"
    assert b_tree.stages[1].status == "kept"
    assert b_rad.cv_risk < b1.cv_risk * 0.5
    assert b_tree.cv_risk < b1.cv_risk * 0.6

    # Decomposition exactness, slicing, freeze, and refit
    test = df_int[260:]
    dec = b_rad.decompose(test)
    eta_sum = dec["intercept"].to_numpy() + dec["main"].to_numpy() + dec["surface"].to_numpy()
    assert np.max(np.abs(eta_sum - dec["eta"].to_numpy())) < 1e-12
    assert np.max(np.abs(dec["prediction"].to_numpy() - b_rad.predict(test))) < 1e-12
    assert np.max(np.abs(b_rad[:1].predict(test) - b1.predict(test))) < 1e-12
    assert np.max(np.abs(b_rad.drop("surface").predict(test) - b1.predict(test))) < 1e-12
    assert np.max(np.abs(b_rad.freeze().predict(test) - b_rad.predict(test))) < 1e-12
    refitted = b_rad.refit(df_int[60:])
    assert len(refitted.stages) == 2
    assert "StagedBoostModel" in b_rad.summary()


def test_staged_binomial_and_poisson_families():
    rng = np.random.default_rng(7)
    n = 320
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)

    p_bin = 1.0 / (1.0 + np.exp(-(1.1 * x1 + 1.8 * x1 * x2)))
    y_bin = np.where(rng.uniform(0, 1, n) < p_bin, "yes", "no")
    df_bin = pl.DataFrame({"x1": x1, "x2": x2, "y": y_bin})
    mb_m = (
        mb.staged(df_bin[:240], "y", family="auto", folds=3, seed=0)
        .boost("bbs(x1, df=4) + bbs(x2, df=4)", name="main")
        .boost("brad(x1, x2, df=20, kernel='matern32', scale=True)", name="surface")
    )
    assert type(mb_m.family).__name__ == "Binomial"
    assert mb_m.positive_label == "yes"
    probs = mb_m.predict(df_bin[240:])
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert mb_m.stages[1].status == "kept"

    df_poi = pl.DataFrame({"x1": x1, "x2": x2, "y": rng.poisson(np.exp(0.4 + 0.6 * x1 + 0.4 * x1 * x2))})
    mp_m = (
        mb.staged(df_poi[:240], "y", family="poisson", folds=3, seed=0)
        .boost("bbs(x1, df=4) + bbs(x2, df=4)", name="main")
        .boost("brad(x1, x2, df=20, kernel='matern32', scale=True)", name="surface")
    )
    assert np.all(mp_m.predict(df_poi[240:]) > 0.0)


def test_staged_rejects_multinomial_and_lss():
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 2, 0]})
    with pytest.raises(ValueError, match="scalar-link"):
        mb.staged(df, "y", family=mb.Multinomial())
    with pytest.raises(ValueError, match="scalar-link"):
        mb.staged(df, "y", family=mb.GaussianLSS())


def test_autofit_pure_mboostrs_regression_binary_and_hyphenated_cols():
    _, df_int = _make_synthetic_frames(seed=2)
    # Hyphenated column names + missing value to verify sanitization & imputation
    df_messy = df_int.rename({"x1": "flow-rate", "x2": "attack angle"}).with_columns(
        pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise(pl.col("flow-rate")).alias("flow-rate")
    )
    m = mb.autofit(df_messy[:260], "y", surrogate="none", folds=3, seed=0, max_mstop=400)
    assert m.surrogate_used == "none"
    preds = m.predict(df_messy[260:])
    rmse = float(np.sqrt(np.mean((preds - df_messy[260:]["y"].to_numpy()) ** 2)))
    assert rmse < 1.0, f"Expected accurate autofit on synthetic interaction, got RMSE={rmse:.3f}"
    assert "main" in m.stage_names

    # Binary string target with surrogate="none"
    df_b = df_messy.with_columns(
        pl.when(pl.col("y") > pl.col("y").median()).then(pl.lit("high")).otherwise(pl.lit("low")).alias("cls")
    ).drop("y")
    mb_auto = mb.autofit(df_b[:260], "cls", surrogate="none", folds=3, seed=0, max_mstop=300)
    assert type(mb_auto.family).__name__ == "Binomial"
    p_hat = mb_auto.predict(df_b[260:])
    assert np.all((p_hat > 0.0) & (p_hat < 1.0))


def test_autofit_duck_typed_spec_integration():
    _, df_int = _make_synthetic_frames(seed=3)

    class _MockSpec:
        target = "y"
        selected_features = ["x1", "x2"]
        ard_weights = {"x1": 1.0, "x2": 0.9}
        fidelity = {"higher_order_features": ["x1", "x2"]}

        def apply_transforms(self, df, include_indices=True):
            return df.with_columns((pl.col("x1") * pl.col("x2")).alias("as_z1"))

        def to_mboostrs_stages(self, **_kw):
            return {
                "main": "bbs(x1, df=4) + bbs(x2, df=4)",
                "pairs": "bbs(as_z1, df=5, knots=12, knot_placement='quantile')",
                "surface": "brad(x1, x2, knots=80, df=16, scale=True, kernel='matern32', weights=ard)",
                "tree": "btree(x1, x2, maxdepth=4)",
            }

        def to_mboostrs_formula(self, **_kw):
            return "y ~ bbs(x1, df=4) + bbs(x2, df=4)"

    m = mb.autofit(df_int[:260], "y", surrogate=_MockSpec(), folds=3, seed=0, max_mstop=400)
    assert m.surrogate_used == "kumo"
    preds = m.predict(df_int[260:])
    rmse = float(np.sqrt(np.mean((preds - df_int[260:]["y"].to_numpy()) ** 2)))
    assert rmse < 0.6


def test_legacy_fit_emits_deprecation_warning():
    df = pl.DataFrame({"x": np.linspace(-1, 1, 60), "y": np.linspace(-1, 1, 60) * 2.0 + 1.0})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        mb.fit(df, "y", budget="quick", seed=0)
    assert any(issubclass(w.category, DeprecationWarning) and "autofit" in str(w.message) for w in caught)
