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


def test_autofit_groups_brandom_leak_free_and_unseen():
    rng = np.random.default_rng(11)
    n_groups = 18
    per_group = 15
    n = n_groups * per_group
    store_id = np.repeat(np.arange(1, n_groups + 1), per_group)
    group_effects = rng.normal(0.0, 2.5, size=n_groups)
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    y = 4.0 + 1.8 * x1 - 1.2 * x2 + group_effects[store_id - 1] + rng.normal(0.0, 0.4, n)
    df = pl.DataFrame({"store_id": store_id, "x1": x1, "x2": x2, "y": y})

    m = mb.autofit(df, "y", groups="store_id", surrogate="none", folds=5, seed=0, max_mstop=400)
    assert m.groups == ("store_id",)
    assert m.fold_scheme is not None
    assert "grouped" in m.fold_label
    assert "brandom(store_id" in m.stages[0].spec.rhs
    # Group column must never leak across train/val folds
    assert m._fold_splits is not None
    for tr_idx, va_idx in m._fold_splits:
        assert set(store_id[tr_idx]).isdisjoint(set(store_id[va_idx]))
    # Group ID must be excluded from radial surface and residual tree
    for s in m.stages:
        if s.spec.name in ("surface", "tree"):
            assert "store_id" not in s.spec.rhs

    # Unseen store_id at predict time falls back cleanly to zero random effect
    unseen = pl.DataFrame({"store_id": [999, 1000], "x1": [0.0, 1.0], "x2": [0.0, -1.0]})
    preds = m.predict(unseen)
    assert np.all(np.isfinite(preds))
    assert preds[1] > preds[0]
    assert "groups=['store_id']" in m.summary()

    # Preserved through refit() and drop()
    refitted = m.refit(df)
    assert refitted.groups == ("store_id",)
    assert refitted.fold_scheme is not None


def test_autofit_time_rolling_folds_and_panel_groups_time():
    import datetime

    rng = np.random.default_rng(19)
    n = 240
    base_date = datetime.date(2024, 1, 1)
    days = np.arange(n)
    # Deliberately shuffle row order so rolling_folds must sort by time column
    perm = rng.permutation(n)
    t_num = days[perm].astype(float)
    dates = [base_date + datetime.timedelta(days=int(d)) for d in days[perm]]
    store = rng.choice(["S1", "S2", "S3", "S4", "S5", "S6"], size=n)
    x1 = rng.uniform(-1.5, 1.5, n)
    trend = 0.03 * t_num
    y = 2.0 + trend + 1.5 * x1 + np.where(store == "S1", 1.0, 0.0) + rng.normal(0.0, 0.4, n)
    df = pl.DataFrame({"dt": dates, "store": store, "x1": x1, "y": y})

    m = mb.autofit(df, "y", time="dt", groups="store", surrogate="none", folds=4, seed=0, max_mstop=400)
    assert m.time == "dt"
    assert m.groups == ("store",)
    assert m.fold_scheme is not None
    assert m.fold_scheme.ordered is True
    assert "rolling" in m.fold_label
    assert "brandom(store" in m.stages[0].spec.rhs
    # Every rolling fold must strictly train on past timestamps <= judged timestamps
    assert m._fold_splits is not None
    for tr_idx, va_idx in m._fold_splits:
        assert np.max(t_num[tr_idx]) <= np.min(t_num[va_idx])
    # Rolling OOF predictions have NaN on initial unjudged window and finite on judged rows
    oof = m.oof_predictions()
    assert np.any(np.isnan(oof))
    assert np.sum(np.isfinite(oof)) >= 80
    assert "time='dt'" in m.summary()

    # Direct FoldScheme pass-through
    scheme = mb.blocked_folds(n, B=4)
    m_blk = mb.staged(df, "y", "bbs(x1, df=4)", folds=scheme, seed=0)
    assert m_blk.fold_scheme is scheme
    assert m_blk.folds == 4


def test_autofit_integral_family_selection():
    rng = np.random.default_rng(23)
    n = 360
    x1 = rng.uniform(-1.5, 1.5, n)
    x2 = rng.uniform(-1.5, 1.5, n)

    # 1. Equidispersed counts -> Poisson
    lam = np.exp(0.8 + 0.7 * x1 - 0.5 * x2)
    df_poi = pl.DataFrame({"x1": x1, "x2": x2, "y": rng.poisson(lam)})
    m_poi = mb.autofit(df_poi, "y", family="auto", surrogate="none", folds=4, seed=0, max_mstop=400)
    assert type(m_poi.family).__name__ == "Poisson"
    assert m_poi.family_evidence is not None
    assert m_poi.family_evidence.chosen == "Poisson"
    assert np.all(m_poi.predict(df_poi[:20]) > 0.0)

    # 2. Overdispersed counts -> NBinomial
    mu_nb = np.exp(1.2 + 0.8 * x1 - 0.6 * x2)
    size_true = 1.5
    y_nb = rng.negative_binomial(size_true, size_true / (size_true + mu_nb))
    df_nb = pl.DataFrame({"x1": x1, "x2": x2, "y": y_nb})
    m_nb = mb.autofit(df_nb, "y", family="auto", surrogate="none", folds=4, seed=0, max_mstop=400)
    assert type(m_nb.family).__name__ == "NBinomial"
    assert m_nb.family_evidence is not None
    assert m_nb.family_evidence.chosen == "NBinomial"
    assert np.all(m_nb.predict(df_nb[:20]) > 0.0)

    # 3. Positive multiplicative data (spread grows with mean) -> GammaReg
    mu_g = np.exp(1.0 + 0.9 * x1 - 0.7 * x2)
    y_g = rng.gamma(shape=3.0, scale=mu_g / 3.0)
    df_gam = pl.DataFrame({"x1": x1, "x2": x2, "y": y_g})
    m_gam = mb.autofit(df_gam, "y", family="auto", surrogate="none", folds=4, seed=0, max_mstop=400)
    assert type(m_gam.family).__name__ == "GammaReg"
    assert m_gam.family_evidence is not None
    assert m_gam.family_evidence.chosen == "GammaReg"
    assert np.all(m_gam.predict(df_gam[:20]) > 0.0)

    # 4. Bounded integer ratings (underdispersed, like wine quality 3..9) -> stays Gaussian
    y_rate = np.clip(np.round(6.0 + 0.7 * x1 - 0.5 * x2 + rng.normal(0.0, 0.5, n)), 3, 9).astype(int)
    df_rate = pl.DataFrame({"x1": x1, "x2": x2, "y": y_rate})
    m_rate = mb.autofit(df_rate, "y", family="auto", surrogate="none", folds=4, seed=0, max_mstop=400)
    assert type(m_rate.family).__name__ == "Gaussian"

    # 5. Explicit family pin bypasses auto-selection
    m_pin = mb.autofit(df_poi, "y", family="gaussian", surrogate="none", folds=3, seed=0, max_mstop=200)
    assert type(m_pin.family).__name__ == "Gaussian"
    assert m_pin.family_evidence is None

    # 6. Validation errors on bad groups / time arguments
    with pytest.raises(ValueError, match="target"):
        mb.autofit(df_poi, "y", groups="y", surrogate="none")
    with pytest.raises(ValueError, match="target"):
        mb.autofit(df_poi, "y", time="y", surrogate="none")
    with pytest.raises(KeyError, match="not found"):
        mb.autofit(df_poi, "y", groups="missing_col", surrogate="none")
    with pytest.raises(KeyError, match="not found"):
        mb.autofit(df_poi, "y", time="missing_time", surrogate="none")
