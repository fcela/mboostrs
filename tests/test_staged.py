"""Unit tests for `mboostrs.staged`, `mboostrs.autofit`, and `mboostrs.fit` deprecation."""
from __future__ import annotations

import importlib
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


def _stage_scoring_fit():
    rng = np.random.default_rng(3)
    n = 400
    x = {f"x{i}": rng.normal(size=n) for i in range(4)}
    y = np.sin(x["x0"]) + 2 * x["x1"] * x["x2"] + np.sin(2 * x["x2"] * x["x3"]) + rng.normal(size=n) * 0.2
    data = pl.DataFrame({**x, "y": y})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.autofit(data, "y", folds=3, seed=1, include_tree=False, max_mstop=300)
    return model, data


def test_slow_stage_scoring_setting_gives_the_same_model(monkeypatch):
    """The pairs and surface stages score their folds in one pass; the setting
    that scores them one step at a time picks the same steps."""
    gamboost_module = importlib.import_module("mboostrs.gamboost")

    calls = {"n": 0}
    original = gamboost_module.GAMBoostModel.predict

    def counting(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(gamboost_module.GAMBoostModel, "predict", counting)

    monkeypatch.delenv("MBOOSTRS_SLOW_STAGE_SCORING", raising=False)
    fast, data = _stage_scoring_fit()
    fast_calls = calls["n"]
    calls["n"] = 0
    monkeypatch.setenv("MBOOSTRS_SLOW_STAGE_SCORING", "1")
    slow, _ = _stage_scoring_fit()
    slow_calls = calls["n"]

    assert [s.spec.name for s in fast.stages] == ["main", "pairs", "surface"]
    assert all(s.status == "kept" for s in fast.stages)
    assert [(s.spec.name, s.status, s.mstop) for s in fast.stages] == [
        (s.spec.name, s.status, s.mstop) for s in slow.stages
    ]
    np.testing.assert_allclose(fast.predict(data), slow.predict(data), rtol=0, atol=1e-10)
    # One pass per fold for each kept stage instead of one call per step.
    assert slow_calls > 10 * max(fast_calls, 1)


# --- refit keeps the validation design ------------------------------------------------


def _time_panel(n: int, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    x = rng.normal(size=n)
    return pl.DataFrame({"t": t, "x": x, "y": 0.02 * t + x + rng.normal(0, 0.3, n)})


def _trains_on_future(model, t: np.ndarray) -> int:
    return sum(int(t[tr].max() > t[va].min()) for tr, va in model._fold_splits)


def test_refit_refuses_to_reuse_a_supplied_fold_scheme():
    data = _time_panel(120)
    m = mb.staged(data, "y", "bols(x)", folds=mb.rolling_folds(data.height, B=3),
                  max_mstop=40, gate=None)
    assert m.folds_supplied
    # Even at the same length, the scheme's row alignment is unknown.
    with pytest.raises(ValueError, match="supplied FoldScheme"):
        m.refit(data)
    with pytest.raises(ValueError, match="supplied FoldScheme"):
        m.freeze().refit(data)
    # An explicit replacement is honoured.
    other = _time_panel(150, seed=4)
    r = m.refit(other, folds=mb.rolling_folds(other.height, B=3))
    assert r.fold_label == m.fold_label
    assert _trains_on_future(r, other["t"].to_numpy()) == 0
    assert m.refit(other, folds=3).fold_label == "3-fold"


@pytest.mark.parametrize("order", ["ordered", "permuted", "new_length"])
def test_refit_rebuilds_time_folds_from_the_time_column(order):
    data = _time_panel(120)
    m = mb.staged(data, "y", "bols(x)", time="t", folds=3, max_mstop=40, gate=None)
    new = {
        "ordered": data,
        "permuted": data.sample(fraction=1.0, shuffle=True, seed=7),
        "new_length": _time_panel(170, seed=5),
    }[order]
    r = m.refit(new)
    assert not r.folds_supplied
    assert r.fold_label.startswith("rolling")
    assert _trains_on_future(r, new["t"].to_numpy()) == 0


def test_refit_rebuilds_grouped_folds_from_the_group_column():
    rng = np.random.default_rng(8)
    n = 180
    g = rng.integers(0, 12, n).astype(str)
    data = pl.DataFrame({"g": g, "x": rng.normal(size=n), "y": rng.normal(size=n)})
    m = mb.staged(data, "y", "bols(x)", groups="g", folds=3, max_mstop=40, gate=None)
    r = m.refit(data.sample(fraction=1.0, shuffle=True, seed=2))
    gr = r._data["g"].to_numpy()
    for tr, va in r._fold_splits:
        assert set(gr[tr]).isdisjoint(gr[va])


def test_refit_requires_weights_for_a_weighted_model():
    data = _time_panel(90)
    w = np.linspace(0.5, 1.5, data.height)
    m = mb.staged(data, "y", "bols(x)", weights=w, folds=3, max_mstop=40, gate=None)
    for model in (m, m.freeze()):
        with pytest.raises(ValueError, match="row weights"):
            model.refit(data)
    same = m.refit(data, weights=w)
    np.testing.assert_allclose(same.predict(data), m.predict(data), atol=1e-9)
    assert m.refit(data, weights=None)._weights is None


def test_refit_with_generated_folds_reproduces_the_model():
    data = _time_panel(90)
    m = mb.staged(data, "y", "bols(x)", folds=3, max_mstop=40)
    np.testing.assert_allclose(m.refit(data).predict(data), m.predict(data), atol=1e-12)


# --- the family owns its offset ------------------------------------------------------


# The families are built inside the test: a Quantile with a non-default
# qoffset built at import time would be noted as a reference setting for
# every test in this module (tests/conftest.py).
@pytest.mark.parametrize(
    "make_family",
    [mb.Gaussian, mb.Laplace, mb.Huber, lambda: mb.Quantile(0.8),
     lambda: mb.Quantile(0.8, qoffset=0.5), lambda: mb.Quantile(0.2, qoffset=0.9)],
    ids=["Gaussian", "Laplace", "Huber", "Quantile-0.8", "Quantile-0.8-qoffset-0.5",
         "Quantile-0.2-qoffset-0.9"],
)
def test_staged_offset_matches_the_explicit_fit_and_ignores_zero_weight_labels(make_family):
    family = make_family()
    x = np.arange(60, dtype=float)
    w = np.zeros(60)
    w[:12] = 1.0
    w[12:20] = 0.6  # fractional weights count too (0.6 keeps the weighted median unique)
    # Laplace's weighted median comes from a Brent search that stops within
    # about 1.2e-4 * |x| of the kink (families.rs), and the explicit fit runs it
    # on rescaled responses; every other rule is closed-form.
    tol = {"rel": 1e-3} if isinstance(family, mb.Laplace) else {"abs": 1e-9}
    offsets = []
    for shift in (0.0, 1000.0):
        d = pl.DataFrame({"x": x, "y": x + 1.0 + shift * (w == 0)})
        s = mb.staged(d, "y", family=family, weights=w, folds=3)
        g = mb.gamboost("y ~ bols(x)", d, family=family, weights=w, control=mb.boost_control(1))
        assert s.null_offset == pytest.approx(float(g.offset), **tol)
        offsets.append(s.null_offset)
        # Each fold's intercept follows the same rule on its own training rows.
        for k, (tr, _) in enumerate(s._fold_splits):
            gk = mb.gamboost("y ~ bols(x)", d[tr.tolist()], family=family, weights=w[tr],
                             control=mb.boost_control(1))
            assert s._fold_null_offsets[k] == pytest.approx(float(gk.offset), **tol)
    assert offsets[0] == pytest.approx(offsets[1], **tol)


# --- survival responses are refused with the call that fits them -----------


def _survival_frame():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, 120)
    t = rng.exponential(np.exp(-0.5 * x))
    c = rng.exponential(1.5, 120)
    return pl.DataFrame({"x": x, "time": np.minimum(t, c), "event": (t <= c).astype(np.int64)})


@pytest.mark.parametrize(
    "call",
    [
        lambda d: mb.staged(d.drop("event"), "time", "bbs(x)", family=mb.CoxPH(), folds=3),
        lambda d: mb.autofit(d.drop("event"), "time", family=mb.Weibull(), folds=3),
        lambda d: mb.autofit(d, "Surv(time, event)", folds=3),
        lambda d: mb.staged(d, "Surv(time, event)", "bbs(x)", folds=3),
        lambda d: mb.discover(d.drop("event"), "time", family=mb.CoxPH(), folds=3),
        lambda d: mb.discover(d, "Surv(time, event)", folds=3),
    ],
    ids=["staged-CoxPH", "autofit-Weibull", "autofit-Surv", "staged-Surv", "discover-CoxPH",
         "discover-Surv"],
)
def test_survival_responses_are_refused_with_the_call_that_fits_them(call):
    with pytest.raises(ValueError, match=r"cannot fit a censored survival response.*mb\.gamboost\("):
        call(_survival_frame())


# --- held-out loss is the family's own risk at the fold fit's nuisance ------


@pytest.mark.parametrize("make_family", [mb.NBinomial, mb.Huber, mb.GammaReg],
                         ids=["NBinomial", "Huber-adaptive", "GammaReg"])
def test_stage_cv_risk_is_the_family_risk_at_each_fold_fits_nuisance(make_family):
    from mboostrs._rust import family_held_out_score
    from mboostrs.explore import _fitted_nuisance
    from mboostrs.families import _family_params, _family_rust_name

    rng = np.random.default_rng(3)
    n = 240
    x = rng.uniform(-1.0, 1.0, n)
    mu = np.exp(1.0 + 0.7 * x)
    y = (rng.negative_binomial(1.5, 1.5 / (1.5 + mu)).astype(float) if make_family is mb.NBinomial
         else rng.gamma(2.0, mu / 2.0))
    d = pl.DataFrame({"x": x, "y": y})
    family = make_family()
    m = mb.staged(d, "y", "bbs(x, df=4)", family=family, folds=3, mstop=40, gate=None)
    stage = m.stages[0]

    total, weight = 0.0, 0.0
    for k, (tr, va) in enumerate(m._fold_splits):
        fit = mb.gamboost("y ~ bbs(x, df=4)", d[tr.tolist()], family=family,
                          offset=m._fold_null_offsets[k] * np.ones(len(tr)),
                          control=mb.boost_control(40, 0.1))
        eta = fit.predict(d[va.tolist()], type="link",
                          offset=m._fold_null_offsets[k] * np.ones(len(va)))
        scalar, vector = _fitted_nuisance(fit)
        score = family_held_out_score(_family_rust_name(family), _family_params(family),
                                      y[va], np.asarray(eta, dtype=float), np.ones(len(va)),
                                      scalar, vector)
        total += score * len(va)
        weight += len(va)
    assert stage.cv_risk == pytest.approx(total / weight, rel=1e-8)


def test_adaptive_huber_stage_choice_does_not_depend_on_the_units_of_y():
    rng = np.random.default_rng(4)
    n = 300
    x = rng.uniform(-2.0, 2.0, n)
    y = np.sin(x) + rng.standard_t(3, n) * 0.3
    # The adaptive delta scales with the residuals, so multiplying y by c
    # multiplies every Huber loss by c**2 and leaves every decision alone.
    fits = []
    for scale in (1.0, 1000.0):
        d = pl.DataFrame({"x": x, "y": scale * y})
        m = mb.staged(d, "y", "bbs(x, df=4)", family=mb.Huber(), folds=3, max_mstop=400, seed=0)
        fits.append(m.stages[0])
    assert (fits[0].status, fits[0].mstop) == (fits[1].status, fits[1].mstop)
    assert fits[1].cv_risk == pytest.approx(1e6 * fits[0].cv_risk, rel=1e-6)


def test_gamma_stage_decisions_do_not_depend_on_the_units_of_y():
    # A stage's gain is a share of the held-out deviance above its floor, so
    # rescaling a positive response changes no decision and no reported share.
    rng = np.random.default_rng(6)
    n = 300
    x1 = rng.uniform(-1.0, 1.0, n)
    x2 = rng.uniform(-1.0, 1.0, n)
    y = rng.gamma(3.0, np.exp(1.0 + 0.6 * x1 + 0.3 * x1 * x2) / 3.0)
    fits = []
    for scale in (1.0, 1000.0):
        d = pl.DataFrame({"x1": x1, "x2": x2, "y": scale * y})
        m = (mb.staged(d, "y", "bbs(x1, df=4) + bbs(x2, df=4)", family=mb.GammaReg(), folds=3,
                       max_mstop=400, seed=0)
             .boost("btree(x1, x2, maxdepth=2)", name="tree", max_mstop=200))
        fits.append([(s.status, s.mstop, s.delta_cv_pct) for s in m.stages])
    for a, b in zip(fits[0], fits[1], strict=True):
        assert a[:2] == b[:2]
        assert a[2] == pytest.approx(b[2], rel=1e-4)


# --- stage outcomes are recorded or raised, never dropped -------------------


def _outcome_frame(n=240, seed=9):
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(-2.0, 2.0, (2, n))
    return pl.DataFrame({"x": x, "z": z, "y": np.sin(x) + 0.5 * z + rng.normal(0.0, 0.3, n)})


@pytest.mark.parametrize("mstops", [(None, None), (15, 10), (None, 10)],
                         ids=["tuned", "fixed", "mixed"])
def test_requested_fold_models_are_retained_and_predict_after_a_round_trip(mstops):
    import pickle

    d = _outcome_frame()
    m = mb.staged(d, "y", "bbs(x, df=4)", folds=3, mstop=mstops[0], max_mstop=60, gate=None,
                  retain_fold_models=True)
    m = m.boost("bbs(z, df=4)", name="z", mstop=mstops[1], max_mstop=60, gate=None)
    assert all(len(s.fold_models) == 3 for s in m.stages)
    restored = pickle.loads(pickle.dumps(m))
    u = restored.predict_uncertainty(d.head(5), method="fold_ensemble")
    assert u.height == 5 and np.all(np.isfinite(u["std"].to_numpy()))


def test_a_mistyped_radial_kernel_raises_before_any_fit():
    with pytest.raises(ValueError, match="radial_kernel must be one of"):
        mb.autofit(_outcome_frame(), "y", folds=3, radial_kernel="typo")


def test_a_failed_optional_stage_is_recorded_apart_from_a_gated_one(monkeypatch):
    staged_module = importlib.import_module("mboostrs.staged")

    real = staged_module.gamboost

    def failing(formula, *args, **kwargs):
        if "btree" in formula:
            raise RuntimeError("the design has no usable split")
        return real(formula, *args, **kwargs)

    monkeypatch.setattr(staged_module, "gamboost", failing)
    m = mb.staged(_outcome_frame(), "y", "bbs(x, df=4) + bbs(z, df=4)", folds=3, max_mstop=200)
    m = m.boost("bols(x)", name="redundant", gate="cv", optional=True)
    m = m.boost("btree(x, z, maxdepth=2)", name="tree", optional=True)
    by_name = {s.spec.name: s for s in m.stages}
    assert by_name["redundant"].status == "skipped"
    assert by_name["redundant"].note.startswith("gated")
    assert by_name["tree"].status == "failed"
    assert "RuntimeError: the design has no usable split" in by_name["tree"].note
    # A failed stage contributes nothing; the model still predicts.
    assert np.all(np.isfinite(m.predict(_outcome_frame().head(5))))
    # A required stage raises instead.
    with pytest.raises(RuntimeError, match="no usable split"):
        m.boost("btree(x, z, maxdepth=2)", name="tree2")


def test_an_unexpected_error_in_an_optional_stage_reaches_the_caller_with_the_stage_name(monkeypatch):
    staged_module = importlib.import_module("mboostrs.staged")

    real = staged_module.gamboost

    def broken(formula, *args, **kwargs):
        if "btree" in formula:
            raise TypeError("unexpected keyword 'depth'")
        return real(formula, *args, **kwargs)

    monkeypatch.setattr(staged_module, "gamboost", broken)
    m = mb.staged(_outcome_frame(), "y", "bbs(x, df=4)", folds=3, max_mstop=100)
    with pytest.raises(TypeError, match="unexpected keyword") as info:
        m.boost("btree(x, z, maxdepth=2)", name="tree", optional=True)
    assert any("stage 'tree'" in note for note in info.value.__notes__)


def test_autofit_auto_records_why_it_did_not_use_kumo(monkeypatch):
    import sys
    import types

    class _FailingKumo:
        def __init__(self, task):
            self.task = task

        def discover_dgp_spec(self, frame, target, seed=0):
            raise RuntimeError("context too large")

    fake = types.ModuleType("onceover_kumo")
    fake.KumoModel = _FailingKumo
    monkeypatch.setitem(sys.modules, "onceover_kumo", fake)
    d = _outcome_frame()
    with pytest.warns(RuntimeWarning, match="the Kumo route failed"):
        m = mb.autofit(d, "y", surrogate="auto", folds=3, max_mstop=100, include_radial=False,
                       include_tree=False, max_pairs=0)
    assert m.surrogate_used == "none"
    assert m.surrogate_note.startswith("Kumo not used: the Kumo route failed (RuntimeError")
    assert "Surrogate: Kumo not used" in m.summary()

    monkeypatch.setitem(sys.modules, "onceover_kumo", None)  # import raises ImportError
    with pytest.warns(RuntimeWarning, match="onceover_kumo is not installed"):
        m = mb.autofit(d, "y", surrogate="auto", folds=3, max_mstop=100, include_radial=False,
                       include_tree=False, max_pairs=0)
    assert m.surrogate_used == "none"
    assert m.surrogate_note == "Kumo not used: onceover_kumo is not installed; the mboostrs route was fitted"


def test_autofit_defaults_to_surrogate_auto_and_fallback_is_visible(monkeypatch):
    import inspect
    import sys

    assert inspect.signature(mb.autofit).parameters["surrogate"].default == "auto"
    monkeypatch.setitem(sys.modules, "onceover_kumo", None)  # import raises ImportError
    d = _outcome_frame()
    with pytest.warns(RuntimeWarning, match="Kumo not used: onceover_kumo is not installed"):
        m = mb.autofit(d, "y", folds=3, max_mstop=100, include_radial=False,
                       include_tree=False, max_pairs=0)
    assert m.surrogate_used == "none"
    assert "onceover_kumo is not installed" in m.surrogate_note
    assert "Surrogate: Kumo not used" in m.summary()


def test_autofit_auto_does_not_download_weights(monkeypatch):
    import os
    import sys
    import types

    class LocalEntryNotFoundError(Exception):
        pass

    seen = {}

    class _UncachedKumo:
        def __init__(self, task):
            seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
            raise LocalEntryNotFoundError("weights are not in the local cache")

    fake = types.ModuleType("onceover_kumo")
    fake.KumoModel = _UncachedKumo
    monkeypatch.setitem(sys.modules, "onceover_kumo", fake)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    d = _outcome_frame()
    with pytest.warns(RuntimeWarning, match="model weights are not downloaded"):
        m = mb.autofit(d, "y", folds=3, max_mstop=100, include_radial=False,
                       include_tree=False, max_pairs=0)
    assert seen["offline"] == "1"  # auto forbids the download
    assert "HF_HUB_OFFLINE" not in os.environ  # and restores the environment
    assert m.surrogate_used == "none"
    assert "model weights are not downloaded" in m.surrogate_note
    assert "surrogate='kumo'" in m.surrogate_note


def test_autofit_kumo_reports_a_load_failure_as_itself(monkeypatch):
    import sys
    import types

    class _BrokenKumo:
        def __init__(self, task):
            raise OSError("checkpoint download returned 403")

    fake = types.ModuleType("onceover_kumo")
    fake.KumoModel = _BrokenKumo
    monkeypatch.setitem(sys.modules, "onceover_kumo", fake)
    with pytest.raises(OSError, match="403"):
        mb.autofit(_outcome_frame(), "y", surrogate="kumo", folds=3, max_mstop=100)


def _float_hits(blob: bytes, values: np.ndarray) -> int:
    """How many of `values` appear, as float64 bytes, anywhere in `blob`."""
    return sum(np.float64(v).tobytes() in blob for v in values)


@pytest.mark.parametrize("copula", [False, True], ids=["plain", "copula"])
def test_freeze_drops_the_response_from_every_stage_model_and_predicts_the_same(copula):
    import pickle

    rng = np.random.default_rng(11)
    n = 160
    x = rng.uniform(-2, 2, n)
    z = rng.uniform(-2, 2, n)
    y = np.sin(x) + 0.5 * z + rng.normal(0, 0.3, n)
    d = pl.DataFrame({"x": x, "z": z, "y": y})
    new = pl.DataFrame({"x": rng.uniform(-2, 2, 40), "z": rng.uniform(-2, 2, 40)})
    m = mb.autofit(d, "y", folds=3, max_mstop=100, copula=copula, include_tree=False)
    # The detector finds the response in the unfrozen model.
    assert _float_hits(pickle.dumps(m), y) == n

    frozen = pickle.loads(pickle.dumps(m.freeze()))
    np.testing.assert_allclose(frozen.predict(new), m.predict(new), rtol=0, atol=1e-12)
    np.testing.assert_allclose(frozen.refit(d).predict(new), m.refit(d).predict(new), rtol=0, atol=1e-12)
    kept = [s.model for s in frozen.stages if s.model is not None]
    assert kept
    for stage_model in kept:
        state = stage_model.__getstate__()
        assert state["refit_bundle"] is None and state["residual"] is None
        assert "y" not in state["replay_columns"]
    if copula:
        # The warp inverts through the sorted distinct responses; nothing
        # else in the frozen model holds a response value.
        np.testing.assert_array_equal(frozen.copula_warp.y_sorted, np.unique(y))
        frozen.copula_warp = None
    assert _float_hits(pickle.dumps(frozen), y) == 0


def test_a_frozen_stage_model_refuses_refits_with_the_retention_error():
    d = _outcome_frame()
    frozen = mb.staged(d, "y", "bbs(x, df=4)", folds=3, max_mstop=60).freeze()
    main = frozen["main"]
    assert {"continue_to", "cvrisk", "update"} <= {r["operation"] for r in main.unavailable_operations()}
    with pytest.raises(ValueError, match="did not retain the inputs"):
        main.continue_to(200)
    with pytest.raises(ValueError, match="update is unavailable"):
        main.update(nu=0.3)


def test_cv_risk_is_labelled_with_what_the_same_rows_chose():
    d = _outcome_frame()
    m = mb.autofit(d, "y", folds=3, max_mstop=100, include_tree=False, surrogate="none")
    later = [s.spec.name for s in m.stages[1:]]
    assert later == ["pairs", "surface"]
    assert m.selection_choices == ("the formulas of the pairs and surface stages",)
    assert m.cv_risk_note == (
        "CV risk is a selection diagnostic, conditional on the stopping iterations, which "
        "stages to keep and the formulas of the pairs and surface stages chosen using all "
        "labels, so it is optimistic as an estimate of predictive performance. Do not "
        "compare it against honest cross-validation or use it to weight an ensemble. Use "
        "nested cross-validation (rerun the whole fitting procedure inside each outer "
        "fold) or an untouched holdout for an honest estimate."
    )
    assert m.cv_risk_note in m.summary()
    assert "Final CV risk (conditional, selection diagnostic):" in m.summary()
    # A chain on the same rows keeps the label; a refit keeps the formulas fixed.
    for same_rows in (m.boost("bols(x)", name="extra", max_mstop=20), m[:2], m.freeze(), m.drop("surface")):
        assert same_rows.selection_choices == m.selection_choices
    refitted = m.refit(d)
    assert refitted.selection_choices == ()
    assert "the stopping iterations" in refitted.cv_risk_note

    fixed = mb.staged(d, "y", "bbs(x, df=4)", folds=3, mstop=30, gate=None)
    assert fixed.cv_risk_note is None


def test_the_surrogate_note_survives_boost_refit_slicing_and_freeze(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "onceover_kumo", None)
    d = _outcome_frame()
    with pytest.warns(RuntimeWarning, match="Kumo not used"):
        m = mb.autofit(d, "y", surrogate="auto", folds=3, max_mstop=100, include_radial=False,
                       include_tree=False, max_pairs=0)
    assert m.surrogate_note is not None
    for other in (m.boost("bols(x)", name="extra", max_mstop=20), m.refit(d), m[:1], m.freeze()):
        assert other.surrogate_note == m.surrogate_note


def test_autofit_runs_a_real_kumo_specification():
    pytest.importorskip("onceover_kumo")
    rng = np.random.default_rng(3)
    n = 300
    x = rng.uniform(-2, 2, n)
    z = rng.uniform(-2, 2, n)
    d = pl.DataFrame({"x": x, "z": z, "w": rng.normal(size=n), "y": np.sin(x) + 0.5 * x * z + rng.normal(0, 0.3, n)})
    m = mb.autofit(d, "y", surrogate="kumo", folds=3, max_mstop=100)
    assert m.surrogate_used == "kumo" and m.surrogate_note is None
    assert m.stages[0].status == "kept"
    assert "the Kumo specification that sets the stage formulas" in m.cv_risk_note
    new = pl.DataFrame({"x": rng.uniform(-2, 2, 50), "z": rng.uniform(-2, 2, 50), "w": rng.normal(size=50)})
    pred = m.predict(new)
    assert pred.shape == (50,) and np.all(np.isfinite(pred))
    # The specification's formulas are replayed, not rediscovered.
    assert [s.spec.rhs for s in m.refit(d).stages] == [s.spec.rhs for s in m.stages]


def test_autofit_kumo_route_takes_weights_and_kumo_reads_only_positive_weight_rows():
    onceover_kumo = pytest.importorskip("onceover_kumo")
    rng = np.random.default_rng(3)
    n = 300
    x = rng.uniform(-2, 2, n)
    z = rng.uniform(-2, 2, n)
    d = pl.DataFrame({"x": x, "z": z, "y": np.sin(x) + 0.5 * x * z + rng.normal(0, 0.3, n)})
    weights = np.where(np.arange(n) % 5 == 0, 0.0, 1.0)

    class _Recording:
        def __init__(self):
            self.inner = onceover_kumo.KumoModel(task="regression")
            self.rows = None

        def discover_dgp_spec(self, frame, target, seed=0):
            self.rows = frame.height
            self.spec = self.inner.discover_dgp_spec(frame, target, seed=seed)
            return self.spec

    kumo = _Recording()
    m = mb.autofit(d, "y", surrogate=kumo, weights=weights, folds=3, max_mstop=100)
    assert kumo.rows == int(np.sum(weights > 0))
    assert m.surrogate_used == "kumo" and m.weighted
    # The precomputed specification takes the weights too: the response of a
    # zero-weight row does not change the fit.
    y = d["y"].to_numpy().copy()
    y[weights == 0] += 50.0
    a = mb.autofit(d, "y", surrogate=kumo.spec, weights=weights, folds=3, max_mstop=100)
    b = mb.autofit(d.with_columns(pl.Series("y", y)), "y", surrogate=kumo.spec,
                   weights=weights, folds=3, max_mstop=100)
    np.testing.assert_allclose(b.predict(d), a.predict(d), rtol=0, atol=1e-10)


def test_autofit_gaussian_on_skewed_heteroscedastic_response_warns_and_names_shape_routes():
    rng = np.random.default_rng(20261221)
    n = 900
    X = rng.normal(size=(n, 8))
    mu = 1 + 1.1 * np.sin(1.4 * X[:, 0]) + 0.5 * X[:, 3]
    sigma = np.exp(-0.35 + 0.45 * X[:, 1])
    tau = 0.15 + 0.55 / (1 + np.exp(-X[:, 2]))
    z = rng.normal(size=n)
    e = (np.exp(tau * z) - np.exp(tau**2 / 2)) / np.sqrt(
        np.exp(tau**2) * (np.exp(tau**2) - 1)
    )
    df = pl.DataFrame({f"x{j + 1}": X[:, j] for j in range(8)} | {"y": mu + sigma * e})
    with pytest.warns(RuntimeWarning, match="residual skewness"):
        m = mb.autofit(
            df, "y", surrogate="none", folds=3, max_mstop=200,
            include_tree=False, include_radial=False,
        )
    assert type(m.family).__name__ == "Gaussian"
    assert m.shape_note is not None
    assert "no shape family was a candidate" in m.shape_note
    assert "auto_lss" in m.shape_note and "JSULSS" in m.shape_note
    assert "Residual shape:" in m.summary()
    assert "no non-Gaussian probe needed" not in m.summary()
    assert m.freeze().shape_note == m.shape_note
    # The interval the default route used to lack, in the DoubleModel shape.
    pi = m.prediction_interval(df.drop("y").head(20), level=0.9)
    assert pi.columns == ["index", "lower", "mean", "upper", "level", "lower_prob", "upper_prob"]
    assert pi.height == 20
    assert bool(((pi["lower"] <= pi["mean"]) & (pi["mean"] <= pi["upper"])).all())
    with pytest.raises(ValueError, match="level must be in"):
        m.prediction_interval(df.drop("y").head(5), level=1.5)


def test_autofit_gaussian_on_symmetric_homoscedastic_response_has_no_shape_note():
    rng = np.random.default_rng(5)
    n = 600
    x = rng.normal(size=n)
    df = pl.DataFrame({"x": x, "z": rng.normal(size=n),
                       "y": np.sin(x) + rng.normal(0, 0.4, n)})
    m = mb.autofit(
        df, "y", surrogate="none", folds=3, max_mstop=150,
        include_tree=False, include_radial=False,
    )
    assert m.shape_note is None
    assert "Residual shape:" not in m.summary()

class _DroppingSpec:
    """A surrogate specification that names only x1, as a marginal screen
    that dropped pure-interaction and symmetric-main columns would."""

    target = "y"
    ard_weights: dict = {}

    def apply_transforms(self, frame, include_indices=False):
        return frame

    def to_mboostrs_stages(self, **kwargs):
        return {"main": "bbs(x1, df=4)"}


def test_from_spec_rescues_a_pure_interaction_the_specification_dropped():
    rng = np.random.default_rng(7)
    n = 900
    x = rng.standard_normal((n, 12))
    eta = 1.05 * np.sin(1.3 * x[:, 0]) + 0.9 * x[:, 3] * x[:, 4]
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    d = pl.DataFrame({**{f"x{i + 1}": x[:, i] for i in range(12)}, "y": y})
    m = mb.staged.from_spec(
        d, _DroppingSpec(), folds=3, max_mstop=200,
        include_radial=False, include_tree=False,
    )
    assert ("pair", "x4", "x5") in m.spec_rescue
    pairs = [s for s in m.stages if s.spec.name == "pairs"]
    assert pairs and "x4" in pairs[0].spec.rhs and "x5" in pairs[0].spec.rhs
    assert "Specification rescue" in m.summary()
    assert m.freeze().spec_rescue == m.spec_rescue
    assert m[:1].spec_rescue == m.spec_rescue


def test_from_spec_rescues_a_symmetric_main_effect_the_specification_dropped():
    rng = np.random.default_rng(11)
    n = 900
    x = rng.standard_normal((n, 12))
    eta = 0.8 * np.sin(1.2 * x[:, 0]) + 0.7 * (x[:, 2] ** 2 - 1)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    d = pl.DataFrame({**{f"x{i + 1}": x[:, i] for i in range(12)}, "y": y})
    m = mb.staged.from_spec(
        d, _DroppingSpec(), folds=3, max_mstop=200,
        include_radial=False, include_tree=False,
    )
    assert m.spec_rescue == (("main", "x3", ""),)
    main = [s for s in m.stages if s.spec.name == "main"][0]
    assert "x3" in main.spec.rhs
