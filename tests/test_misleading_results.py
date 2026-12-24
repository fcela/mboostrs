"""Fits and reports that used to be wrong, or silent, without an error."""
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb
from mboostrs._extrapolation import ExtrapolationWarning
from mboostrs.staged import _target_identity_note


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a, b, s = rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, n)
    y = 1 + a + 0.5 * a**2 + 0.8 * s * b + rng.normal(size=n)
    return pl.DataFrame({"y": y, "a": a, "b": b, "s": s, "g": np.array(["u", "v"])[s],
                         "a2": a**2, "sb": s * b})


@pytest.mark.parametrize("written, column", [
    ("bols(I(a**2))", "bols(a2)"), ("bols(I(a^2))", "bols(a2)"),
    ("bbs(I(a**2))", "bbs(a2)"), ("bols(s:b)", "bols(sb)")])
def test_arithmetic_terms_equal_the_computed_column(written, column):
    d = _frame()
    raw = d.drop("a2", "sb")
    for fit in (mb.gam, mb.gamboost,
                lambda f, x: mb.gam_refit(mb.gamboost(f, x), which="all")):
        np.testing.assert_allclose(
            fit(f"y ~ bols(a) + {written}", raw).predict(raw[:20]),
            fit(f"y ~ bols(a) + {column}", d).predict(d[:20]), atol=1e-10)
    lss = [mb.gamlss({"mu": f"y ~ bols(a) + {t}"}, x, family=mb.GaussianLSS()).predict(x[:20])
           for t, x in ((written, raw), (column, d))]
    np.testing.assert_allclose(lss[0]["mu"], lss[1]["mu"], atol=1e-10)


def test_contrast_moves_every_term_that_reads_the_column():
    d = _frame()
    m = mb.gam("y ~ bols(a) + bols(I(a**2))", d)
    X = np.column_stack([np.ones(d.height), d["a"], d["a"] ** 2])
    beta = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)[0]
    assert m.contrast("a", 0.0, 2.0, data=d).estimate == pytest.approx(2 * beta[1] + 4 * beta[2])


@pytest.mark.parametrize("fit", [mb.gam, mb.gamboost])
def test_product_with_a_factor_names_the_by_term(fit):
    with pytest.raises(ValueError, match=r"bols\(b, by=g\)"):
        fit("y ~ bols(g:b)", _frame())


def _grouped(seed=1, groups=40, per=10):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), per)
    x = rng.normal(size=g.size)
    y = x + rng.normal(0, 1.0, groups)[g] + rng.normal(0, 0.5, g.size)
    return pl.DataFrame({"y": y, "x": x, "clinic": [f"c{i}" for i in g]})


def test_unseen_group_has_the_group_variance():
    d = _grouped()
    m = mb.gam("y ~ bols(x) + brandom(clinic)", d)
    tau2 = m.sigma**2 / m.smoothing["brandom(clinic)"]
    assert 0.6 < np.sqrt(tau2) < 1.5
    new = pl.DataFrame({"x": [0.0] * 4, "clinic": ["c0", "new1", "new1", "new2"]})
    u = m.predict_uncertainty(new, unseen_levels="average", output="polars")
    assert u["epistemic"][1] ** 2 > tau2 > u["epistemic"][0] ** 2
    cov = m.predict_cov(new, unseen_levels="average")
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), u["epistemic"].to_numpy(), rtol=1e-6)
    # Two rows of one new group share its effect; two new groups do not.
    assert cov[1, 2] - cov[1, 3] == pytest.approx(tau2, rel=1e-6)


@pytest.mark.parametrize("shape", [4.0, 0.5])
def test_gamma_refit_uncertainty_reads_sigma_as_a_shape(shape):
    rng = np.random.default_rng(3)
    d = pl.DataFrame({"y": rng.gamma(shape, 2.0 / shape, 3000), "x": rng.normal(size=3000)})
    m = mb.gamlss({"mu": "y ~ bols(x)"}, d, family=mb.GammaLSS())
    u = m.predict_uncertainty(pl.DataFrame({"x": [0.0]}), output="polars")
    assert u["std"][0] == pytest.approx(2.0 / np.sqrt(shape), rel=0.15)


def test_student_t_refit_uncertainty():
    rng = np.random.default_rng(4)
    d = pl.DataFrame({"y": rng.standard_t(6, 1500), "x": rng.normal(size=1500)})
    m = mb.gamlss({"mu": "y ~ bols(x)"}, d, family=mb.StudentTLSS())
    u = m.predict_uncertainty(pl.DataFrame({"x": [0.0]}), output="polars")
    assert u["std"][0] == pytest.approx(np.sqrt(6 / 4), rel=0.2)


def test_predict_all_on_models_without_a_boosting_path():
    d = _frame()
    out = mb.predict_all(mb.gamlss({"mu": "y ~ bols(a)"}, d, family=mb.GaussianLSS()))
    assert {"y", "mu", "sigma"} <= set(out.columns) and len(out) == d.height
    m = mb.gam("y ~ bols(a)", d)
    np.testing.assert_allclose(mb.predict_all(m, d)["fitted"], m.predict(d))
    with pytest.raises(ValueError, match="mstop"):
        mb.predict_all(m, mstop=3)


def test_insights_finds_a_pure_interaction_and_not_noise():
    rng = np.random.default_rng(5)
    x = rng.uniform(-3, 3, (800, 3))
    d = pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]})
    found = mb.insights(d.with_columns(y=pl.Series(x[:, 0] * x[:, 1] + rng.normal(size=800))), "y")
    assert any(set(f.evidence.get("columns", ())) == {"a", "b"} for f in found)
    noise = mb.insights(d.with_columns(y=pl.Series(rng.normal(size=800))), "y")
    assert not any("no effect of any column alone" in f.finding for f in noise)


def test_insights_offset_removes_the_exposure_effect():
    rng = np.random.default_rng(6)
    n = 500
    days = np.exp(rng.normal(3, 0.8, n))
    x = rng.normal(size=n)
    d = pl.DataFrame({"events": rng.poisson(0.4 * days * np.exp(0.5 * x)), "x": x, "days": days})
    d = d.with_columns(log_days=pl.col("days").log())
    by_name = mb.insights(d, "events", offset="log_days")
    by_array = mb.insights(d.drop("log_days"), "events", offset=np.log(days))
    for found in (by_name, by_array):
        assert found
        text = " ".join(f.finding for f in found)
        assert "days" not in text and "overdispersed" not in text and "x" in text
    with pytest.raises(NotImplementedError, match="log-link"):
        mb.insights(d.with_columns(events=pl.col("x") * 1.5), "events", offset="log_days")


def test_gam_offset_by_column_name():
    rng = np.random.default_rng(7)
    days = np.exp(rng.normal(8, 0.5, 300))
    d = pl.DataFrame({"n": rng.poisson(days * 0.001), "x": rng.normal(size=300), "days": days})
    d = d.with_columns(log_days=pl.col("days").log())
    named = mb.gam("n ~ bols(x)", d, family="poisson", offset="log_days")
    array = mb.gam("n ~ bols(x)", d, family="poisson", offset=np.log(days))
    np.testing.assert_allclose(named.predict(d, offset="log_days", type="link"),
                               array.predict(d, offset=np.log(days), type="link"))
    with pytest.raises(ValueError, match="logarithm of the exposure"):
        mb.gam("n ~ bols(x)", d, family="poisson", offset="days")


def test_target_computed_from_predictors_is_named():
    rng = np.random.default_rng(8)
    trials = rng.integers(20, 200, 300)
    wins = rng.binomial(trials, 0.3)
    d = pl.DataFrame({"x": rng.normal(size=300), "wins": wins, "trials": trials,
                      "rate": wins / trials})
    note = _target_identity_note(d, "rate")
    assert "wins / trials" in note and "weights=data['trials']" in note
    assert _target_identity_note(d.drop("wins"), "rate") is None
    assert _target_identity_note(d, "rate", ["x", "trials"]) is None
    assert "linear function" in _target_identity_note(
        d.select("x", "rate", pct=pl.col("rate") * 100), "rate")
    with pytest.warns(RuntimeWarning, match="wins / trials"):
        model = mb.autofit(d, "rate", surrogate="none", include_tree=False, max_mstop=50)
    assert "wins / trials" in model.leakage_note
    # The suggested call fits.
    mb.gam("rate ~ bols(x)", d, family="binomial", weights=d["trials"].to_numpy())


def test_autofit_predict_warns_outside_the_response_range():
    rng = np.random.default_rng(9)
    x, z = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    keep = x + z < 1.0
    d = pl.DataFrame({"x": x[keep], "z": z[keep]})
    d = d.with_columns(y=3 * pl.col("x") + 3 * pl.col("z") + pl.Series(rng.normal(0, .05, d.height)))
    model = mb.autofit(d, "y", surrogate="none", include_tree=False, max_mstop=300)
    with pytest.warns(ExtrapolationWarning, match="1 of 2 predictions lie outside"):
        out = model.predict(pl.DataFrame({"x": [0.95, 0.4], "z": [0.95, 0.4]}))
    assert out[0] > 4
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExtrapolationWarning)
        model.predict(d)


def test_glmboost_names_aliased_columns():
    d = _frame().with_columns(fahrenheit=pl.col("a") * 1.8 + 32)
    with pytest.warns(UserWarning, match="a, fahrenheit"):
        mb.glmboost("y ~ a + b + fahrenheit", d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mb.glmboost("y ~ a + b + s", d)


def _counts(mean, seed=10, n=400):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    mu = mean * np.exp(0.5 * x)
    return pl.DataFrame({"y": rng.poisson(mu), "x": x}), mu


@pytest.mark.parametrize("mean", [40, 300])
@pytest.mark.parametrize("fit, formula", [(mb.gamboost, "y ~ bbs(x)"), (mb.glmboost, "y ~ x")])
def test_default_poisson_fit_follows_large_counts(fit, formula, mean):
    d, mu = _counts(mean)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = fit(formula, d, family=mb.Poisson())
    assert np.max(np.abs(np.log(m.predict(d, type="response") / mu))) < 0.25
    # Leaving control= out is the same fit as passing the default control.
    np.testing.assert_array_equal(
        m.risk_, fit(formula, d, family=mb.Poisson(), control=mb.boost_control()).risk_)


def test_staged_and_discover_follow_large_counts():
    d, mu = _counts(300)
    d = d.with_columns(z=pl.Series(np.random.default_rng(1).normal(size=d.height)))
    staged = mb.staged(d, "y", "bbs(x)", family=mb.Poisson())
    assert np.max(np.abs(np.log(staged.predict(d) / mu))) < 0.25
    found = mb.discover(d, "y", family=mb.Poisson(), spread=False, interactions=False)
    assert found.provenance["mean_step"] == "auto"


def test_gam_names_the_smoothness_arguments_it_does_not_read():
    d = _frame()
    with pytest.warns(UserWarning, match=r"no effect in bbs\(a, df=3\)\. .*knots="):
        mb.gam("y ~ bbs(a, df=3) + bbs(b)", d)
    with pytest.warns(UserWarning, match=r"no effect in bbs\(a, lambda=2\)"):
        mb.gamlss({"mu": "y ~ bbs(a, lambda=2)"}, d, family=mb.GaussianLSS())
    with pytest.warns(UserWarning, match="%X%"):
        mb.gam("y ~ bbs(a, df=3) %X% bbs(b, df=3)", d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mb.gam("y ~ bbs(a, knots=8) + bols(b)", d)


@pytest.mark.parametrize("fit", [mb.gam, mb.gamboost])
def test_indicator_by_without_a_main_term_warns(fit):
    d = _frame()
    with pytest.warns(UserWarning, match=r"fixed at zero where s is 0\. Add bbs\(a\)"):
        fit("y ~ bbs(a, by=s)", d)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*fixed at zero")
        fit("y ~ bbs(a) + bbs(a, by=s)", d)
        fit("y ~ bbs(a, by=b)", d)
        # Two indicators that cover every row leave no group without an effect.
        fit("y ~ bbs(a, by=s) + bbs(a, by=t)", d.with_columns(t=1 - pl.col("s")))
