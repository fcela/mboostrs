"""Calls that used to return a wrong answer or an unexplained error."""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def rate_data():
    rng = np.random.default_rng(80)
    x = rng.normal(size=400)
    exposure = np.exp(rng.normal(0, 0.5, 400)) * 20
    y = rng.poisson(exposure * np.exp(-0.5 + 0.4 * x))
    return pl.DataFrame({"x": x, "exposure": exposure, "y": y})


def test_gam_fitted_with_an_offset_needs_one_to_predict(rate_data):
    log_exposure = np.log(rate_data["exposure"].to_numpy())
    fit = mb.gam("y ~ bbs(x)", rate_data, family="poisson", offset=log_exposure)
    for call in ({}, {"type": "response"}, {"type": "response", "interval": True}):
        with pytest.raises(ValueError, match="needs offset="):
            fit.predict(rate_data, **call)
    mean = fit.predict(rate_data, type="response", offset=log_exposure)
    assert np.mean(mean) == pytest.approx(rate_data["y"].mean(), rel=1e-6)
    rate = fit.predict(rate_data, type="response", offset=0)
    np.testing.assert_allclose(rate * rate_data["exposure"].to_numpy(), mean, rtol=1e-10)


def test_refit_of_a_boosted_logistic_model_uses_the_whole_offset():
    rng = np.random.default_rng(0)
    x, offset = rng.normal(size=(2, 3000))
    truth = 1 / (1 + np.exp(-(0.5 * x + 2 * offset)))
    data = pl.DataFrame({"x": x, "y": (rng.random(3000) < truth).astype(float)})
    boosted = mb.gamboost("y ~ bols(x)", data, family=mb.Binomial(), offset=offset,
                          control=mb.boost_control(mstop=500))
    refit = mb.gam_refit(boosted)
    np.testing.assert_allclose(refit.predict(data, type="response", offset=offset),
                               boosted.predict(type="response"), atol=0.01)


def test_gam_without_an_offset_predicts_without_one(rate_data):
    fit = mb.gam("y ~ bbs(x)", rate_data, family="poisson")
    assert np.all(fit.predict(rate_data, type="response") > 0)


def test_heteroscedasticity_reads_a_gam_fit():
    rng = np.random.default_rng(0)
    level = rng.uniform(10, 200, 300)
    data = pl.DataFrame({"level": level, "y": 12 + 0.85 * level + rng.normal(0, 0.05 * level)})
    result = mb.heteroscedasticity(mb.gam("y ~ bols(level)", data))
    assert result["t"] > 5
    assert result["tested_columns"] == ["level"]
    boosted = mb.gamboost("y ~ bols(level)", data, control=mb.boost_control(mstop=500))
    assert result["slope"] == pytest.approx(mb.heteroscedasticity(boosted, data)["slope"], rel=0.05)


def test_heteroscedasticity_refuses_a_poisson_gam(rate_data):
    with pytest.raises(ValueError, match="fitted with Poisson"):
        mb.heteroscedasticity(mb.gam("y ~ bbs(x)", rate_data, family="poisson"))


def test_insights_takes_a_text_column_with_many_levels():
    rng = np.random.default_rng(1)
    clinic = rng.integers(0, 24, 600)
    x = rng.normal(size=600)
    data = pl.DataFrame({"clinic": [f"c{k:02d}" for k in clinic], "x": x,
                         "y": rng.normal(0, 2, 24)[clinic] + x + rng.normal(size=600)})
    found = [finding.finding for finding in mb.insights(data, "y")]
    assert any("brandom(clinic)" in text for text in found)


@pytest.mark.parametrize("family", [mb.WeibullLSS, mb.LogNormalLSS, mb.LogLogLSS])
@pytest.mark.parametrize("shape", [0.3, 0.8, 1.5])
def test_time_families_fit_a_plain_positive_response(family, shape):
    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    data = pl.DataFrame({"x": x, "y": np.exp(0.5 + 0.4 * x) * rng.weibull(shape, 500)})
    formulas = {"mu": "y ~ bols(x)", "sigma": "y ~ 1"}
    boosted = mb.gamboostLSS(formulas, data, family=family(),
                             control=mb.boost_control(mstop=30))
    assert np.all(np.isfinite(boosted.risk))
    fit = mb.gamlss(formulas, data, family=family())
    parameters = fit.predict(data, type="response")
    assert all(np.all(np.isfinite(value)) for value in parameters.values())
    if family is mb.WeibullLSS:
        assert np.median(parameters["sigma"]) == pytest.approx(1 / shape, rel=0.12)


def test_gamlss_names_the_rows_a_positive_family_cannot_take():
    data = pl.DataFrame({"x": [0.1, 0.2, 0.3], "y": [1.0, 0.0, 2.0]})
    with pytest.raises(ValueError, match="needs a positive response"):
        mb.gamlss({"mu": "y ~ bols(x)"}, data, family=mb.WeibullLSS())


@pytest.mark.parametrize("family", [mb.BCTLSS, mb.BCPELSS])
def test_box_cox_location_stays_positive(family):
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    mu = np.exp(0.8 - 0.6 * x)
    y = family().simulate({"mu": mu, "sigma": np.full(600, 0.3), "nu": np.full(600, 0.2),
                           "tau": np.full(600, 5.0)}, rng=np.random.default_rng(4))
    data = pl.DataFrame({"x": x, "y": y})
    fit = mb.gamlss({"mu": "y ~ bols(x)"}, data, family=family())
    far = pl.DataFrame({"x": [2.0, 5.0]})
    predicted = fit.predict(far, parameter="mu", type="response", extrapolation="allow")
    np.testing.assert_allclose(predicted, np.exp(0.8 - 0.6 * far["x"].to_numpy()), rtol=0.25)


@pytest.mark.parametrize("family", [mb.BCTLSS, mb.BCPELSS])
def test_box_cox_link_survives_saving_and_old_objects_keep_theirs(family, tmp_path):
    rng = np.random.default_rng(6)
    x = rng.normal(size=120)
    data = {"x": x, "y": np.exp(0.5 + 0.2 * x + 0.2 * rng.normal(size=120))}
    for link in ("log", "identity"):
        model = mb.glmboostLSS("y ~ x", data, families=family(mu_link=link),
                               control=mb.boost_control(10))
        path = tmp_path / f"{link}.json"
        mb.save_model(model, path)
        loaded = mb.load_model(path)
        np.testing.assert_allclose(loaded.predict(newdata=data, parameter="mu", type="response"),
                                   model.predict(newdata=data, parameter="mu", type="response"))
    old = family.__new__(family)
    old.__setstate__({"stabilization": "L2"})
    assert old.mu_link == "identity"
    with pytest.raises(ValueError, match="mu_link"):
        family(mu_link="sqrt")


def test_gamlss_recovers_from_a_scale_that_collapses():
    """Started from light smoothing, the search on these data follows the
    scale to zero at a few rows; a start at heavier smoothing converges."""
    rng = np.random.default_rng(1)
    n = 900
    x = rng.normal(size=(n, 7))
    mu = np.exp(0.6 + 0.5 * np.tanh(x[:, 0]) + 0.3 * x[:, 1])
    shape = np.exp(0.7 + 0.4 * np.abs(x[:, 3]) - 0.3 * x[:, 4])
    zero = rng.random(n) < 1 / (1 + np.exp(1 + 0.6 * x[:, 2]))
    data = pl.DataFrame({f"x{i + 1}": x[:, i] for i in range(7)}
                        | {"y": np.where(zero, 0, rng.gamma(shape, mu / shape))})
    fit = mb.gamlss({"mu": "y ~ bbs(x1) + bbs(x2)",
                     "sigma": "y ~ bbs(x4) + bbs(x5) + bbs(x6) + bbs(x7)",
                     "nu": "y ~ bbs(x3)"}, data, family=mb.ZeroAdjustedGammaLSS())
    assert fit.convergence["converged"]
    assert fit.predict(data, parameter="sigma", type="response").min() > 0.1


def test_gamlss_warns_when_its_search_does_not_converge(monkeypatch):
    from mboostrs import direct_gam

    rng = np.random.default_rng(2)
    x = rng.normal(size=100)
    data = pl.DataFrame({"x": x, "y": x + rng.normal(size=100)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mb.gamlss({"mu": "y ~ bbs(x)"}, data)

    original = direct_gam._rust.gamlss_refit_core

    class Failed:
        def __init__(self, core):
            self._core = core

        def __getattr__(self, name):
            return getattr(self._core, name)

        def convergence(self):
            return {**self._core.convergence(), "converged": False, "stop_reason": "no_descent"}

    monkeypatch.setattr(direct_gam._rust, "gamlss_refit_core",
                        lambda *a, **k: Failed(original(*a, **k)))
    with pytest.warns(RuntimeWarning, match="gamlss's smoothing-parameter iteration did not"):
        mb.gamlss({"mu": "y ~ bbs(x)"}, data)
