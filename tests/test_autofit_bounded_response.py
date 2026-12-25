"""Family selection for responses that a Gaussian mean can leave, and the
warnings for shapes that no candidate family represents."""
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _inv_logit(v):
    return 1.0 / (1.0 + np.exp(-v))


def _frame(shape, n=600, seed=3):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=(2, n))
    if shape in ("proportion", "rate"):
        mean = _inv_logit(-0.2 + 1.3 * x1 - 0.9 * x2)
        trials = rng.integers(5, 40, n)
        y = rng.beta(8 * mean, 8 * (1 - mean)) if shape == "proportion" else rng.binomial(trials, mean) / trials
        return pl.DataFrame({"x1": x1, "x2": x2, "y": y}), mean, trials.astype(float)
    if shape == "amounts":
        mean = np.exp(-0.5 + 0.7 * x1 - 0.5 * x2)
        events = rng.poisson(mean)
        y = np.array([rng.gamma(k, 1.0) if k else 0.0 for k in events])
    elif shape == "rating":
        y = np.digitize(0.9 * x1 - 0.6 * x2 + rng.normal(size=n), [-1.5, -0.5, 0.5, 1.5]) + 1
        mean = None
    else:
        mean = np.exp(1.0 + 0.5 * x2)
        y = rng.negative_binomial(1.5, 1.5 / (1.5 + mean))
        if shape == "zero_inflated":
            y = np.where(rng.random(n) < _inv_logit(-0.2 - 0.9 * x1), 0, y)
    return pl.DataFrame({"x1": x1, "x2": x2, "y": y}), mean, None


def _fit(df, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mb.autofit(df, "y", surrogate="none", seed=0, **kwargs)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("shape, family", [
    ("proportion", "Binomial"), ("rate", "Binomial"), ("amounts", "Poisson")])
def test_a_bounded_response_gets_a_mean_inside_its_bounds(shape, family):
    df, mean, trials = _frame(shape)
    kwargs = {"weights": trials} if shape == "rate" else {}
    model, _ = _fit(df, **kwargs)
    gauss, _ = _fit(df, family="gaussian", **kwargs)
    assert type(model.family).__name__ == family
    assert model.family_evidence.metric_name == "oof_rmse"
    pred = np.asarray(model.predict(df))
    assert pred.min() >= 0.0
    assert family == "Poisson" or pred.max() <= 1.0
    error = np.mean((pred - mean) ** 2)
    assert error < np.mean((np.asarray(gauss.predict(df)) - mean) ** 2)
    assert model.positive_label is None


def test_an_explicit_binomial_family_takes_proportions():
    df, mean, _ = _frame("proportion")
    model, _ = _fit(df, family=mb.Binomial())
    assert np.corrcoef(np.asarray(model.predict(df)), mean)[0, 1] > 0.97


def test_an_ordered_rating_gets_a_proportional_odds_model():
    df = _frame("rating")[0]
    model, _ = _fit(df)
    assert model.family_evidence.chosen == "PropOdds"
    assert model.levels == (1, 2, 3, 4, 5)
    prob = model.predict(df, type="probability")
    assert prob.shape == (df.height, 5)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0)
    np.testing.assert_allclose(model.predict(df), prob @ np.arange(1.0, 6.0))


@pytest.mark.parametrize("shape, reported", [("zero_inflated", True), ("counts", False)])
def test_excess_zeros_are_reported_only_when_present(shape, reported):
    model, messages = _fit(_frame(shape, n=2000)[0])
    assert ("ZINBLSS" in model.family_evidence.limitation) is reported
    assert any("ZINBLSS" in m for m in messages) is reported


def _coverage_by_third(noise, n=1200):
    rng = np.random.default_rng(11)

    def draw(rows):
        x, z = rng.normal(size=(2, rows))
        return pl.DataFrame({"x": x, "z": z, "y": 2 * x + noise(z) * rng.normal(size=rows)})

    test = draw(6000)
    model = mb.autofit(draw(n), "y", surrogate="none", seed=0)
    unc = model.predict_uncertainty(test)
    y, z = test["y"].to_numpy(), test["z"].to_numpy()
    inside = (unc["pred_lower"].to_numpy() <= y) & (y <= unc["pred_upper"].to_numpy())
    third = np.digitize(z, np.quantile(z, [1 / 3, 2 / 3]))
    return [inside[third == k].mean() for k in range(3)], unc


@pytest.mark.filterwarnings("ignore")
def test_default_interval_follows_the_noise_level():
    cover, unc = _coverage_by_third(lambda z: 0.5 + 2.5 * _inv_logit(2 * z))
    assert min(cover) > 0.84 and max(cover) < 0.96
    assert unc["aleatoric"].max() > 2.5 * unc["aleatoric"].min()


@pytest.mark.filterwarnings("ignore")
def test_default_interval_keeps_a_constant_width_under_constant_noise():
    cover, unc = _coverage_by_third(np.ones_like)
    assert min(cover) > 0.86
    assert unc["aleatoric"].max() == pytest.approx(unc["aleatoric"].min())


@pytest.mark.filterwarnings("ignore")
def test_interval_of_a_mean_only_family_names_the_family_to_fit():
    model, _ = _fit(_frame("amounts")[0])
    with pytest.raises(NotImplementedError, match="ZeroAdjustedGammaLSS"):
        model.prediction_interval(_frame("amounts")[0])


def test_heavy_tails_are_reported():
    rng = np.random.default_rng(2)
    x = rng.normal(size=800)
    _, messages = _fit(pl.DataFrame({"x": x, "y": x + rng.standard_t(3, 800)}))
    assert any("StudentTLSS" in m for m in messages)


@pytest.mark.filterwarnings("ignore")
def test_grouped_summary_says_which_error_the_cv_risk_is():
    rng = np.random.default_rng(2)
    store = np.repeat(np.arange(40), 15)
    x = rng.normal(size=600)
    df = pl.DataFrame({"x": x, "store": store, "y": x + rng.normal(size=40)[store] + rng.normal(size=600)})
    model = mb.autofit(df, "y", groups="store", surrogate="none", seed=0)
    assert "the CV risk is the error on new groups" in model.summary()


@pytest.mark.parametrize("agreement, reported", [((0.92, 0.82), True), ((0.88, 0.88), False)])
def test_a_predictor_that_works_differently_by_group_is_reported(agreement, reported):
    rng = np.random.default_rng(7)
    parts = []
    for site, agree in zip("AB", agreement, strict=True):
        x = rng.normal(size=600)
        y = (rng.random(600) < _inv_logit(x)).astype(int)
        copy = np.where(rng.random(600) < agree, y, 1 - y).astype(float)
        parts.append(pl.DataFrame({"x": x, "copy": copy, "site": [site] * 600, "y": y}))
    model, messages = _fit(pl.concat(parts), groups="site")
    assert (model.stability_note is not None) is reported
    assert any("'copy' is strongly associated" in m for m in messages) is reported
    assert ("Stability across groups:" in model.summary()) is reported
