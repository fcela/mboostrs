"""REML refits of a centered `%X%` tensor, with quantile margins and knot vectors."""

import warnings

import numpy as np
import pytest

import mboostrs as mb


def _truth(x, z):
    return 1.0 + 2.0 * x - z + 1.5 * x * z + np.sin(5 * x) * np.cos(4 * z)


def _data(n=500, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n) ** 1.3
    z = rng.uniform(0, 1, n)
    return {"x": x, "z": z, "y": _truth(x, z) + rng.normal(0, 0.1, n)}


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


TERMS = {
    "knots": "bbs(x, knots=8, center=TRUE) %X% bbs(z, knots=8, center=TRUE)",
    "quantile": ("bbs(x, knots=8, knot_placement='quantile', center=TRUE) %X% "
                 "bbs(z, knots=8, knot_placement='quantile', center=TRUE)"),
    "positions": ("bbs(x, knots=c(0.05, 0.2, 0.5, 0.8), center=TRUE) %X% "
                  "bbs(z, knots=c(0.1, 0.3, 0.6, 0.9), center=TRUE)"),
}


def _polynomial_share(refit_prediction, data):
    surface = refit_prediction - refit_prediction.mean()
    design = np.column_stack(
        [np.ones(len(surface)), data["x"], data["z"], data["x"] * data["z"]])
    beta = np.linalg.lstsq(design, surface, rcond=None)[0]
    return np.sum((design @ beta) ** 2) / np.sum(surface**2)


def _assert_orthogonal(kind, prediction, data):
    """The refit surface has no component along 1, x, z and x z over the rows.

    Knots given as positions keep the difference penalty, whose unpenalized
    functions are linear in the coefficient index, not in x, when the knots
    are unequally spaced; the orthogonality then holds for those functions,
    which `test_bbs_knot_positions` checks, not for x itself.
    """
    if kind != "positions":
        assert _polynomial_share(prediction, data) < 1e-8


@pytest.mark.parametrize("kind", sorted(TERMS))
def test_gam_refit_of_a_centered_tensor(kind):
    data = _data()
    model = _quiet(mb.gamboost, "y ~ " + TERMS[kind], data=data,
                   control=mb.boost_control(100, 0.2))
    refit = _quiet(mb.gam_refit, model, which="all")
    fitted = np.asarray(refit.predict(data))
    # Rows handed over as new data, in another order, predict the same values.
    order = np.random.default_rng(0).permutation(len(fitted))
    shuffled = {k: np.array(v)[order] for k, v in data.items()}
    np.testing.assert_allclose(np.asarray(refit.predict(shuffled)), fitted[order], atol=1e-10)
    # The surface is orthogonal over the training rows to 1, x, z and x z.
    _assert_orthogonal(kind, fitted, data)
    # The stored map is the one the design used: on new rows the refit agrees
    # with the boosted fit of the same centered term.
    fresh = _data(300, seed=9)
    refit_new = np.asarray(refit.predict(fresh))
    boosted_new = np.asarray(model.predict(newdata=fresh))
    assert np.corrcoef(refit_new, boosted_new)[0, 1] > 0.6


@pytest.mark.parametrize("kind", sorted(TERMS))
def test_gamlss_refit_of_a_centered_tensor(kind):
    data = _data()
    model = _quiet(mb.gamboostLSS, {"mu": "y ~ " + TERMS[kind], "sigma": "y ~ bbs(z)"},
                   data=data, families=mb.GaussianLSS(), control=mb.boost_control(mstop=100))
    refit = _quiet(mb.gamlss_refit, model, which="all")
    mu = np.asarray(refit.predict(data, parameter="mu"))
    order = np.random.default_rng(1).permutation(len(mu))
    shuffled = {k: np.array(v)[order] for k, v in data.items()}
    np.testing.assert_allclose(np.asarray(refit.predict(shuffled, parameter="mu")),
                               mu[order], atol=1e-10)
    _assert_orthogonal(kind, mu, data)


SPATIAL = "bspatial(x, z, knots=8, center=TRUE)"


def test_gam_refit_of_a_centered_bspatial():
    data = _data()
    model = _quiet(mb.gamboost, "y ~ " + SPATIAL, data=data, control=mb.boost_control(100, 0.2))
    fitted = np.asarray(_quiet(mb.gam_refit, model, which="all").predict(data))
    assert _polynomial_share(fitted, data) < 1e-8
    plain = _quiet(mb.gamboost, "y ~ bspatial(x, z, knots=8)", data=data,
                   control=mb.boost_control(100, 0.2))
    uncentered = np.asarray(_quiet(mb.gam_refit, plain, which="all").predict(data))
    assert _polynomial_share(uncentered, data) > 1e-3
    assert np.max(np.abs(fitted - uncentered)) > 1e-3


def test_gamlss_refit_of_a_centered_bspatial():
    data = _data()

    def refit(term):
        model = _quiet(mb.gamboostLSS, {"mu": "y ~ " + term, "sigma": "y ~ bbs(z)"},
                       data=data, families=mb.GaussianLSS(), control=mb.boost_control(mstop=100))
        return np.asarray(_quiet(mb.gamlss_refit, model, which="all")
                          .predict(data, parameter="mu"))

    centered = refit(SPATIAL)
    uncentered = refit("bspatial(x, z, knots=8)")
    assert _polynomial_share(centered, data) < 1e-8
    assert _polynomial_share(uncentered, data) > 1e-3
    assert np.max(np.abs(centered - uncentered)) > 1e-3
