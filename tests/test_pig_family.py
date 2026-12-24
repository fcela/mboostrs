"""Poisson-inverse Gaussian fits, and its numbers are the ones PIG claims.

P4.1 item 1: "Implement the exact PIG negative log-likelihood and gradients
with a tested modified-Bessel kernel; keep PIG fitting rejected until finite
differences, density normalization, simulation recovery, and R parity pass."

What was there approximated the mu gradient as `y - mu` — the Poisson one,
with a comment saying so — and computed the risk as a Poisson negative
log-likelihood outright. Both ran and produced numbers, so a fit would have
converged to the wrong model quietly; `check_y` refusing every response was
the only thing keeping that off the road.

The density is now exact. `K_{y-1/2}` has a closed form at half-integer
orders and an exact three-term recurrence, run in logs because it overflows a
double for a count of a few hundred at a small argument — which a PIG fit on
count data reaches. Both gradients follow `gamlss.dist`'s own algebra, which
writes them in terms of one quantity: `ty = (mu/(alpha sigma))
K_{y+1/2}(alpha)/K_{y-1/2}(alpha)`.

The kernel, the density and the gradients are checked in Rust, where they
live, against `gamlss.dist` 6.1-1 and against a finite difference of the risk
— see `mod pig_contract` in `crates/mboostrs-core/src/lss.rs`. This file
checks the Python frontend: that a fit runs, recovers what it was simulated
from, and lands near R's maximum likelihood.
"""

import warnings

import numpy as np
import pytest

import mboostrs as mb

N = 3000
TRUE_INTERCEPT = 0.5
TRUE_SLOPE = 0.6
TRUE_SIGMA = 0.8


@pytest.fixture(scope="module")
def simulated():
    """PIG is a Poisson mixed over an inverse Gaussian of mean 1, so it can be
    drawn without the density: mix, then draw counts."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=N)
    mu = np.exp(TRUE_INTERCEPT + TRUE_SLOPE * x)
    rate = rng.wald(mean=1.0, scale=1.0 / TRUE_SIGMA, size=N) * mu
    return {"x": x, "y": rng.poisson(rate).astype(float)}, mu


@pytest.fixture(scope="module")
def fitted(simulated):
    data, _ = simulated
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.glmboostLSS("y ~ x", data, family=mb.PIGLSS(),
                              control=mb.boost_control(2000, 0.1))


def test_it_fits_at_all(fitted):
    """It did not: `check_y` refused every response with "PIGLSS is not yet
    implemented (requires Bessel K function)"."""
    assert set(fitted.fitted()) == {"mu", "sigma"}
    for values in fitted.fitted().values():
        assert np.all(np.isfinite(values))


def test_it_recovers_what_it_was_simulated_from(fitted, simulated):
    _, mu_true = simulated
    mu_hat = np.exp(fitted.fitted()["mu"])
    sigma_hat = np.exp(fitted.fitted()["sigma"])
    assert np.corrcoef(np.log(mu_hat), np.log(mu_true))[0, 1] > 0.99
    assert float(mu_hat.mean()) == pytest.approx(float(mu_true.mean()),
                                                 rel=0.05)
    assert float(sigma_hat.mean()) == pytest.approx(TRUE_SIGMA, rel=0.1)


def test_a_boosted_fit_lands_near_r_maximum_likelihood(fitted):
    """`gamlss(y ~ x, sigma.formula = ~1, family = PIG())` on the same 3,000
    rows gives mu = (0.5073, 0.5763) and sigma = 0.8163.

    Boosting and maximum likelihood do not agree exactly — shrinkage is the
    point of the former — so this is a tolerance, not a parity claim. The
    numerics are verified against `gamlss.dist` in Rust.
    """
    slope = fitted.coef()["mu"]["x"]
    assert slope == pytest.approx(0.5763, abs=0.05)
    sigma = float(np.exp(fitted.fitted()["sigma"]).mean())
    assert sigma == pytest.approx(0.8163, abs=0.05)


def test_it_is_not_the_poisson_it_used_to_approximate(simulated):
    """The old gradient was the Poisson one. On overdispersed counts the two
    families disagree about sigma by construction, so a fit that still
    matched Poisson would mean the approximation is back."""
    data, _ = simulated
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        poisson = mb.glmboostLSS("y ~ x", data, family=mb.PoissonLSS(),
                                 control=mb.boost_control(2000, 0.1))
        pig = mb.glmboostLSS("y ~ x", data, family=mb.PIGLSS(),
                             control=mb.boost_control(2000, 0.1))
    variance_ratio = float(data["y"].var() / data["y"].mean())
    assert variance_ratio > 2, "the fixture should be overdispersed"
    assert not np.allclose(np.exp(pig.fitted()["mu"]),
                           np.exp(poisson.fitted()["mu"]), rtol=1e-3)


def test_a_non_count_response_is_refused_by_name(simulated):
    data, _ = simulated
    broken = dict(data)
    broken["y"] = data["y"].copy()
    broken["y"][0] = 1.5
    with pytest.raises(ValueError, match="whole count"):
        mb.glmboostLSS("y ~ x", broken, family=mb.PIGLSS(),
                       control=mb.boost_control(20, 0.1))


def test_the_ledger_no_longer_says_the_gradient_is_approximate():
    row = next(r for r in mb.family_capabilities(as_frame=False)
               if r["name"] == "PIGLSS")
    assert row["fit"] == "yes"
    assert row["known_deviation"] == ""
    assert "Bessel" in row["notes"]
    assert row["python_fit_status"] == "smoke", (
        "the numerics are verified in Rust; the Python frontend's own "
        "evidence is a simulation recovery against R's MLE, which is a "
        "tolerance rather than a parity claim")


def test_cvrisk_runs_on_a_pig_fit(fitted):
    """It was `unsupported` in the ledger because fitting was."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fitted.cvrisk(B=3, seed=1)
    assert np.all(np.isfinite(np.asarray(result.risk_matrix)))


# ─── The distribution itself (issue #270) ───────────────────────────


#: gamlss.dist 6.1-1: dPIG, pPIG and qPIG at mu = 4, sigma = 0.7.
_R_PIG = {
    "y": [0.0, 3.0, 80.0],
    "pmf": [1.0629946543549094e-01, 1.3642885940535374e-01, 1.1371084679929998e-08],
    "cdf": [1.0629946543549094e-01, 5.7219197168741309e-01, 9.9999994285364768e-01],
}


def test_mass_cdf_and_quantile_match_gamlss_dist():
    family = mb.PIGLSS()
    params = {"mu": 4.0, "sigma": 0.7}
    np.testing.assert_allclose(family.pmf(_R_PIG["y"], params), _R_PIG["pmf"], rtol=1e-11)
    np.testing.assert_allclose(family.cdf(_R_PIG["y"], params), _R_PIG["cdf"], rtol=1e-12)
    np.testing.assert_array_equal(family.quantile([0.1, 0.5, 0.99], params), [0, 3, 18])


@pytest.mark.parametrize("mu, sigma", [(0.05, 0.3), (4.0, 0.7), (4.0, 1e-7), (60.0, 1.0)])
def test_mass_has_the_documented_moments(mu, sigma):
    family = mb.PIGLSS()
    y = np.arange(0.0, 6_000.0 if mu > 10 else 400.0)
    mass = family.pmf(y, {"mu": mu, "sigma": sigma})
    assert mass.sum() == pytest.approx(1.0, abs=1e-9)
    assert (y * mass).sum() == pytest.approx(mu, rel=1e-8)
    assert ((y - mu) ** 2 * mass).sum() == pytest.approx(mu + sigma * mu**2, rel=1e-7)


def test_quantile_is_the_smallest_count_reaching_the_probability():
    family = mb.PIGLSS()
    mu, sigma = np.meshgrid([0.2, 3.0, 40.0], [0.1, 2.0])
    params = {"mu": mu.ravel()[:, None], "sigma": sigma.ravel()[:, None]}
    p = np.array([[0.01, 0.3, 0.5, 0.95, 0.9999]])
    q = family.quantile(p, params)
    assert q.shape == (6, 5)
    assert np.all(family.cdf(q, params) >= p * (1 - 1e-13))
    assert np.all(family.cdf(q - 1, params) < p)


def test_values_outside_the_support_and_at_the_extremes():
    family = mb.PIGLSS()
    params = {"mu": 4.0, "sigma": 0.7}
    np.testing.assert_array_equal(family.pdf([-1.0, 1.5, 1e9], params), 0.0)
    np.testing.assert_array_equal(family.cdf([-1.0, -0.5], params), 0.0)
    np.testing.assert_allclose(family.cdf([1e9, np.inf], params), 1.0, rtol=1e-12)
    assert family.cdf(3.7, params) == family.cdf(3.0, params)
    with pytest.raises(ValueError, match="non-negative integer"):
        family.pmf(1.5, params)
    for bad in ({"mu": 0.0, "sigma": 1.0}, {"mu": 1.0, "sigma": -1.0}):
        for call, args in ((family.pdf, (1.0, bad)), (family.cdf, (1.0, bad)),
                           (family.quantile, (0.5, bad)), (family.simulate, (bad,))):
            with pytest.raises(ValueError, match="mu and sigma to be positive"):
                call(*args)


def test_simulated_counts_follow_the_mass():
    family = mb.PIGLSS()
    params = {"mu": 4.0, "sigma": 0.7}
    draws = family.simulate(params, rng=np.random.default_rng(1), size=200_000)
    observed = np.bincount(draws, minlength=12)[:12] / draws.size
    np.testing.assert_allclose(observed, family.pmf(np.arange(12.0), params), atol=0.004)


def test_every_lss_family_exposes_its_distribution():
    """A family without these cannot be scored, checked or simulated from."""
    names = [n for n in dir(mb) if n.endswith("LSS") and isinstance(getattr(mb, n), type)]
    missing = {
        (n, m) for n in names for m in ("pdf", "cdf", "quantile", "simulate", "mean")
        if not hasattr(getattr(mb, n), m)
    }
    # The Dirichlet response is a composition: it has a mean per component and
    # no scalar CDF or quantile. The Box-Cox families' mu is not their mean.
    assert missing == {("DirichletLSS", "cdf"), ("DirichletLSS", "quantile"),
                       ("DirichletLSS", "mean"), ("BCCGLSS", "mean")}


@pytest.mark.parametrize("name, params", [
    ("BCCGLSS", {"mu": 3.0, "sigma": 0.3, "nu": 0.5}),
    ("GumbelLSS", {"mu": 1.0, "sigma": 2.0}),
    ("InverseGaussianLSS", {"mu": 2.0, "sigma": 0.5}),
    ("JSULSS", {"mu": 1.0, "sigma": 2.0, "nu": 0.5, "tau": 2.0}),
    ("LogLogLSS", {"mu": 1.0, "sigma": 0.4}),
    ("LogNormalLSS", {"mu": 1.0, "sigma": 0.4}),
    ("LogisticLSS", {"mu": 1.0, "sigma": 0.4}),
    ("Pareto2LSS", {"mu": 2.0, "sigma": 3.0}),
    ("WeibullLSS", {"mu": 1.0, "sigma": 0.4}),
    ("ZeroAdjustedGammaLSS", {"mu": 2.0, "sigma": 0.6, "nu": 0.3}),
    ("ZeroAdjustedPoissonLSS", {"mu": 2.0, "sigma": 0.3}),
])
def test_simulated_values_follow_the_cdf(name, params):
    family = getattr(mb, name)()
    draws = family.simulate(params, rng=np.random.default_rng(3), size=20_000)
    assert draws.shape == (20_000,)
    for q in np.quantile(draws, [0.1, 0.5, 0.9]):
        assert np.mean(draws <= q) == pytest.approx(float(family.cdf(q, params)), abs=0.015)
    per_row = {k: np.full(5, v) for k, v in params.items()}
    assert family.simulate(per_row, rng=np.random.default_rng(3)).shape == (5,)


def test_known_variance_family_draws_with_the_total_variance():
    draws = mb.GaussianKnownVarLSS().simulate(
        {"mu": 1.0, "sigma": 1.5}, 4.0, rng=np.random.default_rng(3), size=100_000)
    assert draws.mean() == pytest.approx(1.0, abs=0.04)
    assert draws.std() == pytest.approx(2.5, abs=0.03)
