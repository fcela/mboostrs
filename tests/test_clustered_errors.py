"""Standard errors that allow dependence within clusters."""
import pickle
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _shops(seed, shock=0.6, days=80, shops=20, family="gaussian"):
    rng = np.random.default_rng(seed)
    day, shop = np.tile(np.arange(days), shops), np.repeat(np.arange(shops), days)
    eta = (shock * rng.normal(size=days))[day] + 0.3 * rng.normal(size=shops)[shop]
    y = eta + rng.normal(size=day.size) if family == "gaussian" else rng.poisson(np.exp(2 + 0.5 * eta))
    return pl.DataFrame({"y": np.asarray(y, dtype=float), "day": day,
                         "shop": [f"s{k:02d}" for k in shop],
                         "daily": rng.normal(size=days)[day], "own": rng.normal(size=day.size)})


def _fit(data, formula="y ~ bols(daily) + bols(own) + brandom(shop)", **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = mb.gam(formula, data, **options)
    return fit, [str(w.message) for w in caught]


def _se(fit, column):
    return fit.coef().filter(pl.col("coefficient").str.starts_with(column))["se"][0]


def test_a_daily_column_gets_a_wider_error_and_a_row_level_one_does_not():
    data = _shops(1)
    fit, messages = _fit(data)
    wide = fit.clustered("day")
    np.testing.assert_allclose(wide.coef()["estimate"], fit.coef()["estimate"])
    assert _se(wide, "daily") > 1.7 * _se(fit, "daily")
    assert 0.7 < _se(wide, "own") / _se(fit, "own") < 1.4
    assert "clustered by day" in str(wide.summary())
    assert wide.tests["bols(daily)"]["p_value"] > fit.tests["bols(daily)"]["p_value"]
    before = fit.contrast("daily", 0.0, 1.0, data=data)
    after = wide.contrast("daily", 0.0, 1.0, data=data)
    assert after.estimate == pytest.approx(before.estimate) and after.se > 1.7 * before.se
    note, = [m for m in messages if "clustered" in m]
    assert "bols(daily) takes one value per day" in note and "own" not in note.split(" take")[0]
    again = pickle.loads(pickle.dumps(wide))
    assert _se(again, "daily") == _se(wide, "daily") and again.clusters == ("day",)


def test_no_warning_without_shared_shocks():
    assert not any("clustered" in m for seed in range(8) for m in _fit(_shops(seed, shock=0.0))[1])


def test_matches_the_formula_for_least_squares():
    data = _shops(3)
    fit, _ = _fit(data, "y ~ bols(daily) + bols(own)")
    x = np.column_stack([np.ones(data.height), data["daily"], data["own"]])
    y, day = data["y"].to_numpy(), data["day"].to_numpy()
    bread = np.linalg.inv(x.T @ x)
    left = y - x @ (bread @ x.T @ y)
    sums = np.array([(x * left[:, None])[day == k].sum(axis=0) for k in range(80)])
    cov = bread @ sums.T @ sums @ bread * 80 / 79
    np.testing.assert_allclose([_se(fit.clustered("day"), c) for c in ("daily", "own")],
                               np.sqrt(np.diag(cov))[1:], rtol=1e-6)


@pytest.mark.parametrize("family", ["poisson", "nbinomial"])
def test_counts_and_two_cluster_columns(family):
    fit, _ = _fit(_shops(4, family="poisson"), family=family)
    both = fit.clustered(["day", "shop"])
    assert both.clusters == ("day", "shop")
    assert _se(both, "daily") > 1.3 * _se(fit, "daily")
    assert np.all(np.linalg.eigvalsh(both.vcov()) > -1e-10)


def test_few_clusters_warn_and_bad_names_raise():
    data = _shops(5, shops=6)
    fit, _ = _fit(data)
    with pytest.warns(UserWarning, match="6 clusters"):
        fit.clustered("shop")
    with pytest.raises(ValueError, match="at least one"):
        fit.clustered([])
