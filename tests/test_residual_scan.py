"""scan_residuals: structure left in the residuals of a fitted model."""
import datetime as dt

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    shops, days = 24, 200
    start = dt.date(2024, 1, 1)
    d = pl.DataFrame({
        "shop": np.repeat([f"s{k:02d}" for k in range(shops)], days),
        "date": [start + dt.timedelta(days=k) for k in range(days)] * shops,
        "promo": rng.choice([0.0, 10.0, 20.0], shops * days, p=[0.7, 0.2, 0.1]),
        "a": rng.normal(size=shops * days), "b": rng.normal(size=shops * days),
        "ads": rng.normal(size=shops * days),
        "place": np.repeat(rng.choice(["mall", "street"], shops), days),
    })
    promo = d["promo"].to_numpy().reshape(shops, days)
    before = np.concatenate([np.zeros((shops, 2)), promo[:, :-2]], axis=1).ravel()
    sat = d["date"].dt.weekday().to_numpy() == 6
    shifted = d["shop"].is_in(["s04", "s11"]).to_numpy() & (d["date"] >= dt.date(2024, 5, 1)).to_numpy()
    y = (0.02 * d["promo"].to_numpy() + 0.3 * d["a"].to_numpy() * d["b"].to_numpy() + 0.5 * sat
         - 0.02 * before - 0.6 * shifted + rng.normal(0, 0.3, d.height))
    return d.with_columns(y=y)


def test_finds_the_planted_structures_and_nothing_else(panel):
    fit = mb.gam("y ~ bols(promo)", panel)
    scan = mb.scan_residuals(fit, panel, groups="shop", time="date")
    found = {(r.kind, *sorted(r.columns)) for r in scan}
    assert found == {("pair", "a", "b"), ("column", "date_weekday"), ("lag", "promo"),
                     ("group shift",)}
    assert next(r for r in scan if r.kind == "lag").detail["lag"] == 2
    event, = next(r for r in scan if r.kind == "group shift").detail["events"]
    assert set(event["labels"]) == {"s04", "s11"}
    assert abs((event["date"] - dt.date(2024, 5, 1)).days) <= 3
    assert "s04" in str(scan) and "compare_specifications" in str(scan)


def test_specifications_run_and_lower_the_risk(panel):
    fit = mb.gam("y ~ bols(promo)", panel)
    scan = mb.scan_residuals(fit, panel, groups="shop", time="date")
    data = scan.add_columns(panel)
    specs = scan.specifications(12, cumulative=True)
    best = list(specs)[-1]
    before = np.mean(np.asarray(fit.residuals()) ** 2)
    after_fit = mb.gam(f"y ~ {specs[best]}", data)
    assert np.mean(np.asarray(after_fit.residuals()) ** 2) < 0.6 * before
    assert not mb.scan_residuals(after_fit, data, groups="shop", time="date", exclude=[
        c for c in data.columns if c not in panel.columns])


def test_residuals_of_another_model_and_no_panel(panel):
    y = panel["y"].to_numpy()
    scan = mb.scan_residuals(y - y.mean(), panel.drop("y"), exclude=["shop", "date"])
    assert ("a", "b") in {tuple(sorted(r.columns)) for r in scan}
    with pytest.raises(ValueError, match="fitted formula model"):
        scan.specifications()


def test_noise_and_bad_input(panel):
    noise = np.random.default_rng(8).normal(size=panel.height)
    scan = mb.scan_residuals(noise, panel, response="y", groups="shop", time="date")
    assert not scan
    assert "No structure" in str(scan)
    with pytest.raises(ValueError, match="names no column"):
        mb.scan_residuals(noise, panel, groups="store")
    with pytest.raises(ValueError, match="rows of data"):
        mb.scan_residuals(noise[:-1], panel)
    with pytest.raises(ValueError, match="more than one row"):
        mb.scan_residuals(noise, panel, response="y", groups="place", time="date")


def test_binary_outcome(panel):
    rng = np.random.default_rng(5)
    p = 1 / (1 + np.exp(-(0.8 * panel["a"] * panel["b"]).to_numpy()))
    d = panel.with_columns(won=(rng.random(panel.height) < p).astype(float)).drop("y")
    fit = mb.gam("won ~ bols(ads)", d, family=mb.Binomial())
    scan = mb.scan_residuals(fit, d, groups="shop", time="date")
    assert [tuple(sorted(r.columns)) for r in scan] == [("a", "b")]


def test_a_delay_of_weeks_and_a_shift_that_ends(panel):
    rng = np.random.default_rng(11)
    shops, days = panel["shop"].n_unique(), panel["date"].n_unique()
    d = panel.select("shop", "date").sort("shop", "date").with_columns(
        mail=(rng.random(shops * days) < 0.05).astype(int))
    dates = d["date"].unique().sort()
    inside = (pl.col("shop") == "s04") & pl.col("date").is_between(dates[60], dates[99])
    d = d.with_columns(y=0.8 * pl.col("mail").shift(12).over("shop").fill_null(0)
                       - 0.9 * inside.cast(pl.Float64) + pl.Series(rng.normal(0, 0.5, d.height)))
    scan = mb.scan_residuals(d["y"].to_numpy(), d.drop("y"), groups="shop", time="date")
    assert {r.kind for r in scan} == {"lag", "group episode"}
    assert next(r for r in scan if r.kind == "lag").detail["lag"] == 12
    event, = next(r for r in scan if r.kind == "group episode").detail["events"]
    assert event["labels"] == ["s04"]
    assert abs((event["date"] - dates[60]).days) <= 3 and abs((event["end"] - dates[100]).days) <= 3
    made = scan.add_columns(d)
    name = next(c for c in made.columns if c.startswith("episode_"))
    assert made[name].sum() == (event["end"] - event["date"]).days
    assert "more than 30 for mail" in str(scan)


def test_a_slope_that_needs_two_factors(panel):
    rng = np.random.default_rng(12)
    d = panel.select("shop", "date").with_columns(
        heat=pl.Series(rng.normal(size=panel.height)),
        zone=pl.col("shop").str.slice(1).cast(pl.Int64) % 2,
        kind=pl.Series(rng.choice(["x", "y", "z"], panel.height)))
    here = ((d["zone"] == 1) & (d["kind"] == "y")).to_numpy()
    y = 0.6 * here * d["heat"].to_numpy() + rng.normal(0, 0.5, d.height)
    d = d.with_columns(y=y)
    fit = mb.gam("y ~ bols(kind)", d)
    row, = mb.scan_residuals(fit, d, groups="shop", time="date")
    assert row.kind == "slope by two factors" and row.columns == ("heat", "zone", "kind")
    assert "and kind y" in row.meaning


def _spread_frame(seed, n=3000, effects=()):
    rng = np.random.default_rng(seed)
    columns = {f"x{j}": rng.normal(size=n) for j in range(8)}
    columns["copy"] = columns["x0"] + rng.normal(scale=0.3, size=n)
    log_scale = sum((b * columns[c] for c, b in effects), np.zeros(n))
    columns["y"] = rng.normal(size=n) * np.exp(log_scale)
    return pl.DataFrame(columns)


def _spread_columns(data):
    fit = mb.gamboost("y ~ bols(x7)", data, family=mb.Gaussian(),
                      control=mb.boost_control(mstop=1))
    return mb.scan_residuals(fit, data).spread


def test_every_driver_of_the_spread_is_listed_once():
    found = _spread_columns(_spread_frame(1, effects=(("x0", 0.3), ("x1", 0.18), ("x2", 0.15))))
    assert [row["column"] for row in found] == ["x0", "x1", "x2"]
    assert found[0]["ratio"] > found[2]["ratio"] > 1.2


def test_equal_spread_gives_no_driver():
    assert sum(len(_spread_columns(_spread_frame(seed))) for seed in range(20)) <= 1


def test_a_step_in_the_spread_reports_its_edge_and_factor():
    data = _spread_frame(3).with_columns(
        y=pl.col("y") * pl.when(pl.col("x3") >= 0.5).then(1.8).otherwise(1.0))
    row = _spread_columns(data)[0]
    assert row["column"] == "x3"
    assert 1.5 < row["ratio"] < 2.1


@pytest.mark.parametrize("fit", [
    lambda d: mb.gam("y ~ bols(x7)", d, family=mb.GammaReg()),
    lambda d: mb.gamboost("y ~ bols(x7)", d, family=mb.GammaReg(), control=mb.boost_control(mstop=20)),
], ids=["gam", "gamboost"])
def test_the_spread_of_a_gamma_outcome_is_measured_on_its_deviance_residuals(fit):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(5000, 8))
    shape = 1 / (0.8 * np.exp(0.15 * x[:, 2])) ** 2
    data = pl.DataFrame({f"x{j}": x[:, j] for j in range(8)}).with_columns(
        y=pl.Series(np.exp(0.3 * x[:, 7]) * rng.gamma(shape) / shape))
    assert [row["column"] for row in mb.scan_residuals(fit(data), data).spread] == ["x2"]


def test_a_reml_distributional_fit_has_predict_parameters():
    data = _spread_frame(2, n=600, effects=(("x0", 0.4),))
    fit = mb.gamlss({"mu": "y ~ bols(x1)", "sigma": "~ bols(x0)"}, data, family=mb.GaussianLSS())
    found, want = fit.predict_parameters(data), fit.predict(data, type="response")
    assert found.keys() == want.keys() == {"mu", "sigma"}
    for name in want:
        np.testing.assert_array_equal(found[name], want[name])
    link = fit.predict_parameters(data, type="link")
    np.testing.assert_allclose(np.exp(link["sigma"]), found["sigma"])
