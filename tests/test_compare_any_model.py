"""compare_specifications scores boosted, REML and user-supplied models on one set of folds."""
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 400
    x = rng.uniform(-2, 2, n)
    group = rng.integers(0, 12, n)
    eta = 0.7 * np.sin(1.5 * x) + rng.normal(0, 0.4, 12)[group]
    return pl.DataFrame({
        "x": x, "group": [f"g{g:02d}" for g in group],
        "y": eta + rng.normal(0, 0.5, n),
        "b": (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int),
        "c": rng.poisson(np.exp(1 + eta)),
        "p": rng.gamma(4, np.exp(eta) / 4),
        "nb": rng.negative_binomial(3, 3 / (3 + np.exp(1 + eta))),
    })


def _folds(n, k=4):
    labels = np.random.default_rng(0).permutation(n) % k
    return [(np.flatnonzero(labels != b), np.flatnonzero(labels == b)) for b in range(k)]


@pytest.mark.parametrize("family, response", [
    ("gaussian", "y"), ("binomial", "b"), ("poisson", "c"), ("gamma", "p"), ("nbinomial", "nb")])
def test_reml_and_boosting_losses_share_units(data, family, response):
    """Same smooth, two estimators: the held-out losses agree closely, which they
    do not if the link or the dispersion of one is on another scale."""
    rows = mb.compare_specifications(
        {"boost": "bbs(x)", "reml": "bbs(x)", "null": "1"}, data, response, family=family,
        folds=_folds(data.height), mstop=300, estimator={"reml": "reml"})
    assert [r["error"] for r in rows] == [None] * 3
    assert [r["estimator"] for r in rows] == ["boosting", "reml", "boosting"]
    assert abs(rows[1]["change"]) < 0.35 * abs(rows[2]["change"])


@pytest.mark.parametrize("family, response, tolerance", [
    ("gaussian", "y", 1e-10), ("binomial", "b", 1e-8), ("poisson", "c", 1e-8)])
def test_a_function_that_calls_gam_scores_as_the_reml_candidate(data, family, response, tolerance):
    def direct(train, new):
        return mb.gam(f"{response} ~ bbs(x)", train, family=family).predict(
            new, type="response", extrapolation="allow")

    rows = mb.compare_specifications(
        {"reml": "bbs(x)", "direct": direct}, data, response, family=family,
        folds=_folds(data.height), estimator="reml", extrapolation="allow")
    assert rows[1]["estimator"] == "function"
    assert rows[1]["change"] == pytest.approx(0, abs=tolerance)


def test_function_risk_equals_the_loss_computed_by_hand(data):
    folds = _folds(data.height)
    y = data["y"].to_numpy()
    rows = mb.compare_specifications(
        {"mean": lambda train, new: np.full(len(new), train["y"].mean()), "smooth": "bbs(x)"},
        data, "y", folds=folds, score="mse")
    expected = np.mean([np.mean((y[test] - y[train].mean()) ** 2) for train, test in folds])
    assert rows[0]["out-of-fold risk"] == pytest.approx(expected, rel=1e-12)


def test_distributional_reml_agrees_with_boosting(data):
    spec = {"mu": "bbs(x)", "sigma": "1"}
    rows = mb.compare_specifications(
        {"boost": spec, "reml": spec, "null": {"mu": "1", "sigma": "1"}}, data, "y",
        family=mb.GaussianLSS(), folds=_folds(data.height), mstop=200, estimator={"reml": "reml"})
    assert [r["error"] for r in rows] == [None] * 3
    assert abs(rows[1]["change"]) < 0.35 * abs(rows[2]["change"])


def test_unseen_groups_are_scored_under_reml(data):
    rows = mb.compare_specifications(
        {"group": "bbs(x) + brandom(group)"}, data, "y", estimator="reml",
        folds=mb.grouped_folds(data["group"].to_list(), 4))
    assert rows[0]["error"] is None


def test_time_split_leaves_unused_rows_unscored(data):
    folds = [(np.arange(0, 100), np.arange(100, 200)), (np.arange(0, 200), np.arange(200, 300))]
    rows = mb.compare_specifications({"a": "bbs(x)"}, data, "y", folds=folds, mstop=50)
    assert rows[0]["n evaluations"] == 200


def test_bad_inputs_are_named(data):
    constant = lambda train, new: np.zeros(len(new))  # noqa: E731
    with pytest.raises(ValueError, match="both its training and its test part"):
        mb.compare_specifications({"a": "bbs(x)"}, data, "y",
                                  folds=[(np.arange(400), np.arange(10))])
    with pytest.raises(ValueError, match="unknown family 'binomal'"):
        mb.compare_specifications({"a": "bbs(x)"}, data, "b", family="binomal")
    with pytest.raises(ValueError, match="not compared"):
        mb.compare_specifications({"a": "bbs(x)"}, data, "y", estimator={"z": "reml"})
    with pytest.raises(ValueError, match="does not receive case weights"):
        mb.compare_specifications({"a": constant}, data, "y", weights=np.arange(1.0, 401.0))
    with pytest.raises(ValueError, match="one-parameter family"):
        mb.compare_specifications({"a": constant}, data, "y", family=mb.GaussianLSS())
    with pytest.raises(ValueError, match="supplies no dispersion"):
        mb.compare_specifications({"a": constant}, data, "p", family="gamma")
    with pytest.raises(ValueError, match="return one prediction per row"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb.compare_specifications({"a": lambda train, new: [0.0]}, data, "y")


def test_a_failing_function_does_not_stop_the_comparison(data):
    def broken(train, new):
        raise RuntimeError("no licence")

    with pytest.warns(UserWarning, match="no licence"):
        rows = mb.compare_specifications({"a": "bbs(x)", "broken": broken}, data, "y", mstop=20)
    assert "no licence" in rows[1]["error"] and rows[1]["estimator"] == "function"
    assert "failed" in str(rows)


def test_group_split_warning_is_given_once(data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.compare_specifications(
            {"a": "brandom(group)", "b": "bbs(x) + brandom(group)"}, data, "y", mstop=20)
    assert sum("split its groups" in str(w.message) for w in caught) == 1


def test_rows_print_as_a_short_table_and_stay_dicts(data):
    rows = mb.compare_specifications({"line": "bols(x)", "curve": "bbs(x)"}, data, "y", mstop=50)
    text = str(rows)
    assert len(text) < 700 and "curve" in text and "lowest" in text
    assert isinstance(rows, list) and rows[1]["rhs"] == "bbs(x)"
    frame = mb.compare_specifications(
        {"line": "bols(x)", "zero": lambda train, new: np.zeros(len(new))}, data, "y",
        mstop=50, output="polars")
    assert frame["rhs"].to_list() == ["bols(x)", "function <lambda>"]


def test_cost_estimate_counts_one_fit_per_fold_for_other_estimators(data):
    cost = mb.estimate_cost(
        "compare_specifications", {"a": "bbs(x)", "b": "bbs(x)"}, data, "y", folds=4,
        mstop="cv", estimator={"b": "reml"})
    boosted = mb.estimate_cost("compare_specifications", {"a": "bbs(x)"}, data, "y", folds=4, mstop="cv")
    assert cost.fits == boosted.fits + 4


def test_intercept_only_candidate_is_scored_when_steps_are_tuned(data):
    rows = mb.compare_specifications({"null": "1", "smooth": "bbs(x)"}, data, "y", mstop="cv", folds=4)
    assert rows[0]["error"] is None and rows[1]["change"] < 0


def test_intercept_only_candidate_is_scored_beside_reml_fits(data):
    rows = mb.compare_specifications(
        {"null": "1", "smooth": "bbs(x)"}, data, "c", family="poisson", estimator="reml")
    risk = rows[0]["out-of-fold risk"]
    assert rows[0]["error"] is None and rows[1]["change"] < 0
    flat = mb.compare_specifications(
        {"null": lambda train, new: np.full(len(new), train["c"].mean())}, data, "c", family="poisson")
    assert risk == pytest.approx(flat[0]["out-of-fold risk"], rel=1e-6)


def test_table_names_the_first_scored_row_as_reference(data):
    def broken(train, new):
        raise RuntimeError("no licence")

    with pytest.warns(UserWarning, match="no licence"):
        rows = mb.compare_specifications({"broken": broken, "line": "bols(x)"}, data, "y", mstop=20)
    assert "differences from 'line'" in str(rows)
