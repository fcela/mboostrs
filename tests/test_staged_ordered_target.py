"""Ordered targets (`PropOdds`) in `staged` and `autofit`."""
import pickle
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

LABELS = ["low", "mid", "high", "top"]


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    x1, x2 = rng.normal(size=600), rng.normal(size=600)
    code = np.digitize(1.2 * x1 - 0.7 * x2 + rng.logistic(size=600), [-1.5, 0.0, 1.5])
    return pl.DataFrame({"x1": x1, "x2": x2, "y": code})


def _staged(df, family):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.staged(df, "y", "bols(x1) + bols(x2)", family=family, folds=4, max_mstop=200)


@pytest.fixture(scope="module")
def model(frame):
    return _staged(frame, mb.PropOdds(levels=[0, 1, 2, 3]))


def test_two_stages_reach_the_single_fit(frame):
    levels = [0, 1, 2, 3]
    first = mb.staged(frame, "y", family=mb.PropOdds(levels=levels), folds=4)
    chain = (first.boost("bols(x1)", mstop=400, gate=None)
             .boost("bols(x1) + bols(x2)", mstop=1500, gate=None))
    single = mb.gamboost("y ~ bols(x1) + bols(x2)", frame, family=mb.PropOdds(levels=levels),
                         control=mb.boost_control(2000, 0.1))
    np.testing.assert_allclose(chain.predict(frame, type="probability"),
                               single.predict(frame, type="response"), atol=2e-3)


def test_out_of_fold_loss_matches_cv_risk(frame, model):
    prob = model.oof_predictions(type="probability")
    y = frame["y"].to_numpy()
    loss = -np.mean(np.log(prob[np.arange(y.size), y]))
    assert loss == pytest.approx(model.cv_risk, rel=1e-9)
    assert model.cv_risk < 0.9 * model.null_cv_risk


def test_mean_and_residuals_use_the_level_values(frame, model):
    y = frame["y"].to_numpy()
    np.testing.assert_allclose(model.residuals(), y - model.predict(frame), atol=1e-10)
    np.testing.assert_allclose(model.residuals(frame), model.residuals(), atol=1e-10)
    np.testing.assert_allclose(model.residuals(oof=True), y - model.oof_predictions(), atol=1e-10)
    table = mb.predict_all(model, output="polars")
    np.testing.assert_array_equal(table["y"].to_numpy(), y)
    assert "P(3)" in mb.predict_all(model, type="probability", output="polars").columns


def test_labels_give_the_same_probabilities(frame, model):
    labelled = frame.with_columns(pl.Series("y", [LABELS[k] for k in frame["y"]]))
    expected = model.predict(frame, type="probability")
    enum = labelled.with_columns(pl.col("y").cast(pl.Enum(LABELS)))
    for df, family in ((labelled, mb.PropOdds(levels=LABELS)), (enum, "propodds")):
        fitted = _staged(df, family)
        np.testing.assert_allclose(fitted.predict(df, type="probability"), expected)
        with pytest.raises(ValueError, match="type='probability'"):
            fitted.predict(df)


def test_copies_keep_levels_and_probabilities(frame, model):
    expected = model.predict(frame, type="probability")
    for copy in (model.freeze(), pickle.loads(pickle.dumps(model)), model[:1],
                 model.refit(frame), model.refit_recipe().build(data=frame)):
        assert copy.levels == (0, 1, 2, 3)
        np.testing.assert_allclose(copy.predict(frame, type="probability"), expected)
    np.testing.assert_allclose(model[:0].predict(frame, type="probability")[0],
                               np.bincount(frame["y"]) / frame.height, atol=2e-3)


def test_unknown_order_and_unknown_levels_are_refused(frame):
    with pytest.raises(ValueError, match="order of the categories"):
        mb.staged(frame, "y", family=mb.PropOdds())
    with pytest.raises(ValueError, match="not among"):
        mb.staged(frame, "y", family=mb.PropOdds(levels=[0, 1, 2]))


def test_a_level_missing_from_a_fold_is_reported(frame):
    y = frame["y"].to_numpy().copy()
    y[y == 3] = 2
    y[0] = 3
    df = frame.with_columns(pl.Series("y", y))
    with pytest.warns(RuntimeWarning, match="no training row with level 3"):
        fitted = mb.staged(df, "y", family=mb.PropOdds(levels=[0, 1, 2, 3]))
    assert np.isfinite(fitted.null_cv_risk)
    evidence = _auto(df).family_evidence
    assert evidence.chosen != "PropOdds" and "3 is too rare" in evidence.limitation


def _auto(df, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.autofit(df, "y", surrogate="none", include_radial=False, include_tree=False,
                          max_pairs=0, max_mstop=300, **options)


def test_autofit_takes_labels_negative_scales_and_weights(frame):
    labelled = frame.with_columns(pl.Series("y", [LABELS[k] for k in frame["y"]]))
    assert _auto(labelled, family=mb.PropOdds(levels=LABELS)).levels == tuple(LABELS)
    with pytest.raises(ValueError, match=r"PropOdds\(levels"):
        _auto(labelled)
    shifted = _auto(frame.with_columns(pl.col("y") - 2), weights=np.ones(frame.height))
    assert shifted.family_evidence.chosen == "PropOdds"
    assert shifted.levels == (-2, -1, 0, 1)


def test_small_counts_stay_counts():
    rng = np.random.default_rng(1)
    x = rng.normal(size=800)
    df = pl.DataFrame({"x": x, "z": rng.normal(size=800), "y": rng.poisson(np.exp(0.3 * x))})
    assert _auto(df).family_evidence.chosen == "Poisson"
