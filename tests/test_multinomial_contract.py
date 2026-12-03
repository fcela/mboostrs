"""Multinomial contract checks kept apart by what each one establishes (issue #98).

New-data prediction, truncation, serialization and the full categorical
objective are separate claims; each test checks one of them against an
independent computation.
"""

import numpy as np
import pytest

import mboostrs as mb

CLASSES = ["a", "b", "c"]


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 300
    x, z = rng.normal(size=n), rng.normal(size=n)
    eta = np.column_stack([np.sin(2 * x), -x + z, np.zeros(n)])
    p = np.exp(eta)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(CLASSES, p=pi) for pi in p])
    d = {"y": y, "x": x, "z": z}
    model = mb.gamboost("y ~ bbs(x) + bols(z)", data=d, family=mb.Multinomial(),
                        control=mb.boost_control(80, 0.1))
    return model, d


def _softmax(link):
    full = np.column_stack([link, np.zeros(len(link))])
    full = np.exp(full - full.max(axis=1, keepdims=True))
    return full / full.sum(axis=1, keepdims=True)


def test_probabilities_are_the_softmax_of_the_link_with_the_last_class_as_reference(fitted):
    model, d = fitted
    link = np.asarray(model.predict(type="link"))
    probs = np.asarray(model.predict(type="response"))
    assert link.shape == (300, 2) and probs.shape == (300, 3)
    np.testing.assert_allclose(probs, _softmax(link), atol=1e-12)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


def test_new_data_prediction_reproduces_the_fit(fitted):
    model, d = fitted
    np.testing.assert_allclose(np.asarray(model.predict(newdata=d, type="link")),
                               np.asarray(model.predict(type="link")), atol=1e-10)


def test_truncation_equals_a_shorter_fit(fitted):
    model, d = fitted
    short = mb.gamboost("y ~ bbs(x) + bols(z)", data=d, family=mb.Multinomial(),
                        control=mb.boost_control(30, 0.1))
    np.testing.assert_allclose(np.asarray(model[30].predict(newdata=d, type="link")),
                               np.asarray(short.predict(type="link")), atol=1e-10)


def test_serialization_round_trips_predictions(fitted, tmp_path):
    model, d = fitted
    path = tmp_path / "multinomial.json"
    mb.save_model(model, path)
    loaded = mb.load_model(path)
    np.testing.assert_allclose(np.asarray(loaded.predict(newdata=d, type="response")),
                               np.asarray(model.predict(newdata=d, type="response")),
                               atol=1e-12)


def test_held_out_risk_is_the_full_categorical_nll(fitted):
    # Scored with every class, reference included: the risk at step k equals
    # the mean negative log-probability of the observed class.
    model, d = fitted
    n = len(d["y"])
    folds = np.asarray(mb.cv_weights(n, "kfold", 4))
    risk = np.asarray(model.cvrisk(folds=folds).risk_matrix)
    codes = np.array([CLASSES.index(v) for v in d["y"]])
    weights = folds[:, 1]
    held = weights == 0
    refit = mb.gamboost("y ~ bbs(x) + bols(z)", data=d, family=mb.Multinomial(),
                        weights=weights, control=mb.boost_control(80, 0.1))
    probs = np.asarray(refit.predict(newdata=d, type="response"))
    nll = -np.log(probs[np.arange(n), codes])[held].mean()
    assert risk[1, 80] == pytest.approx(nll, rel=1e-9)


def test_relabelling_the_classes_permutes_the_probabilities(fitted):
    # With linear learners the fitted probabilities do not depend on which
    # class is the reference: boosting the K-1 contrasts reaches the same
    # multinomial logit fit when it is run to convergence.
    _, d = fitted
    relabel = {"a": "c", "b": "a", "c": "b"}
    d2 = {**d, "y": np.array([relabel[v] for v in d["y"]])}
    control = mb.boost_control(3000, 0.5)
    m1 = mb.gamboost("y ~ bols(x) + bols(z)", data=d, family=mb.Multinomial(), control=control)
    m2 = mb.gamboost("y ~ bols(x) + bols(z)", data=d2, family=mb.Multinomial(), control=control)
    p1 = np.asarray(m1.predict(type="response"))
    p2 = np.asarray(m2.predict(type="response"))
    # Column order is sorted labels: m2's columns a, b, c hold m1's b, c, a.
    np.testing.assert_allclose(p2, p1[:, [1, 2, 0]], atol=1e-4)


def test_a_boundary_the_kronecker_smooth_would_ignore_is_refused(fitted):
    _, d = fitted
    with pytest.raises(NotImplementedError, match="boundary_knots"):
        mb.gamboost("y ~ bbs(x, boundary.knots=c(-5, 5))", data=d,
                    family=mb.Multinomial(), control=mb.boost_control(10))


def test_multinomial_fits_and_predicts_with_two_and_three_level_factors():
    """A plain bols over a two-level factor stays a bols on its 0/1 code under
    Multinomial (the Kronecker fit wraps bols, not the treatment-contrast buser
    other families lower it to), and prediction on new rows encodes each factor
    once: re-encoding the already-encoded codes read them as unseen levels."""
    import numpy as np
    import polars as pl

    import mboostrs as mb

    rng = np.random.default_rng(0)
    n = 300
    data = pl.DataFrame({
        "y": rng.choice(["a", "b", "c"], n), "f2": rng.choice(["p", "q"], n),
        "f3": rng.choice(["u", "v", "w"], n), "x": rng.normal(size=n),
    }).with_columns(pl.col("y", "f2", "f3").cast(pl.Categorical))
    model = mb.gamboost("y ~ bols(f2) + bols(f3) + bbs(x)", data=data,
                        family=mb.Multinomial(3), control=mb.boost_control(50))
    fresh = np.asarray(model.predict(data, type="response"))
    assert fresh.shape == (n, 3)
    np.testing.assert_allclose(fresh.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(fresh, np.asarray(model.predict(type="response")), atol=1e-10)


def test_an_unseen_label_of_a_two_level_factor_bols_follows_the_policy():
    """`bols(f)` over a two-level factor reads its 0/1 code under Multinomial.
    A label the fit never saw is predicted as the mean of the two level rows
    under unseen_levels="average", as the reference level under "zero_effect",
    and is refused by default, as a treatment-contrast factor is in other
    families."""
    import polars as pl

    rng = np.random.default_rng(0)
    n = 600
    f = rng.choice(["p", "q"], n)
    y = np.where(f == "p", rng.choice(CLASSES, n, p=[0.7, 0.2, 0.1]),
                 rng.choice(CLASSES, n, p=[0.1, 0.2, 0.7]))
    data = pl.DataFrame({"y": y, "f": f, "x": rng.normal(size=n)}).with_columns(
        pl.col("y").cast(pl.Categorical))
    model = mb.gamboost("y ~ bols(f) + bbs(x)", data=data, family=mb.Multinomial(3),
                        control=mb.boost_control(100))
    new = pl.DataFrame({"f": ["p", "q", "r"], "x": [0.1, 0.1, 0.1]})
    average = np.asarray(model.predict(new, type="link", unseen_levels="average"))
    assert not np.allclose(average[0], average[1])
    np.testing.assert_allclose(average[2], (average[0] + average[1]) / 2, atol=1e-12)
    zero = np.asarray(model.predict(new, type="link", unseen_levels="zero_effect"))
    np.testing.assert_allclose(zero[2], zero[0], atol=1e-12)
    with pytest.raises(ValueError, match="not present when the model was fitted"):
        model.predict(new, type="link")


@pytest.mark.parametrize("formula, na_action", [
    ("y ~ bols(x) + bols(z, intercept=FALSE)", "error"),
    # na_action="impute" adds `bols(x_missing, intercept=FALSE)` beside `bols(x)`
    ("y ~ bols(x) + bbs(z)", "impute"),
])
def test_block_form_bols_predicts_new_rows(formula, na_action):
    """A `bols` without an intercept puts every `bols(x)` in the block form
    `[1, x]`; the Multinomial fit must still rebuild that design on new rows."""
    import polars as pl

    rng = np.random.default_rng(1)
    n = 500
    x, z = rng.normal(size=n), rng.normal(size=n)
    eta = np.column_stack([1.5 * x, -1.5 * z, np.zeros(n)])
    p = np.exp(eta)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(CLASSES, p=pi) for pi in p])
    if na_action == "impute":
        x[:25] = np.nan
    data = pl.DataFrame({"y": y, "x": x, "z": z}).with_columns(pl.col("y").cast(pl.Categorical))
    model = mb.gamboost(formula, data=data, family=mb.Multinomial(3),
                        control=mb.boost_control(150), na_action=na_action)
    assert len(set(model._selected)) >= 2
    np.testing.assert_allclose(np.asarray(model.predict(data, type="link")),
                               np.asarray(model.predict(type="link")), atol=1e-10)
