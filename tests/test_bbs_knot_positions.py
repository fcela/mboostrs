"""Explicit inner knot positions, quantile and centered tensor margins.

`bbs(x, knots=c(...))` places the inner knots where the caller says, as R
`mboost::bbs` does. A `%X%` tensor honours `knot_placement` and knot vectors on
its margins, and `center=TRUE` on both margins removes the null space of the
Kronecker penalty. `bspatial` takes the same knot options per axis.
"""

import warnings

import numpy as np
import pytest

import mboostrs as mb
from mboostrs.learners import Bbs, Bspatial


def _data(n=300, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 6.0, n)
    z = rng.uniform(0.0, 1.0, n)
    w = rng.normal(size=n)
    y = np.sin(x) + 2.0 * (z - 0.5) ** 2 + 0.8 * np.sin(x) * z + rng.normal(0, 0.2, n)
    return {"x": x, "z": z, "w": w, "y": y}


def _fit(formula, data, mstop=60, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.gamboost(formula, data=data, control=mb.boost_control(mstop, 0.2), **kwargs)


def _equidistant(x, count):
    return np.linspace(x.min(), x.max(), count + 2)[1:-1]


# ---------------------------------------------------------------- 1-D bbs


def test_knot_vector_at_equidistant_positions_reproduces_the_knot_count():
    data = _data()
    positions = _equidistant(data["x"], 7)
    by_count = _fit("y ~ bbs(x, knots=7)", data)
    by_vector = _fit(
        "y ~ bbs(x, knots=c(" + ", ".join(repr(float(v)) for v in positions) + "))", data)
    np.testing.assert_allclose(by_vector.fitted(), by_count.fitted(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(by_vector.predict(newdata=data), by_count.predict(newdata=data),
                               rtol=0, atol=1e-10)
    learner = Bbs("x", knots=list(positions))
    assert learner.knots == 7
    assert learner.knot_positions == tuple(float(v) for v in positions)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("placement", ["equidistant", "quantile"])
def test_knot_vector_changes_the_fit_and_prediction_matches_fitted_values(center, placement):
    data = _data()
    positions = [0.4, 0.8, 1.2, 3.0, 5.5]
    kwargs = f"center={center}, knot_placement='{placement}'"
    given = _fit(f"y ~ bbs(x, knots=c(0.4, 0.8, 1.2, 3.0, 5.5), {kwargs})", data)
    counted = _fit(f"y ~ bbs(x, knots=5, {kwargs})", data)
    assert np.max(np.abs(given.fitted() - counted.fitted())) > 1e-3
    np.testing.assert_allclose(given.predict(newdata=data), given.fitted(), rtol=0, atol=1e-10)
    # New rows, including ones outside the training range, are evaluated on the same basis.
    grid = {"x": np.linspace(-1.0, 7.0, 25), "z": np.full(25, 0.5), "w": np.zeros(25)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = given.predict(newdata=grid)
        again = given.predict(newdata=grid)
    np.testing.assert_array_equal(first, again)
    assert given._learners_spec[0].knot_positions == tuple(positions)


def test_knot_vector_with_by_variable_and_unsorted_positions():
    data = _data()
    ordered = _fit("y ~ bbs(x, knots=c(0.5, 1.5, 3.0), by=w)", data)
    shuffled = _fit("y ~ bbs(x, knots=c(3.0, 0.5, 1.5), by=w)", data)
    np.testing.assert_allclose(shuffled.fitted(), ordered.fitted(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ordered.predict(newdata=data), ordered.fitted(), atol=1e-10)


def test_knot_vector_with_explicit_boundary_knots_and_binning():
    data = _data()
    model = _fit("y ~ bbs(x, knots=c(-1, 2, 4), boundary.knots=c(-3, 9))", data)
    np.testing.assert_allclose(model.predict(newdata=data), model.fitted(), atol=1e-10)
    binned = _fit("y ~ bbs(x, knots=c(1, 2, 4), bins=64)", data)
    exact = _fit("y ~ bbs(x, knots=c(1, 2, 4))", data)
    assert np.corrcoef(binned.fitted(), exact.fitted())[0, 1] > 0.99


def test_knot_vector_survives_save_and_load(tmp_path):
    data = _data()
    for formula in ("y ~ bbs(x, knots=c(0.4, 1.0, 3.0)) + bbs(z, knots=c(0.3, 0.6))",
                    "y ~ bbs(x, knots=c(0.4, 1.0, 3.0), knot_placement='quantile', center=TRUE)",
                    "y ~ bspatial(x, z, knots=list(x=c(1, 2, 4), z=c(0.2, 0.5, 0.7)))",
                    "y ~ bbs(x, knots=c(1, 2, 4)) %X% bbs(z, knot_placement='quantile', "
                    "knots=4)",
                    "y ~ bbs(x, center=TRUE) %X% bbs(z, center=TRUE)"):
        model = _fit(formula, data)
        path = tmp_path / "model.json"
        mb.save_model(model, path)
        loaded = mb.load_model(path)
        new = {k: v[:40] for k, v in data.items()}
        np.testing.assert_array_equal(loaded.predict(newdata=new), model.predict(newdata=new))
        np.testing.assert_allclose(loaded.predict(newdata=data), model.fitted(), atol=1e-9)


@pytest.mark.parametrize("bad, message", [
    ("c(0.5, 0.5)", "distinct"),
    ("c(-1.0, 2.0)", "strictly inside"),
    ("c(2.0, 100.0)", "strictly inside"),
])
def test_invalid_knot_positions_are_refused_at_fit(bad, message):
    data = _data()
    with pytest.raises(ValueError, match=message):
        _fit(f"y ~ bbs(x, knots={bad})", data)


def test_invalid_knot_arguments_are_refused_at_construction():
    with pytest.raises(ValueError, match="finite"):
        Bbs("x", knots=[1.0, float("nan")])
    with pytest.raises(ValueError, match="non-empty"):
        Bbs("x", knots=[])
    with pytest.raises(ValueError, match="distinct"):
        Bbs("x", knots=[1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly inside"):
        Bbs("x", knots=[1.0, 5.0], boundary_knots=(1.0, 6.0))
    with pytest.raises(ValueError, match="cyclic"):
        Bbs("x", knots=[1.0, 2.0], cyclic=True)
    with pytest.raises(ValueError, match="shape constraint"):
        Bbs("x", knots=[1.0, 2.0], constraint="increasing")
    with pytest.raises(ValueError, match="no order to set"):
        Bbs("x", knot_placement="quantile", differences=3)


def test_knot_vector_is_refused_where_it_cannot_be_honoured():
    rng = np.random.default_rng(0)
    data = {"x": rng.uniform(0, 1, 120), "y": rng.integers(0, 3, 120).astype(float)}
    with pytest.raises(NotImplementedError, match="Multinomial"):
        mb.gamboost("y ~ bbs(x, knots=c(0.3, 0.6))", data=data, family=mb.Multinomial(n_classes=3))
    with pytest.raises(NotImplementedError, match="Multinomial"):
        mb.gamboost("y ~ bbs(x, knot_placement='quantile')", data=data,
                    family=mb.Multinomial(n_classes=3))
    with pytest.raises(ValueError, match="bmono"):
        mb.gamboost("y ~ bmono(x, knots=c(0.3, 0.6))", data=data)


def test_factor_by_honours_knot_positions_and_quantile_placement():
    rng = np.random.default_rng(1)
    n = 300
    data = {"x": rng.exponential(1.0, n), "g": np.array(["a", "b", "c"])[rng.integers(0, 3, n)]}
    data["y"] = np.sin(data["x"]) + (data["g"] == "b") * 0.3 * data["x"] + rng.normal(0, 0.2, n)
    base = _fit("y ~ bbs(x, by=g, df=6)", data, mstop=40)
    for term in ("bbs(x, by=g, df=6, knot_placement='quantile')",
                 "bbs(x, by=g, df=6, knots=c(0.3, 1.0, 2.5))"):
        model = _fit("y ~ " + term, data, mstop=40)
        assert np.max(np.abs(model.fitted() - base.fitted())) > 1e-3
        np.testing.assert_allclose(model.predict(newdata=data), model.fitted(), atol=1e-9)


def test_options_a_shape_constrained_bbs_would_ignore_are_refused():
    for argument in ("lambda=2", "cyclic=TRUE", "boundary.knots=c(0, 9)", "deriv=1"):
        with pytest.raises(ValueError, match="bmono, which has no"):
            _fit(f"y ~ bbs(x, constraint=increasing, {argument})", _data())


# ----------------------------------------------------------- tensor margins


def test_quantile_margins_change_a_tensor_fit_and_predict_consistently():
    rng = np.random.default_rng(5)
    n = 300
    data = {"x": rng.exponential(1.0, n), "z": rng.exponential(1.0, n)}
    data["y"] = np.sin(2 * data["x"]) * data["z"] + rng.normal(0, 0.1, n)
    equal = _fit("y ~ bbs(x, df=4, knots=8) %X% bbs(z, df=4, knots=8)", data)
    quantile = _fit(
        "y ~ bbs(x, df=4, knots=8, knot_placement='quantile') %X% "
        "bbs(z, df=4, knots=8, knot_placement='quantile')", data)
    assert np.max(np.abs(equal.fitted() - quantile.fitted())) > 1e-3
    np.testing.assert_allclose(quantile.predict(newdata=data), quantile.fitted(), atol=1e-9)
    recipe = quantile._interactions[0]
    assert recipe.left.params["ospline"] and recipe.left.params["inner_knots"] is not None
    assert not equal._interactions[0].left.params["ospline"]


def test_tensor_margin_knot_vector_matches_equidistant_count_exactly():
    data = _data()
    count = _fit("y ~ bbs(x, df=4, knots=6) %X% bbs(z, df=4, knots=6)", data)
    px = ", ".join(repr(float(v)) for v in _equidistant(data["x"], 6))
    pz = ", ".join(repr(float(v)) for v in _equidistant(data["z"], 6))
    vector = _fit(
        f"y ~ bbs(x, df=4, knots=c({px})) %X% bbs(z, df=4, knots=c({pz}))", data)
    np.testing.assert_allclose(vector.fitted(), count.fitted(), rtol=0, atol=1e-9)
    shifted = _fit("y ~ bbs(x, df=4, knots=c(0.5, 1.0, 2.0)) %X% bbs(z, df=4, knots=6)", data)
    assert np.max(np.abs(shifted.fitted() - count.fitted())) > 1e-3


def test_centered_tensor_removes_the_polynomial_part_of_the_surface():
    rng = np.random.default_rng(11)
    n = 800
    data = {"x": rng.uniform(0, 1, n) ** 1.5, "z": rng.uniform(0, 1, n)}
    data["y"] = (1.0 + 2.0 * data["x"] - data["z"] + 1.5 * data["x"] * data["z"]
                 + np.sin(6 * data["x"]) * np.cos(5 * data["z"]) + rng.normal(0, 0.1, n))
    plain = _fit("y ~ bbs(x, df=4) %X% bbs(z, df=4)", data, mstop=150)
    centered = _fit("y ~ bbs(x, df=4, center=TRUE) %X% bbs(z, df=4, center=TRUE)", data,
                    mstop=150)
    polynomials = np.column_stack(
        [np.ones(n), data["x"], data["z"], data["x"] * data["z"]])

    def share(fit):
        """Fraction of the fitted surface's variance along 1, x, z and x z."""
        surface = np.asarray(fit.fitted()) - np.mean(fit.fitted())
        beta = np.linalg.lstsq(polynomials, surface, rcond=None)[0]
        return np.sum((polynomials @ beta) ** 2) / np.sum(surface**2)

    # The uncentered surface carries the constant, linear and bilinear parts of
    # the response; the centered one has none of them over the training rows.
    assert share(plain) > 0.2
    assert share(centered) < 1e-8
    interaction = centered._interactions[0]
    assert interaction.center
    assert interaction.centering.shape[1] == 24**2 - 4
    np.testing.assert_allclose(centered.predict(newdata=data), centered.fitted(), atol=1e-9)
    # The same holds for the surface on new rows drawn like the training rows.
    fresh = {"x": rng.uniform(0, 1, 400) ** 1.5, "z": rng.uniform(0, 1, 400)}
    new_surface = centered.predict(newdata=fresh) - np.mean(centered.fitted())
    new_poly = np.column_stack(
        [np.ones(400), fresh["x"], fresh["z"], fresh["x"] * fresh["z"]])
    beta = np.linalg.lstsq(new_poly, new_surface, rcond=None)[0]
    assert np.sum((new_poly @ beta) ** 2) / np.sum(new_surface**2) < 0.05


def test_centered_tensor_cannot_fit_a_polynomial_surface():
    rng = np.random.default_rng(2)
    n = 600
    data = {"x": rng.uniform(0, 1, n), "z": rng.uniform(0, 1, n)}
    data["y"] = (1.0 + 2.0 * data["x"] - data["z"] + 1.5 * data["x"] * data["z"]
                 + rng.normal(0, 0.05, n))
    plain = _fit("y ~ bbs(x, df=4) %X% bbs(z, df=4)", data, mstop=200)
    centered = _fit("y ~ bbs(x, df=4, center=TRUE) %X% bbs(z, df=4, center=TRUE)", data,
                    mstop=200)
    signal = np.var(1.0 + 2.0 * data["x"] - data["z"] + 1.5 * data["x"] * data["z"])
    assert np.var(plain.fitted()) > 0.9 * signal
    assert np.var(centered.fitted()) < 0.01 * signal


def test_center_on_one_margin_or_a_non_spline_margin_is_refused():
    data = _data()
    data["g"] = np.arange(len(data["x"])) % 3
    with pytest.raises(ValueError, match="both margins"):
        _fit("y ~ bbs(x, center=TRUE) %X% bbs(z)", data)
    with pytest.raises(ValueError, match="both margins"):
        _fit("y ~ bbs(x) %X% bbs(z, center=TRUE)", data)
    with pytest.raises(ValueError, match="penalized bbs margins|both margins"):
        _fit("y ~ bbs(x, center=TRUE) %X% bols(z, center=TRUE)", data)


def test_tensor_margin_options_that_would_be_ignored_are_refused():
    data = _data()
    with pytest.raises(ValueError, match="does not carry 'bins'"):
        _fit("y ~ bbs(x, bins=32) %X% bbs(z)", data)
    with pytest.raises(ValueError, match="does not carry 'cyclic'"):
        _fit("y ~ bbs(x, cyclic=TRUE) %X% bbs(z)", data)
    with pytest.raises(ValueError, match="does not carry 'by'"):
        _fit("y ~ bbs(x, by=w) %X% bbs(z)", data)
    with pytest.raises(ValueError, match="no order to set"):
        _fit("y ~ bbs(x, knot_placement='quantile', differences=3) %X% bbs(z)", data)
    with pytest.raises(ValueError, match="strictly inside"):
        _fit("y ~ bbs(x, knots=c(-5, 1)) %X% bbs(z)", data)


# ------------------------------------------------------------- bspatial


def test_bspatial_knot_vectors_quantile_placement_and_centering():
    data = _data()
    base = _fit("y ~ bspatial(x, z, knots=6)", data)
    px = ", ".join(repr(float(v)) for v in _equidistant(data["x"], 6))
    pz = ", ".join(repr(float(v)) for v in _equidistant(data["z"], 6))
    same = _fit(f"y ~ bspatial(x, z, knots=list(x=c({px}), z=c({pz})))", data)
    np.testing.assert_allclose(same.fitted(), base.fitted(), rtol=0, atol=1e-9)
    moved = _fit("y ~ bspatial(x, z, knots=list(x=c(0.5, 1.0, 3.0), z=c(0.2, 0.9)))", data)
    assert np.max(np.abs(moved.fitted() - base.fitted())) > 1e-3
    np.testing.assert_allclose(moved.predict(newdata=data), moved.fitted(), atol=1e-9)
    quantile = _fit("y ~ bspatial(x, z, knots=6, knot_placement='quantile')", data)
    assert np.max(np.abs(quantile.fitted() - base.fitted())) > 1e-6
    np.testing.assert_allclose(quantile.predict(newdata=data), quantile.fitted(), atol=1e-9)
    centered = _fit("y ~ bspatial(x, z, knots=6, center=TRUE)", data)
    np.testing.assert_allclose(centered.predict(newdata=data), centered.fitted(), atol=1e-9)


def test_bspatial_knot_arguments_are_checked():
    learner = Bspatial("x", "z", knots=([1.0, 2.0], [0.2, 0.5]))
    assert learner.knot_positions == ((1.0, 2.0), (0.2, 0.5))
    learner = Bspatial("x", "z", knots={"z": [0.2, 0.5]})
    assert learner.knot_positions == (None, (0.2, 0.5))
    with pytest.raises(ValueError, match="not the coordinates"):
        Bspatial("x", "z", knots={"q": [1.0]})
    with pytest.raises(ValueError, match="share one number"):
        Bspatial("x", "z", knots=(4, 6))
    with pytest.raises(ValueError, match="no order to set"):
        Bspatial("x", "z", knot_placement="quantile", differences=3)
    data = _data()
    with pytest.raises(ValueError, match="second axis"):
        _fit("y ~ bspatial(x, z, knots=list(x=c(1, 2), z=c(0.5, 7)))", data)
