"""Brad's numerics run in the Rust core for every configuration."""

import json
import pathlib

import numpy as np
import pytest

import mboostrs as mb
from mboostrs import MboostrsValueError
from mboostrs import learners

DATA = pathlib.Path(__file__).parent / "data" / "brad_recipe_before_rust_core.json"
KERNELS = ["matern12", "matern32", "matern52", "rbf"]
CENTRES = ["farthest", "density"]


def points(n=70, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 3)) * np.array([1.0, 50.0, 0.1])
    return {"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("centre_method", CENTRES)
@pytest.mark.parametrize("scale,weights", [(False, None), (True, None), (True, [3.0, 1.0, 0.5])])
def test_every_configuration_replays_at_new_data(kernel, centre_method, scale, weights):
    d = points()
    brad = mb.Brad(
        ["a", "b", "c"], d, knots=12, kernel=kernel, centre_method=centre_method,
        scale=scale, weights=weights, theta_scale=1.3, seed=4,
    )
    np.testing.assert_allclose(brad.design(d), brad.X, atol=1e-12)
    assert brad.X.shape[1] == brad.whitening.shape[1] == brad.K.shape[0]
    new = points(9, seed=11)
    again = mb.Brad(
        ["a", "b", "c"], d, knots=12, kernel=kernel, centre_method=centre_method,
        scale=scale, weights=weights, theta_scale=1.3, seed=4,
    )
    np.testing.assert_array_equal(again.design(new), brad.design(new))
    if weights is not None:
        assert np.sqrt(np.mean(brad.weights**2)) == pytest.approx(1.0)
    if scale:
        np.testing.assert_allclose(brad.means, [np.mean(d[k]) for k in "abc"])
        np.testing.assert_allclose(brad.scales, [np.std(d[k]) for k in "abc"])


def test_legacy_configuration_matches_values_from_before_the_move():
    rng = np.random.default_rng(5)
    x = rng.uniform(size=(60, 2))
    brad = mb.Brad(["x", "z"], {"x": x[:, 0], "z": x[:, 1]}, knots=8)
    assert brad.theta == 0.24020721755770025
    assert brad.X.sum() == pytest.approx(67.74793321000092, rel=0, abs=1e-12)
    assert brad.X[3, 2] == pytest.approx(0.9875616366302813, rel=0, abs=1e-14)
    assert set(brad._recipe()) == {"names", "centres", "whitening", "theta"}


def test_density_centres_depend_on_the_seed_only():
    d = points()

    def make(seed):
        return mb.Brad(["a", "b"], d, knots=10, centre_method="density", seed=seed)

    np.testing.assert_array_equal(make(1).centres, make(1).centres)
    assert not np.array_equal(make(1).centres, make(2).centres)


def test_recipe_saved_by_the_previous_format_still_predicts():
    saved = json.loads(DATA.read_text())
    new = {"x": np.array([0.1, 0.5, 0.9]), "z": np.array([0.3, 0.2, 0.8])}
    recipe = {k: v for k, v in saved.items() if k != "expected"}
    got = learners._radial_design(new, recipe)
    np.testing.assert_allclose(got, saved["expected"], atol=1e-12)


def test_missing_weight_name_raises_and_names_the_keys():
    d = points()
    with pytest.raises(MboostrsValueError) as info:
        mb.Brad(["a", "b", "c"], d, knots=5, scale=True, weights={"a": 1.0, "log_b": 2.0})
    assert info.value.code == "missing_brad_weight"
    message = str(info.value)
    assert "'b'" in message and "'c'" in message and "log_b" in message


def test_extra_weight_keys_are_ignored():
    d = points()
    plain = mb.Brad(["a", "b"], d, knots=6, scale=True, weights={"a": 2.0, "b": 1.0})
    extra = mb.Brad(["a", "b"], d, knots=6, scale=True, weights={"a": 2.0, "b": 1.0, "zzz": 9.0})
    np.testing.assert_array_equal(plain.X, extra.X)


def test_invalid_options_raise_from_the_core():
    d = points()
    with pytest.raises(ValueError):
        mb.Brad(["a", "b"], d, knots=5, weights=[1.0, -1.0])
    with pytest.raises(ValueError):
        mb.Brad(["a", "b"], d, knots=5, weights=[1.0])


def test_learners_module_holds_no_numpy_radial_numerics():
    for name in ("_pairwise_euclidean", "_eval_radial_kernel", "_transform_radial_coords"):
        assert not hasattr(learners, name)
