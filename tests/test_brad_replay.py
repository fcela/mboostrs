"""A spatial radial fit retains its training basis at unseen locations."""

import pickle

import numpy as np
import pytest

import mboostrs as mb


def surface(n=160):
    rng = np.random.default_rng(9)
    x, z = rng.uniform(size=(2, n))
    by = rng.uniform(.2, 1.4, n)
    data = {"x": x, "z": z, "b": by, "y": np.sin(4*x)*np.cos(3*z)}
    return data


@pytest.mark.parametrize("center,by", [(False, None), (True, None), (True, "b")])
def test_formula_and_explicit_radial_fit_predict_at_new_locations(center, by, tmp_path):
    d = surface()
    weights = np.arange(len(d["x"])) % 4 + 1.0
    learner = mb.Brad(["x", "z"], d, knots=25, df=4, center=center, by=by)
    suffix = f", by={by}" if by else ""
    formula = f"y ~ brad(x, z, knots=25, df=4, center={center}{suffix})"
    model = mb.gamboost(formula, d, weights=weights, weight_policy="raw", control=mb.boost_control(150))
    explicit = mb.gamboost("y ~ bols(x)", d, learners=[learner], weights=weights,
                           weight_policy="raw", control=mb.boost_control(150))
    np.testing.assert_allclose(model.fitted_, explicit.fitted_, atol=1e-12)
    np.testing.assert_allclose(model.predict(d, type="link"), model.fitted_, atol=1e-12)
    new = surface(37)
    prediction = model.predict(new, type="link")
    assert prediction.shape == (37,)
    np.testing.assert_allclose(prediction, explicit.predict(new, type="link"), atol=1e-12)
    np.testing.assert_allclose(learner.design(d), learner.X, atol=1e-12)
    effects = model.partial_effects(newdata=new)
    np.testing.assert_allclose(sum(v for _, v in effects.values()) + model.offset, prediction, atol=1e-12)
    path = tmp_path / "radial.json"
    mb.save_model(model, path)
    for restored in [mb.load_model(path), pickle.loads(pickle.dumps(model))]:
        np.testing.assert_allclose(restored.predict(new, type="link"), prediction, atol=1e-12)
    sliced = model[:40]
    np.testing.assert_allclose(sliced.predict(new, type="link"), model.predict(new, mstop=40, type="link"), atol=1e-12)


def test_radial_formula_cvrisk_and_distributional_prediction():
    d = surface(90)
    model = mb.gamboost("y ~ brad(x, z, knots=15)", d, control=mb.boost_control(30))
    cv = model.cvrisk(B=3, type="kfold", _inner=True)
    assert np.all(np.isfinite(cv.risk_matrix))
    lss = mb.gamboostLSS({"mu": "y ~ brad(x, z, knots=15)", "sigma": "y ~ bols(x)"},
                         d, families=mb.GaussianLSS(), control=mb.boost_control(30))
    predictions = lss.predict(surface(23), type="response")
    assert all(np.asarray(v).shape == (23,) for v in predictions.values())
    assert np.all(np.isfinite(predictions["mu"]))


def test_radial_invalid_locations_and_formula_arguments():
    d = surface(20)
    learner = mb.Brad(["x", "z"], d, knots=10)
    with pytest.raises(ValueError, match="finite"):
        learner.design({"x": [np.nan], "z": [0.]})
    with pytest.raises(KeyError):
        learner.design({"x": [0.]})
    with pytest.raises(ValueError, match="unknown brad parameter"):
        mb.gamboost("y ~ brad(x, z, thetta=1)", d)


def test_one_coordinate_formula_and_three_coordinate_design():
    from mboostrs.formula import expand_formula

    d = surface(50)
    assert expand_formula("y ~ . + brad(x,z)", d) == "y ~ b + brad(x,z)"
    model = mb.gamboost("y ~ brad(x, knots=12)", d, control=mb.boost_control(30))
    assert model.predict(surface(11), type="link").shape == (11,)
    radial = mb.Brad(["x", "z", "b"], d, knots=12)
    assert radial.design(surface(17)).shape == (17, 12)


@pytest.mark.r_parity
def test_r_frontend_replays_the_same_weighted_radial_fit():
    import rpy2.robjects as ro

    d = surface(90)
    weights = np.arange(90) % 4 + 1.0
    formula = "y ~ brad(x,z,knots=20,df=4,center=True)"
    py = mb.gamboost(formula, d, weights=weights, weight_policy="raw", control=mb.boost_control(80))
    ro.r("stopifnot(requireNamespace('mboostrs', quietly=TRUE))")
    ro.globalenv["d"] = ro.DataFrame({k: ro.FloatVector(v) for k,v in d.items()})
    ro.globalenv["w"] = ro.FloatVector(weights)
    ro.r("r <- mboostrs::gamboost(y~brad(x,z,knots=20,df=4,center=TRUE), d, "
         "weights=w, weight_policy='raw', control=mboostrs::boost_control(80))")
    new = surface(27)
    ro.globalenv["new"] = ro.DataFrame({k: ro.FloatVector(v) for k,v in new.items()})
    np.testing.assert_allclose(py.fitted_, np.asarray(ro.r("r$fitted")), atol=1e-9)
    np.testing.assert_allclose(py.predict(new, type="link"), np.asarray(ro.r("as.numeric(predict(r,new))")), atol=1e-9)


@pytest.mark.parametrize("kernel", ["matern12", "matern32", "matern52", "rbf"])
@pytest.mark.parametrize("centre_method", ["farthest", "density"])
def test_brad_scaled_ard_kernels_replay_and_serialize(kernel, centre_method, tmp_path):
    d = surface(140)
    new = surface(35)
    ard = {"x": 2.0, "z": 0.5}
    formula = (
        f"y ~ brad(x, z, knots=30, df=6, scale=True, kernel='{kernel}', "
        f"centre_method='{centre_method}', theta_scale=0.8, weights=ard, seed=7)"
    )
    model = mb.gamboost(formula, d, env={"ard": ard}, control=mb.boost_control(80))
    pred = model.predict(new, type="link")
    assert pred.shape == (35,)
    assert np.all(np.isfinite(pred))

    # Explicit Brad matches formula bit-for-bit
    explicit_learner = mb.Brad(
        ["x", "z"], d, knots=30, df=6, scale=True, kernel=kernel,
        centre_method=centre_method, theta_scale=0.8, weights=ard, seed=7,
    )
    explicit = mb.gamboost("y ~ bols(x)", d, learners=[explicit_learner], control=mb.boost_control(80))
    np.testing.assert_allclose(model.fitted_, explicit.fitted_, atol=1e-12)
    np.testing.assert_allclose(pred, explicit.predict(new, type="link"), atol=1e-12)

    # JSON save/load and pickle round-trip preserve exact predictions
    path = tmp_path / f"brad_{kernel}_{centre_method}.json"
    mb.save_model(model, path)
    for restored in [mb.load_model(path), pickle.loads(pickle.dumps(model))]:
        np.testing.assert_allclose(restored.predict(new, type="link"), pred, atol=1e-12)


def test_brad_scale_true_is_unit_invariant_and_ard_suppresses_noise():
    rng = np.random.default_rng(42)
    n_tr, n_te = 220, 80
    x1_tr, x2_tr = rng.uniform(-2.0, 2.0, size=(2, n_tr))
    x1_te, x2_te = rng.uniform(-2.0, 2.0, size=(2, n_te))
    y_tr = np.sin(x1_tr * x2_tr) + 0.05 * rng.normal(size=n_tr)
    y_te = np.sin(x1_te * x2_te)

    # Unit invariance: rescaling x2 by 1e5 must produce identical predictions under scale=True
    d1 = {"x1": x1_tr, "x2": x2_tr, "y": y_tr}
    d2 = {"x1": x1_tr, "x2": x2_tr * 1e5, "y": y_tr}
    t1 = {"x1": x1_te, "x2": x2_te}
    t2 = {"x1": x1_te, "x2": x2_te * 1e5}
    m1 = mb.gamboost(
        "y ~ brad(x1, x2, knots=50, df=12, scale=True, kernel='matern32', centre_method='density', seed=1)",
        d1, control=mb.boost_control(120),
    )
    m2 = mb.gamboost(
        "y ~ brad(x1, x2, knots=50, df=12, scale=True, kernel='matern32', centre_method='density', seed=1)",
        d2, control=mb.boost_control(120),
    )
    np.testing.assert_allclose(m1.predict(t1), m2.predict(t2), atol=1e-9)

    # ARD weighting suppresses irrelevant noise coordinates in higher dimensions
    d_noisy = dict(d1)
    t_noisy = dict(t1)
    for k in range(5):
        d_noisy[f"n{k}"] = rng.normal(size=n_tr)
        t_noisy[f"n{k}"] = rng.normal(size=n_te)
    cols = ", ".join(["x1", "x2"] + [f"n{k}" for k in range(5)])
    m_iso = mb.gamboost(
        f"y ~ brad({cols}, knots=80, df=16, scale=True, kernel='matern32', centre_method='density', seed=2)",
        d_noisy, control=mb.boost_control(200),
    )
    ard_w = {"x1": 1.0, "x2": 1.0, **{f"n{k}": 0.02 for k in range(5)}}
    m_ard = mb.gamboost(
        f"y ~ brad({cols}, knots=80, df=16, scale=True, kernel='matern32', centre_method='density', weights=ard, seed=2)",
        d_noisy, env={"ard": ard_w}, control=mb.boost_control(200),
    )
    mse_iso = float(np.mean((y_te - m_iso.predict(t_noisy)) ** 2))
    mse_ard = float(np.mean((y_te - m_ard.predict(t_noisy)) ** 2))
    assert mse_ard < 0.5 * mse_iso


def test_brad_extended_validation_errors():
    d = surface(30)
    with pytest.raises(ValueError, match="kernel"):
        mb.Brad(["x", "z"], d, kernel="cosine")
    with pytest.raises(ValueError, match="centre_method"):
        mb.Brad(["x", "z"], d, centre_method="kmeans")
    with pytest.raises(ValueError, match="weights length"):
        mb.Brad(["x", "z"], d, weights=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="not found in env"):
        mb.gamboost("y ~ brad(x, z, scale=True, weights=missing_w)", d)
