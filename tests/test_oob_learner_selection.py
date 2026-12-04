"""Out-of-fold base-learner selection: `boost_control(selection="oob" | "cv")`.

The in-sample rule selects the learner whose fit to the negative gradient
leaves the smallest residual on the rows it was fitted to, which favours
learners with many effective degrees of freedom (Hofner et al. 2011). The
out-of-fold rules measure that residual on held-out folds and apply the
winner's full-data fit.
"""

import warnings

import numpy as np
import pytest

import mboostrs as mb
from mboostrs.gamlss import GaussianLSS

FORMULA = ("y ~ bbs(x1, df=4) + bbs(x1, center=TRUE) %X% bbs(x2, center=TRUE)"
           " + bbs(x3, df=4)")


def _data(n=600, seed=1):
    rng = np.random.default_rng(seed)
    x1, x2, x3 = (rng.uniform(0, 1, n) for _ in range(3))
    y = np.sin(2 * np.pi * x1) + rng.normal(0, 0.6, n)
    return {"x1": x1, "x2": x2, "x3": x3, "y": y}


def _fit(data, selection, *, mstop=200, seed=3, weights=None, folds=5):
    control = mb.boost_control(mstop, 0.1, selection=selection,
                               selection_folds=folds, selection_seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.gamboost(FORMULA, data=data, control=control, weights=weights)


def _shares(model):
    selected = np.asarray(model._selected)
    return [float(np.mean(selected == j)) for j in range(len(model._learner_names))]


@pytest.fixture(scope="module")
def fits():
    data = _data()
    out = {rule: _fit(data, rule) for rule in ("inbag", "oob", "cv")}
    return out


def test_out_of_fold_rules_stop_selecting_the_tensor(fits):
    inbag, oob, cv = (_shares(fits[rule]) for rule in ("inbag", "oob", "cv"))
    # Learners: 0 = bbs(x1), 1 = the centered x1-x2 tensor, 2 = bbs(x3).
    # In sample, the tensor's extra degrees of freedom win most steps.
    assert inbag[1] > 0.6, inbag
    # Summed over all five folds, x1 wins almost every step.
    assert cv[0] > 0.9 and cv[1] < 0.05 and cv[2] < 0.05, cv
    # One held-out fold of 120 rows per step is a noisy score: the tensor is
    # selected far less often than in sample, and once the signal is fitted
    # the noise spline wins about a quarter of the steps by chance.
    assert oob[1] < 0.4 * inbag[1], (oob, inbag)
    assert oob[0] == max(oob), oob


def test_selection_record_is_on_the_execution_report(fits):
    inbag = fits["inbag"].execution_report()
    assert inbag.selection_fold == () and inbag.selection_criterion == ()
    assert "selection_is_not_inbag" not in inbag.fallback_reasons

    oob = fits["oob"].execution_report()
    assert len(oob.selection_fold) == 200 == len(oob.selection_criterion)
    assert all(fold in range(5) for fold in oob.selection_fold)
    assert all(np.isfinite(value) and value >= 0 for value in oob.selection_criterion)
    # A Gaussian fit of linear learners selects out of fold from cached
    # cross-products.
    assert oob.route == "gaussian_gram_oof"
    assert oob.fallback_reasons == ()
    assert fits["cv"].execution_report().route == "gaussian_gram_oof"

    cv = fits["cv"].execution_report()
    assert cv.selection_fold == (None,) * 200
    # Summed over all five folds the criterion is larger than over one.
    assert np.mean(cv.selection_criterion) > 2 * np.mean(oob.selection_criterion)

    sliced = fits["oob"][50].execution_report()
    assert sliced.selection_fold == oob.selection_fold[:50]
    assert sliced.to_dict()["selection_criterion"] == list(oob.selection_criterion[:50])


def test_other_families_select_out_of_fold_on_the_general_route():
    data = _data(n=300, seed=2)
    control = mb.boost_control(40, 0.1, selection="oob", selection_seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.gamboost(FORMULA, data=data, control=control, family=mb.Laplace())
    report = model.execution_report()
    assert report.route != "gaussian_gram_oof"
    assert "selection_is_not_inbag" in report.fallback_reasons
    assert len(report.selection_fold) == 40


def test_seed_reproduces_the_path_and_changes_it():
    data = _data(n=300, seed=4)
    first = _fit(data, "oob", mstop=80, seed=11)
    again = _fit(data, "oob", mstop=80, seed=11)
    other = _fit(data, "oob", mstop=80, seed=12)
    assert first._selected == again._selected
    np.testing.assert_array_equal(first.fitted(), again.fitted())
    assert (first.execution_report().selection_fold
            == again.execution_report().selection_fold)
    assert (first.execution_report().selection_fold
            != other.execution_report().selection_fold)


def test_unseeded_control_records_the_seed_it_drew():
    control = mb.boost_control(50, 0.1, selection="oob")
    assert isinstance(control.selection_seed, int)
    assert mb.boost_control(50, 0.1).selection_seed is None
    data = _data(n=200, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.gamboost(FORMULA, data=data, control=control)
        replay = mb.gamboost(FORMULA, data=data, control=model.control)
    assert model._selected == replay._selected


def test_default_is_inbag_and_identical_to_explicit_inbag():
    data = _data(n=300, seed=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = mb.gamboost(FORMULA, data=data, control=mb.boost_control(60, 0.1))
    explicit = _fit(data, "inbag", mstop=60)
    assert mb.boost_control().selection == "inbag"
    assert default._selected == explicit._selected
    np.testing.assert_array_equal(default.fitted(), explicit.fitted())


def test_zero_weight_rows_take_no_part_in_selection():
    data = _data(n=400, seed=7)
    weights = np.ones(400)
    weights[::5] = 0.0
    clean = _fit(data, "oob", mstop=60, weights=weights)
    data["y"] = data["y"].copy()
    data["y"][::5] = 1e3
    dirty = _fit(data, "oob", mstop=60, weights=weights)
    assert clean._selected == dirty._selected
    assert (clean.execution_report().selection_fold
            == dirty.execution_report().selection_fold)
    np.testing.assert_allclose(clean.execution_report().selection_criterion,
                               dirty.execution_report().selection_criterion,
                               rtol=1e-9)


def test_growing_an_out_of_fold_model_refits_the_same_prefix():
    data = _data(n=300, seed=8)
    short = _fit(data, "oob", mstop=40)
    grown = short.continue_to(80)
    full = _fit(data, "oob", mstop=80)
    assert grown._selected == full._selected
    np.testing.assert_allclose(grown.fitted(), full.fitted(), rtol=0, atol=1e-10)


def test_glmboost_and_trees_select_out_of_fold():
    rng = np.random.default_rng(9)
    n = 300
    data = {f"x{j}": rng.normal(size=n) for j in range(6)}
    data["y"] = 2.0 * data["x0"] + rng.normal(size=n)
    control = mb.boost_control(60, 0.1, selection="cv", selection_seed=1)
    glm = mb.glmboost("y ~ x0 + x1 + x2 + x3 + x4 + x5", data=data, control=control)
    assert glm.execution_report().selection_fold == (None,) * 60
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trees = mb.gamboost("y ~ btree(x0) + btree(x1) + btree(x2)", data=data,
                            control=mb.boost_control(60, 0.1, selection="oob",
                                                     selection_seed=1))
    assert len(trees.execution_report().selection_fold) == 60
    assert np.mean(np.asarray(trees._selected) == 0) > 0.6


@pytest.mark.parametrize("method", ["cyclic", "noncyclic"])
def test_gamboostlss_selects_out_of_fold(method):
    rng = np.random.default_rng(10)
    n = 500
    x1, x2, x3 = (rng.uniform(0, 1, n) for _ in range(3))
    data = {"x1": x1, "x2": x2, "x3": x3,
            "y": np.sin(2 * np.pi * x1) + rng.normal(0, np.exp(-0.5 + 0.5 * x3), n)}
    formulas = {"mu": FORMULA, "sigma": "y ~ bbs(x3, df=4) + bbs(x2, df=4)"}

    def fit(selection):
        control = mb.boost_control(150, 0.1, selection=selection, selection_seed=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return mb.gamboostLSS(formulas, data=data, families=GaussianLSS(),
                                  control=control, method=method)

    inbag, oob = fit("inbag"), fit("oob")
    report = oob.execution_report()
    updates = len(report.selection_fold)
    assert updates == len(report.selection_criterion) > 0
    assert all(fold in range(5) for fold in report.selection_fold)
    assert inbag.execution_report().selection_fold == ()

    def tensor_share(model):
        mu = model.selected_which(parameter="mu")
        return np.mean(["%X%" in name or "x2" in name for name in mu])

    assert tensor_share(oob) < 0.5 * tensor_share(inbag), (
        tensor_share(oob), tensor_share(inbag))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"selection": "outofbag"}, "selection must be"),
        ({"selection": "oob", "selection_folds": 1}, "selection_folds"),
        ({"selection": "oob", "selection_folds": 2.5}, "selection_folds"),
        ({"selection": "oob", "selection_seed": -1}, "selection_seed"),
        ({"selection": "oob", "selection_seed": 2**64}, "selection_seed"),
    ],
)
def test_invalid_selection_arguments_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        mb.boost_control(10, 0.1, **kwargs)


def test_more_folds_than_weighted_rows_is_refused():
    data = _data(n=40, seed=12)
    weights = np.zeros(40)
    weights[:3] = 1.0
    with pytest.raises(ValueError, match="at least 5 observations with positive weight"):
        _fit(data, "oob", mstop=10, weights=weights)
