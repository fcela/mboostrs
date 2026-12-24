"""Regression tests for bugs reported by agents using the installed package."""

import pickle
import subprocess
import sys
import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=(2, n))
    t = np.exp(0.5 * x + rng.normal(size=n))
    c = np.exp(rng.normal(1, 1, n))
    return pl.DataFrame({
        "x": x, "z": z, "y": np.sin(x) * z + rng.normal(0, 0.3, n),
        "time": np.minimum(t, c), "event": (t <= c).astype(int),
        "hour": rng.uniform(0.5, 23.0, n),
    })


@pytest.mark.parametrize("family", [mb.Lognormal, mb.Weibull, mb.CoxPH])
def test_tune_mstop_accepts_a_survival_response(family):
    tuned = mb.tune_mstop("Surv(time, event) ~ bbs(x, df=4)", _frame(), family=family(),
                          folds=3, start=40, max_mstop=80)
    assert 1 <= tuned.mstop <= 80


def test_gamlss_summary_prints_a_tensor_term():
    fit = mb.gamlss({"mu": "y ~ bbs(x, knots=5, df=3) %X% bbs(z, knots=5, df=3)", "sigma": "y ~ 1"},
                    _frame())
    assert "%X%" in str(fit.summary())


def test_dirichlet_simulate_draws_each_row_from_its_own_parameters():
    params = {"a1": np.array([20.0, 1.0]), "a2": np.array([1.0, 20.0]), "a3": np.array([1.0, 1.0])}
    family = mb.DirichletLSS(3)
    assert family.simulate(params, rng=np.random.default_rng(0)).shape == (2, 3)
    draws = family.simulate(params, rng=np.random.default_rng(0), size=(20000, 2))
    np.testing.assert_allclose(draws.mean(axis=0),
                               [[20 / 22, 1 / 22, 1 / 22], [1 / 22, 20 / 22, 1 / 22]], atol=0.01)
    with pytest.raises(ValueError, match="parameter rows"):
        family.simulate(params, size=5)


def test_binomiallss_scores_proportions_only_with_their_trials():
    from math import comb

    family = mb.BinomialLSS()
    params = {"mu": np.array([0.4, 0.4])}
    with pytest.raises(ValueError, match="size=trials"):
        family.pdf(np.array([0.3, 1.0]), params)
    trials = np.array([10.0, 4.0])
    np.testing.assert_allclose(
        family.pmf(np.array([3.0, 1.0]), params, size=trials),
        [comb(10, 3) * 0.4**3 * 0.6**7, comb(4, 1) * 0.4 * 0.6**3])


def test_gamlss_names_the_route_for_a_multivariate_response():
    d = pl.DataFrame({"x": [0.0, 1.0], "a": [0.2, 0.3], "b": [0.8, 0.7]})
    with pytest.raises(ValueError, match="gamboostLSS"):
        mb.gamlss({"a1": "cbind(a, b) ~ bols(x)"}, d, family=mb.DirichletLSS(2))


@pytest.mark.parametrize("knots", [
    "boundary_knots=(0.0, 24.0)", "boundary_knots=[0, 24]", "boundary.knots=c(0, 24)"])
def test_a_cyclic_smooth_wraps_at_the_stated_period(knots):
    fit = mb.gamboost(f"y ~ bbs(hour, cyclic=True, {knots})", _frame(),
                      control=mb.boost_control(50))
    ends = fit.predict(newdata=pl.DataFrame({"hour": [0.0, 24.0]}))
    assert ends[0] == pytest.approx(ends[1], abs=1e-8)


def test_a_cyclic_smooth_matches_mboost():
    # R: h <- seq(0.3, 23.8, length.out=60); y <- sin(2*pi*(h-22)/24) + 0.1*cos(5*h)
    # predict(mboost(y ~ bbs(h, cyclic=TRUE, boundary.knots=c(0,24)),
    #                control=boost_control(mstop=200)), data.frame(h=c(0,6,12,23.9)))
    h = np.linspace(0.3, 23.8, 60)
    d = pl.DataFrame({"h": h, "y": np.sin(2 * np.pi * (h - 22) / 24) + 0.1 * np.cos(5 * h)})
    fit = mb.gamboost("y ~ bbs(h, cyclic=True, boundary_knots=(0, 24))", d,
                      control=mb.boost_control(200))
    np.testing.assert_allclose(fit.predict(newdata=pl.DataFrame({"h": [0.0, 6.0, 12.0, 23.9]})),
                               [0.5007213178, 0.8659707355, -0.4999698479, 0.4778925253], atol=1e-7)


def test_reml_boundary_knots_accept_a_tuple():
    d = _frame()
    pair = mb.gam("y ~ bbs(hour, boundary_knots=(0, 24))", d).predict(d)
    np.testing.assert_allclose(pair, mb.gam("y ~ bbs(hour, boundary.knots=c(0, 24))", d).predict(d))


def _crps(family, y, params):
    from mboostrs.distribution_evaluation import _crps_quadrature

    return _crps_quadrature(family, np.asarray(y, float),
                            {k: np.full(len(y), float(v)) for k, v in params.items()})


@pytest.mark.parametrize("df", [2.0, 3.0, 8.0])
def test_quadrature_crps_matches_simulation_under_heavy_tails(df):
    y = np.array([-3.0, 0.0, 1.5, 40.0])
    got = _crps(mb.StudentTLSS(), y, {"mu": 0.0, "sigma": 1.0, "df": df})
    rng = np.random.default_rng(0)
    draws, other = rng.standard_t(df, (2, 4_000_000))
    want = [np.mean(np.abs(draws - v)) - 0.5 * np.mean(np.abs(draws - other)) for v in y]
    np.testing.assert_allclose(got, want, rtol=0.01)


def test_crps_is_withheld_when_its_integral_does_not_converge():
    assert _crps(mb.BCTLSS(), [1.0], {"mu": 1.0, "sigma": 1.0, "nu": 0.0, "tau": 2.0}) is None


def test_all_linear_gamlss_failure_does_not_blame_smooth_terms():
    rng = np.random.default_rng(0)
    d = pl.DataFrame({"x": rng.normal(size=30), "y": np.repeat([0.0, 1.0], 15)})
    forms = {k: "y ~ bols(x)" for k in ("mu", "sigma", "nu", "tau")}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mb.gamlss(forms, d, family=mb.JSULSS())
    except (ValueError, RuntimeError) as exc:
        assert "the smooth terms are ." not in str(exc)


def test_a_model_built_from_a_kumo_specification_can_be_pickled():
    class Spec:
        target, fidelity = "y", {"r2": 0.5}

        def to_dict(self):
            return {"target": "y"}

        def __reduce__(self):
            raise TypeError("cannot pickle")

    d = _frame()
    model = mb.staged(d, "y", "bbs(x, df=4)", folds=3, max_mstop=30)
    model.surrogate_spec = Spec()
    again = pickle.loads(pickle.dumps(model))
    assert again.fidelity()["r2"] == 0.5
    np.testing.assert_array_equal(again.predict(d), model.predict(d))


def test_a_recorded_kumo_specification_adds_the_same_columns():
    kumo = pytest.importorskip("onceover_kumo")
    from mboostrs._surrogate_evidence import SurrogateUnavailable, load_kumo_model
    from mboostrs.staged import _RecordedSpec

    try:
        model = load_kumo_model("auto")
    except SurrogateUnavailable as exc:
        pytest.skip(str(exc))
    rng = np.random.default_rng(4)
    a, b, c = np.exp(rng.normal(0, 1.2, (3, 300)))
    d = pl.DataFrame({"a": a, "b": b, "c": c,
                      "y": np.log(a) + np.log(b) - np.log(c) + rng.normal(0, 0.2, 300)})
    spec = model.discover_dgp_spec(d, "y", seed=0)
    assert isinstance(spec, kumo.DgpSpec)
    new = d.with_columns(pl.when(pl.int_range(300) == 3).then(None).otherwise("a").alias("a"))
    want = spec.apply_transforms(new, include_indices=True)
    got = pickle.loads(pickle.dumps(_RecordedSpec.of(spec))).apply_transforms(new)
    assert got.columns == want.columns and got.width > d.width
    for name in want.columns:
        np.testing.assert_allclose(got[name].to_numpy(), want[name].to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("command", [["sig", "tune_mstop"], ["guide", "task:panel"]])
def test_the_guide_commands_run_without_altair(command):
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.partition('.')[0] == 'altair': raise ModuleNotFoundError(name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "from mboostrs.__main__ import main\n"
            f"sys.exit(main({command!r}))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert command[-1].rpartition(":")[2] in done.stdout


@pytest.mark.parametrize("term", ["bols", "bbs", "brandom", "btree", "bmrf", "bmono"])
def test_a_formula_term_has_a_card(term):
    card = mb.agent.api_card(term)
    assert card.startswith(f"{term}(column, ") and "by" in card


def _panel():
    rng = np.random.default_rng(0)
    t = np.arange(600) // 10
    g = np.tile(np.arange(10), 60)
    return t, pl.DataFrame({
        "x": rng.uniform(size=600), "g": [f"s{i}" for i in g], "h": [f"h{i % 5}" for i in g],
        "y": rng.normal(size=10)[g] + rng.normal(size=600)})


def test_tune_mstop_accepts_index_pairs():
    t, d = _panel()
    pairs = [(np.flatnonzero(t < a), np.flatnonzero((t >= a) & (t < b)))
             for a, b in ((30, 41), (41, 50), (50, 60))]
    tuned = mb.tune_mstop("y ~ bbs(x) + brandom(g)", d, folds=pairs, start=40, max_mstop=80)
    assert len(tuned.fold_scores) == 3


def test_group_fold_warning_is_one_line_and_absent_for_time_folds():
    t, d = _panel()
    spec = {"a": "bbs(x) + brandom(g, df=4) + brandom(h, df=2)"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.compare_specifications(spec, d, "y", folds=mb.rolling_folds(600, B=3, time=t), mstop=20)
    assert not any("split its groups" in str(w.message) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.compare_specifications(spec, d, "y", folds=3, mstop=20)
    told = [str(w.message) for w in caught if "split its groups" in str(w.message)]
    assert len(told) == 1 and "brandom(g), brandom(h)" in told[0]


@pytest.mark.parametrize("value", [0.0, 0.1, 1 / 3, 7.0])
@pytest.mark.parametrize("fit", [mb.gam, mb.gamlss])
def test_a_constant_column_does_not_change_the_other_terms(fit, value):
    rng = np.random.default_rng(0)
    n, t = 2000, np.repeat(np.arange(100.0), 20)
    s, c = np.sin(2 * np.pi * t / 365), np.cos(2 * np.pi * t / 365)
    x, v = rng.normal(size=(2, n))
    d = pl.DataFrame({"s": s, "c": c, "x": x, "v": v, "z": np.full(n, value),
                      "y": 0.06 * s - 0.03 * c + 0.2 * x + 0.1 * v + rng.normal(0, 0.1, n)})
    new = d[:1].with_columns(s=pl.lit(-1.0), c=pl.lit(0.0), x=pl.lit(1.0), v=pl.lit(1.0))
    family = {} if fit is mb.gam else {"family": mb.GaussianLSS()}

    def predicted(terms):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            formula = "y ~ " + " + ".join(terms)
            if fit is mb.gamlss:
                formula = {"mu": formula, "sigma": "y ~ 1"}
            model = fit(formula, d, **family)
            out = model.predict(new, extrapolation="allow")
        return np.asarray(out["mu"] if isinstance(out, dict) else out, dtype=float).ravel()[0]

    base = ["bols(s)", "bols(c)", "bols(x)", "bols(v)"]
    reference = predicted(base)
    for place in range(5):
        assert predicted(base[:place] + ["bols(z)"] + base[place:]) == pytest.approx(
            reference, abs=1e-5)
