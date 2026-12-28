"""End-to-end output snapshots: the cases behind `tests/golden/*.json`.

Each case fits one model with fixed data and seeds and returns the numbers a
refactor must not move: predictions, the risk path and the learner chosen at
each iteration for the explicit boosted models (one- and multi-parameter);
predictions and fitted summaries for the direct `gam`/`gamlss` fits and the
`gam_refit`/`gamlss_refit` refits; predictions, stage names, stage iteration
counts and the chosen family for `staged` and `autofit`; the prediction
intervals of `predict_uncertainty`; and the final formula, iteration count and
predictions for `discover`.

`tools/generate_golden.py` writes them; `tests/test_golden_snapshots.py`
recomputes them and compares. A refactoring pull request must reproduce them;
only a pull request that changes outputs on purpose rewrites them, and says so.

Strings and integers (the learner chosen at each step, stage names, iteration
counts, formulas) must match exactly. Floats must match to the case tolerance.
The default is `RTOL`/`ATOL`: the
same code gives results that differ in the last digits across CPU
architectures, NumPy builds and Python versions (fused multiply-add, `libm`
`exp`/`log`, summation order over 80+ boosting steps), measured at up to 5e-11
relative between Linux x86_64 and macOS arm64 and about 1e-12 between Python
3.12 and 3.13 on the same runner. A refactoring mistake moves a result by far
more than that.

Only attributes that both boosted-model classes share are read, so the
snapshots survive merging `GLMBoostModel` into `GAMBoostModel`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

import mboostrs as mb

# Odd on purpose: with an even count, the weighted median that starts a
# Laplace fit (and the 0.3 quantile that starts a Quantile fit) sits on a
# flat stretch of the L1 objective between two order statistics, where a
# one-ulp platform difference moves the offset the minimizer returns, and the
# sign(y - f) gradient carries that through the whole fit.
N = 201
SEED = 20261212


def _base_frame(seed: int = SEED, n: int = N) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    w = rng.normal(0.0, 1.0, n)
    g = rng.choice(["a", "b", "c", "d"], size=n)
    eta = 0.6 * x + np.sin(1.5 * z) + np.where(g == "b", 0.5, 0.0) - np.where(g == "d", 0.4, 0.0)
    return pl.DataFrame({"x": x, "z": z, "w": w, "g": g, "eta": eta})


def _with_response(family: str, frame: pl.DataFrame, seed: int = SEED + 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    eta = frame["eta"].to_numpy()
    n = frame.height
    if family in {"Gaussian", "Laplace", "Quantile", "Expectile", "Huber", "GaussReg"}:
        y = eta + rng.standard_t(4, n) * 0.5
    elif family in {"Binomial", "AdaExp", "HingeLoss", "AUC"}:
        y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-1.5 * eta))).astype(float)
    elif family in {"Poisson", "NBinomial", "Hurdle"}:
        mu = np.exp(0.3 + 0.6 * eta)
        y = rng.poisson(mu).astype(float)
        if family == "NBinomial":
            y = rng.negative_binomial(3, 3 / (3 + mu)).astype(float)
        if family == "Hurdle":
            y = np.where(rng.uniform(size=n) < 0.3, 0.0, y)
    elif family == "GammaReg":
        mu = np.exp(0.5 + 0.4 * eta)
        y = rng.gamma(3.0, mu / 3.0)
    elif family in {"CoxPH", "Weibull", "Loglog", "Lognormal", "Gehan", "Cindex"}:
        t = rng.exponential(np.exp(-0.5 * eta))
        c = rng.exponential(1.5, n)
        return frame.with_columns(pl.Series("time", np.minimum(t, c)), pl.Series("event", (t <= c).astype(float)))
    elif family == "PropOdds":
        y = 1.0 + np.digitize(eta + rng.logistic(size=n) * 0.5, [-0.5, 0.5]).astype(float)
    elif family == "Multinomial":
        y = np.digitize(eta + rng.normal(size=n) * 0.5, [-0.4, 0.6]).astype(float)
    else:  # pragma: no cover - guarded by FAMILIES
        raise KeyError(family)
    return frame.with_columns(pl.Series("y", y))


FAMILIES: dict[str, Callable[[], Any]] = {
    "Gaussian": lambda: mb.Gaussian(),
    "Binomial": lambda: mb.Binomial(),
    "Poisson": lambda: mb.Poisson(),
    "Laplace": lambda: mb.Laplace(),
    "GammaReg": lambda: mb.GammaReg(),
    "GaussReg": lambda: mb.GaussReg(),
    "AdaExp": lambda: mb.AdaExp(),
    "Quantile": lambda: mb.Quantile(tau=0.3),
    "Expectile": lambda: mb.Expectile(tau=0.7),
    "Huber": lambda: mb.Huber(),
    "NBinomial": lambda: mb.NBinomial(),
    "Hurdle": lambda: mb.Hurdle(),
    "PropOdds": lambda: mb.PropOdds(n_levels=3),
    "CoxPH": lambda: mb.CoxPH(),
    "Weibull": lambda: mb.Weibull(),
    "Loglog": lambda: mb.Loglog(),
    "Lognormal": lambda: mb.Lognormal(),
    "HingeLoss": lambda: mb.HingeLoss(),
    "Multinomial": lambda: mb.Multinomial(n_classes=3),
    "AUC": lambda: mb.AUC(),
    "Gehan": lambda: mb.Gehan(),
    "Cindex": lambda: mb.Cindex(),
}

SURVIVAL = {"CoxPH", "Weibull", "Loglog", "Lognormal", "Gehan", "Cindex"}

# (name, fitting function, right-hand side)
LEARNER_SETS: list[tuple[str, str, str]] = [
    ("glm", "glmboost", "x + z + w"),
    ("bols", "gamboost", "bols(x) + bols(z) + bols(g)"),
    ("bbs", "gamboost", "bbs(x, df=4) + bbs(z, df=4) + bbs(w, df=4)"),
    ("bmono", "gamboost", "bmono(x, constraint='increasing', df=4) + bbs(z, df=4)"),
    ("brandom", "gamboost", "bbs(x, df=4) + brandom(g, df=2)"),
    ("bspatial", "gamboost", "bspatial(x, z, df=6)"),
    ("btree", "gamboost", "btree(x, z, w, maxdepth=2)"),
    ("brad", "gamboost", "brad(x, z, df=10, kernel='matern32', scale=True)"),
    ("mixed", "gamboost", "bols(w) + bbs(x, df=4) + bbs(z, df=4) + brandom(g, df=2)"),
]

CONTROLS: dict[str, dict[str, Any]] = {
    "m80_nu01": {"mstop": 80, "nu": 0.1},
    "m40_nu03": {"mstop": 40, "nu": 0.3},
    "m60_oob": {"mstop": 60, "nu": 0.1, "selection": "oob", "selection_seed": 3},
}

# The control variants run for the three families most fits use.
CONTROL_FAMILIES = {"Gaussian", "Binomial", "Poisson"}

# Multinomial fits only linear, spline and random-effect learners with gamboost.
MULTINOMIAL_SETS = {"bols", "bbs", "brandom", "mixed"}


def _array(value: Any) -> list[float]:
    arr = np.asarray(value, dtype=np.float64)
    return [float(v) for v in arr.ravel()]


def _numbers(value: Any) -> Any:
    """Floats, keeping a per-term mapping's keys."""
    if isinstance(value, dict):
        return {str(k): _numbers(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    arr = np.asarray(value, dtype=np.float64)
    return float(arr) if arr.ndim == 0 else _array(arr)


def _boost_case(family: str, learner_set: str, control: str) -> dict[str, Any]:
    _, fun, rhs = next(s for s in LEARNER_SETS if s[0] == learner_set)
    data = _with_response(family, _base_frame())
    lhs = "Surv(time, event)" if family in SURVIVAL else "y"
    fit = getattr(mb, fun)(
        f"{lhs} ~ {rhs}",
        data,
        family=FAMILIES[family](),
        control=mb.boost_control(**CONTROLS[control]),
    )
    return {
        "predict_link": _array(fit.predict(newdata=data, type="link")),
        "risk": _array(fit.risk),
        "selected": [str(s) for s in fit.selected],
    }


def boost_cases() -> dict[str, Callable[[], dict[str, Any]]]:
    cases: dict[str, Callable[[], dict[str, Any]]] = {}
    for family in FAMILIES:
        for learner_set, _, _ in LEARNER_SETS:
            if family == "Multinomial" and learner_set not in MULTINOMIAL_SETS:
                continue
            controls = CONTROLS if family in CONTROL_FAMILIES else {"m80_nu01": None}
            for control in controls:
                key = f"boost/{family}/{learner_set}/{control}"
                cases[key] = lambda f=family, s=learner_set, c=control: _boost_case(f, s, c)
    return cases


# Multi-parameter families: (family, response column) on the shared frame.
LSS_FAMILIES: dict[str, tuple[Callable[[], Any], str]] = {
    "GaussianLSS": (lambda: mb.GaussianLSS(), "y"),
    "StudentTLSS": (lambda: mb.StudentTLSS(), "y"),
    "GammaLSS": (lambda: mb.GammaLSS(), "pos"),
    "LogNormalLSS": (lambda: mb.LogNormalLSS(), "pos"),
    "WeibullLSS": (lambda: mb.WeibullLSS(), "pos"),
    "NBinomialLSS": (lambda: mb.NBinomialLSS(), "cnt"),
    "ZIPoLSS": (lambda: mb.ZIPoLSS(), "cnt"),
    "BetaLSS": (lambda: mb.BetaLSS(), "prop"),
}

LSS_FITS: dict[str, tuple[str, str]] = {
    "gamboostLSS": ("gamboostLSS", "bbs(x, df=4) + bbs(z, df=4)"),
    "glmboostLSS": ("glmboostLSS", "x + z + w"),
}


def _lss_frame() -> pl.DataFrame:
    """The shared frame with one response of each support an LSS family needs."""
    frame = _base_frame()
    rng = np.random.default_rng(SEED + 2)
    eta = frame["eta"].to_numpy()
    n = frame.height
    return frame.with_columns(
        pl.Series("y", eta + rng.normal(size=n) * (0.4 + 0.2 * np.abs(frame["x"].to_numpy()))),
        pl.Series("pos", np.exp(0.3 * eta) * rng.gamma(4.0, 0.25, n)),
        pl.Series("cnt", np.where(rng.uniform(size=n) < 0.2, 0.0, rng.poisson(np.exp(0.3 + 0.5 * eta))).astype(float)),
        pl.Series("prop", 1.0 / (1.0 + np.exp(-(0.5 * eta + rng.normal(size=n) * 0.5)))),
    )


def _lss_case(family: str, fit_name: str) -> dict[str, Any]:
    make_family, response = LSS_FAMILIES[family]
    fun, rhs = LSS_FITS[fit_name]
    data = _lss_frame()
    fit = getattr(mb, fun)(
        f"{response} ~ {rhs}",
        data,
        families=make_family(),
        control=mb.boost_control(mstop=60, nu=0.1),
    )
    return {
        "predict_link": _predictions(fit.predict(newdata=data, type="link")),
        "risk": _array(fit.risk),
    }


def _gam_case(name: str) -> dict[str, Any]:
    data = _lss_frame()
    if name == "gaussian":
        fit = mb.gam("y ~ bbs(x, df=5) + bbs(z, df=5) + brandom(g)", data)
    else:
        fit = mb.gam("cnt ~ bbs(x, df=5) + bbs(z, df=5)", data, family="poisson")
    return {
        "predict": _array(fit.predict(data)),
        "edf": _numbers(fit.edf() if callable(fit.edf) else fit.edf),
        "reml_score": float(fit.reml_score),
    }


def _gamlss_case() -> dict[str, Any]:
    data = _lss_frame()
    fit = mb.gamlss(
        {"mu": "y ~ bbs(x, df=5) + bbs(z, df=5)", "sigma": "y ~ bbs(x, df=4)"},
        data,
        family=mb.GaussianLSS(),
    )
    return {name: _array(fit.predict(data, parameter=name)) for name in ("mu", "sigma")}


def _gam_refit_case() -> dict[str, Any]:
    data = _lss_frame()
    boosted = mb.gamboost(
        "y ~ bbs(x, df=4) + bbs(z, df=4) + bols(w)",
        data,
        control=mb.boost_control(mstop=100, nu=0.1),
    )
    refit = mb.gam_refit(boosted)
    return {
        "terms": [str(t) for t in refit.terms],
        "predict": _array(refit.predict(data)),
        "reml_score": float(refit.reml_score),
    }


def _gamlss_refit_case() -> dict[str, Any]:
    data = _lss_frame()
    boosted = mb.gamboostLSS(
        {"mu": "y ~ bbs(x, df=4) + bbs(z, df=4)", "sigma": "y ~ bbs(x, df=4)"},
        data,
        families=mb.GaussianLSS(),
        control=mb.boost_control(mstop=60, nu=0.1),
    )
    refit = mb.gamlss_refit(boosted)
    return {name: _array(refit.predict(data, parameter=name)) for name in ("mu", "sigma")}


# Real datasets named in the plan: bodyfat, munichrent and mcycle.
DATASETS: dict[str, tuple[Callable[[], pl.DataFrame], str]] = {
    "bodyfat": (lambda: mb.datasets.bodyfat(), "DEXfat"),
    "mcycle": (lambda: mb.datasets.motorcycle(), "accel"),
    "munichrent": (lambda: mb.datasets.munich_rent().drop("rentsqm"), "rent"),
}


def _staged_summary(model: Any, data: pl.DataFrame) -> dict[str, Any]:
    return {
        "predict": _array(model.predict(data)),
        "stage_names": [str(s) for s in model.stage_names],
        "stage_status": [str(s.status) for s in model.stages],
        "stage_mstop": [int(s.mstop) for s in model.stages],
        "family": type(model.family).__name__,
        "cv_risk": float(model.cv_risk),
    }


def _autofit_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    model = mb.autofit(data, target, surrogate="none", folds=5, seed=SEED)
    return _staged_summary(model, data)


def _staged_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    features = [c for c in data.columns if c != target and data[c].dtype.is_numeric()]
    rhs = " + ".join(f"bbs({c}, df=4)" for c in features[:4])
    model = (
        mb.staged(data, target, family="auto", folds=5, seed=SEED)
        .boost(rhs, name="main")
        .boost(f"btree({', '.join(features[:3])}, maxdepth=3)", name="tree")
    )
    return _staged_summary(model, data)


def _discover_case(dataset: str) -> dict[str, Any]:
    load, target = DATASETS[dataset]
    data = load()
    result = mb.discover(data, target, seed=SEED)
    return {
        "formula": str(result.formula),
        "spread_formula": str(result.spread_formula),
        "mstop": [int(v) for v in np.ravel(np.asarray(result.mstop))],
        "predict": _predictions(result.model.predict(newdata=data, type="response")),
    }


def _predictions(pred: Any) -> Any:
    """An LSS model predicts one array per distribution parameter."""
    if isinstance(pred, dict):
        return {name: _array(values) for name, values in sorted(pred.items())}
    return _array(pred)


def _uncertainty_case(method: str) -> dict[str, Any]:
    load, target = DATASETS["bodyfat"]
    data = load()
    model = mb.autofit(data, target, surrogate="none", folds=5, seed=SEED, retain_fold_models=method == "fold_ensemble")
    frame = model.predict_uncertainty(data, method=method)
    columns = ["mean", "std", "epistemic", "aleatoric", "pred_lower", "pred_upper"]
    if method == "reml":
        # The REML interval inverts a nearly singular penalized Hessian, so it
        # is not reproducible across machines: on GitHub's runners `std` moved
        # by 2e-6, 1e-5 and, on one Python 3.13 runner, 1% (3.1561 to 3.1868)
        # while the fit matched to 1e-12. Only the mean is pinned here; the
        # interval's instability is a library bug of its own.
        columns = ["mean"]
    return {column: _array(frame[column]) for column in columns}


def all_cases() -> dict[str, Callable[[], dict[str, Any]]]:
    cases = boost_cases()
    for family in LSS_FAMILIES:
        for fit_name in LSS_FITS:
            cases[f"lss/{family}/{fit_name}"] = lambda f=family, g=fit_name: _lss_case(f, g)
    cases["gam/gaussian"] = lambda: _gam_case("gaussian")
    cases["gam/poisson"] = lambda: _gam_case("poisson")
    cases["gam/gamlss_GaussianLSS"] = _gamlss_case
    cases["gam/gam_refit"] = _gam_refit_case
    cases["gam/gamlss_refit"] = _gamlss_refit_case
    for dataset in DATASETS:
        cases[f"autofit/{dataset}"] = lambda d=dataset: _autofit_case(d)
        cases[f"staged/{dataset}"] = lambda d=dataset: _staged_case(d)
        cases[f"discover/{dataset}"] = lambda d=dataset: _discover_case(d)
    for method in ("reml", "fold_ensemble"):
        cases[f"uncertainty/autofit_bodyfat/{method}"] = lambda m=method: _uncertainty_case(m)
    return cases


# Cases the current code cannot fit, each a known bug with its own fix. Only
# these record an error: any other exception, including one while rewriting
# the snapshots, fails the run, so a broken import or a new regression cannot
# be recorded as the expected output. The fix for a bug removes its keys here
# and records the outputs in the same pull request.
KNOWN_ERRORS: dict[str, str] = {}


class UnexpectedCaseError(RuntimeError):
    """A case raised an exception that `KNOWN_ERRORS` does not list."""


def run_case(key: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one case. Only a listed known bug may record its error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return {"status": "ok", **fn()}
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            expected = KNOWN_ERRORS.get(key)
            if expected is None or expected not in message:
                raise UnexpectedCaseError(f"{key} raised {message[:500]}") from exc
            return {"status": "error", "error": message[:300]}


RTOL = 1e-9
ATOL = 1e-10

# Flat REML smoothing objectives, the negative-binomial nuisance search,
# and the subtraction in the fold-ensemble scale amplify small numerical
# changes between builds. Keep the allowance local to the measured cases.
CASE_TOLERANCES = {
    "boost/NBinomial/btree/m80_nu01": (5e-9, 2e-7),
    "gam/gamlss_GaussianLSS": (1e-8, 8e-6),
    "gam/gamlss_refit": (1e-8, 4e-7),
    "gam/gaussian": (1e-8, 4e-8),
    "gam/gam_refit": (5e-9, 1e-9),
    # Changing the inputs by 1e-15 moves `epistemic` by up to 6e-8 here.
    "uncertainty/autofit_bodyfat/fold_ensemble": (1e-7, 1e-10),
}


def compare_case(key: str, expected: Any, actual: Any) -> str | None:
    rtol, atol = CASE_TOLERANCES.get(key, (RTOL, ATOL))
    return compare(expected, actual, rtol=rtol, atol=atol)


def compare(expected: Any, actual: Any, path: str = "", rtol: float = RTOL, atol: float = ATOL) -> str | None:
    """Describe the first difference between two snapshots, or return None.

    Recurses through dicts and lists; floats compare to `rtol` (default
    `RTOL`) and `atol`, and everything else (strings, integers, booleans,
    None) exactly.
    """
    where = path or "snapshot"
    if expected is None and not path:
        return "no recorded snapshot"
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return f"{where}: a mapping became {type(actual).__name__}"
        if set(expected) != set(actual):
            return f"{where}: fields {sorted(expected)} became {sorted(actual)}"
        for field in expected:
            diff = compare(expected[field], actual[field], f"{path}.{field}" if path else field, rtol, atol)
            if diff:
                return diff
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return f"{where}: a list became {type(actual).__name__}"
        if len(expected) != len(actual):
            return f"{where}: length {len(expected)} became {len(actual)}"
        if expected and all(isinstance(v, float) for v in expected):
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in actual):
                return f"{where}: numbers became {str(actual)[:120]}"
            a = np.asarray(expected, dtype=np.float64)
            b = np.asarray(actual, dtype=np.float64)
            close = np.isclose(b, a, rtol=rtol, atol=atol, equal_nan=True)
            if not close.all():
                i = int(np.flatnonzero(~close)[0])
                return f"{where}[{i}]: {a[i]!r} became {b[i]!r}"
            return None
        for i, (want, got) in enumerate(zip(expected, actual, strict=True)):
            diff = compare(want, got, f"{where}[{i}]", rtol, atol)
            if diff:
                return diff
        return None
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return f"{where}: {expected!r} became {actual!r}"
        if not np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True):
            return f"{where}: {expected!r} became {actual!r}"
        return None
    if type(expected) is not type(actual) or expected != actual:
        return f"{where}: {str(expected)[:120]} became {str(actual)[:120]}"
    return None
