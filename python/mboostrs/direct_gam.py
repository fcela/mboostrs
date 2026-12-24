"""Penalized GAMs fitted by REML from a formula, without boosting.

`gam` and `gamlss` take a formula, build each term's design and penalty the
way `gam_refit` and `gamlss_refit` build them for a boosted model, and fit the
joint penalized likelihood in the Rust core, with one smoothing parameter per
penalty chosen by REML (Wood 2011). Every formula term is in the fit: no
base-learner selection and no boosting iteration count (`mstop`) take place.
The results are the `GamRefit` and `GamlssRefit` objects of the refit
functions, so `predict`, `effects`, `coef`, `vcov`, `draws` and `contrast`
behave as they do for a refit.
"""

from __future__ import annotations

import re
import warnings

import numpy as np

from mboostrs import _rust
from mboostrs._its import warn_smooth_absorbs_intervention
from mboostrs._names import IDENT_SRC as IDENT
from mboostrs._names import (
    partition_tilde,
    quote_name,
    quote_response,
    share_response,
    unquote_name,
)
from mboostrs._workflow import call_fit, fit_checkpoint
from mboostrs.formula import refuse_intercept_control
from mboostrs.interactions import warn_factor_by_without_main
from mboostrs.selection import (
    _LSS_BARE,
    _REFIT_BMRF,
    _REFIT_BRAD,
    _REFIT_SPATIAL,
    _REFIT_TERM,
    GamlssRefit,
    GamRefit,
    _cluster_note,
    _column,
    _frame_rows,
    _overdispersion_note,
    _refit_parts,
    _serial_dependence_note,
    _term_columns,
    _terms,
    _training_ranges,
    _warn_lss_dependence,
    _warn_refit_convergence,
)

__all__ = ["gam", "gamlss"]

#: Accepted ``family=`` strings and the core's family names.
_GAM_FAMILIES = {
    "gaussian": "Gaussian",
    "binomial": "Binomial",
    "poisson": "Poisson",
    "gamma": "GammaReg",
    "nbinomial": "NBinomial",
    "coxph": "CoxPH",
}
#: Family objects from `mboostrs.families` and their core names.
_GAM_FAMILY_OBJECTS = {
    "Gaussian": "Gaussian",
    "GaussReg": "Gaussian",
    "Binomial": "Binomial",
    "Poisson": "Poisson",
    "GammaReg": "GammaReg",
    "NBinomial": "NBinomial",
    "CoxPH": "CoxPH",
}
_NA_ACTIONS = ("error", "omit", "impute")
_INDICATOR = re.compile(rf"bols\(\s*({IDENT}_missing_*)\s*,\s*intercept\s*=\s*False\s*\)")


def _family_name(family) -> str:
    if isinstance(family, str):
        key = family.strip().lower()
        if key not in _GAM_FAMILIES:
            raise ValueError(
                f"family must be one of {sorted(_GAM_FAMILIES)} or a family object such as "
                f"mb.Binomial(); got {family!r}")
        return _GAM_FAMILIES[key]
    name = type(family).__name__
    if name not in _GAM_FAMILY_OBJECTS:
        raise NotImplementedError(
            f"gam fits {', '.join(sorted(_GAM_FAMILIES))}; family {name} is not one of them. "
            "Fit it with mb.gamboost(...) and refit with gam_refit, or use mb.gamlss for a "
            "distributional family")
    return _GAM_FAMILY_OBJECTS[name]


def _check_na_action(na_action) -> None:
    if na_action not in _NA_ACTIONS:
        raise ValueError(f"na_action must be one of {_NA_ACTIONS}; got {na_action!r}")


def _check_method(method) -> None:
    if method != "REML":
        raise NotImplementedError(
            f"method={method!r} is not available: the penalized fit chooses its smoothing "
            "parameters by REML only. Pass method='REML'")


def _as_formula(formula) -> str:
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(f"formula must be a string such as 'y ~ bbs(x)'; got {formula!r}")
    return formula


def _formula_terms(formula: str, data):
    """``(response, terms)`` of one formula, the terms as `gam_refit` reads them.

    A bare numeric name is ``bbs(name)``, a smooth as in `gamboost`, and a bare
    categorical name is ``bols(name)``, an unpenalized factor with one
    coefficient per level after the first. A bare numeric name with at most
    two distinct values, such as a 0/1 treatment, is ``bols(name)``: a smooth
    has nothing to bend between two points, and the linear term's slope is the
    difference between the two values' groups per unit of the column. ``brandom(name)`` is a penalized
    random effect. The intercept belongs to the fit and is not a term.
    """
    from mboostrs.transforms import _is_categorical

    lhs, all_terms = _terms(formula, data)
    terms = []
    for sign, term in all_terms:
        text = term.strip()
        if sign != "+":
            raise NotImplementedError(
                f"gam takes additive terms only; '{sign} {text}' in {formula!r} is not "
                "supported. Remove it from the formula")
        if text in ("1", "0"):
            continue
        if _LSS_BARE.match(text):
            linear = _is_categorical(data, text) or _two_valued(data, text)
            text = f"bols({quote_name(text)})" if linear else f"bbs({quote_name(text)})"
        terms.append(text)
    refused = [t for t in terms if not (_REFIT_TERM.match(t) or _REFIT_SPATIAL.match(t)
                                        or _REFIT_BRAD.match(t) or _REFIT_BMRF.match(t)
                                        or "%X%" in t)]
    if refused:
        raise NotImplementedError(
            f"gam fits bbs, bols and brandom over one column, bols and bbs over I(...), "
            f"bspatial, brad, bmrf and %X% tensor terms; "
            f"cannot fit {refused}. Use mb.gamboost(...) with gam_refit(..., "
            "unsupported='hold') for those terms")
    return lhs.strip(), terms


_DF_ARGUMENT = re.compile(r",\s*df\s*=")
_LAMBDA_ARGUMENT = re.compile(r",\s*lambda\s*=")


def _warn_smoothness_arguments(terms, function: str) -> None:
    """Warn for ``df=`` and ``lambda=``, which a REML fit does not read.

    They set the penalty of a boosted base learner. REML estimates the
    penalty, so every value gives the same fit (#298). The ``lambda=`` of a
    tensor margin is not named: it scales that margin's penalty relative to
    the other's.
    """
    from mboostrs.interactions import _caller_stacklevel

    ignored = [t for t in dict.fromkeys(terms)
               if _DF_ARGUMENT.search(t) or ("%X%" not in t and _LAMBDA_ARGUMENT.search(t))]
    if not ignored:
        return
    warnings.warn(
        f"{function} estimates how smooth each term is by REML, so df= and lambda= have "
        f"no effect in {', '.join(ignored)}. To change how much detail a bbs or tensor "
        "term can follow, set knots=. gamboost() reads df= and lambda=.",
        UserWarning, stacklevel=_caller_stacklevel())


def _two_valued(data, name) -> bool:
    """Whether the numeric column `name` takes at most two distinct values."""
    from mboostrs.selection import _column

    try:
        values = np.asarray(_column(data, name), dtype=float)
    except (KeyError, TypeError, ValueError):
        return False
    values = values[np.isfinite(values)]
    return values.size > 0 and np.unique(values).size <= 2


def _formula_columns(formula: str) -> list[str]:
    """Every data column a formula reads, its response included."""
    from mboostrs.formula import term_variables

    lhs, _, rhs = partition_tilde(formula)
    return list(dict.fromkeys(term_variables(lhs.strip()) + term_variables(rhs)))


def _prepare_rows(formulas, data, weights, offset, na_action):
    """Apply ``na_action`` to the frame, the weights and the offset together.

    Returns ``(data, weights, offset, formulas, recipe)``. ``"impute"`` fills
    each missing numeric value with the training median and adds a
    missing-value indicator term to every formula that reads that column
    (`impute_missing`); the recipe replays the fill on new rows. ``"omit"``
    drops the rows with a missing value in a column any formula reads.
    ``"error"`` refuses, naming the column and its first missing row.
    """
    from mboostrs._frame import read_column, take_rows
    from mboostrs.transforms import apply_recipe, impute_missing

    names = list(dict.fromkeys(c for f in formulas for c in _formula_columns(f)))
    recipe = None
    if na_action == "impute":
        # One recipe for all formulas, so a column read by two parameters gets
        # the same fill and the same indicator in both.
        lhs = partition_tilde(formulas[0])[0]
        combined = lhs + "~ " + " + ".join(partition_tilde(f)[2].strip() for f in formulas)
        rewritten, recipe = impute_missing(combined, data, learner="bols")
        data = apply_recipe(recipe, data)
        indicators = _INDICATOR.findall(rewritten)
        out = []
        for f in formulas:
            read = _formula_columns(f)
            extra = [f"bols({quote_name(ind)}, intercept=False)" for ind in indicators
                     if ind[: ind.rfind("_missing")] in read and ind not in f]
            out.append(f + "".join(f" + {t}" for t in extra))
        formulas = out
    elif na_action == "omit":
        n = _frame_rows(data)
        mask = np.ones(n, dtype=bool)
        for name in names:
            mask &= ~np.isnan(np.asarray(read_column(data, name).values, dtype=float))
        if not mask.all():
            if not mask.any():
                raise ValueError("na_action='omit' would drop every row: each row has a "
                                 "missing value in a column the formula reads")
            data = take_rows(data, mask)
            weights = None if weights is None else np.asarray(weights, float)[mask]
            offset = None if offset is None else np.asarray(offset, float)[mask]
    else:
        for name in names:
            values = np.asarray(read_column(data, name).values, dtype=float)
            bad = np.isnan(values)
            if bad.any():
                first = int(np.flatnonzero(bad)[0])
                raise ValueError(
                    f"the formula reads column {name!r}, which has {int(bad.sum())} missing "
                    f"value(s), first at row {first}. Pass na_action='impute' (median fill "
                    "and a missing-value indicator), na_action='omit' (drop those rows), or "
                    "fill the column before fitting")
    return data, weights, offset, formulas, recipe


class _Replay:
    """Replays an imputation recipe on new rows, as `GamRefit` does."""

    def __init__(self, recipe):
        self._recipe = recipe

    def __call__(self, newdata, *, unseen_levels="error"):  # noqa: ARG002
        from mboostrs.transforms import apply_recipe

        if self._recipe is None or newdata is None:
            return newdata
        return apply_recipe(self._recipe, newdata)


@fit_checkpoint
def gam(formula, data, *, family="gaussian", weights=None, offset=None,
        na_action="error", method="REML", factor_ridge=False, env=None):
    """Fit a penalized GAM by REML from a formula, with no boosting.

    Workflow, pitfalls and worked analyses: ``mboostrs.agent.agent_guide()``, or
    ``python -m mboostrs guide index`` from a shell. After a fit, run
    ``mboostrs.reference_gap`` to measure what a flexible model still gains.

    Every term of the formula is in the fit, and each term's smoothing
    parameter is chosen by REML: the criterion of mgcv's
    ``gam(method="REML")`` (Wood 2011), maximized by Newton's method in the
    Rust core. The terms are built as :func:`gam_refit` builds them, so the
    fit uses the same designs and penalties as a refit of a boosted model whose
    selected terms are the same.

    Parameters
    ----------
    formula : str
        ``"y ~ terms"`` (or ``"Surv(time, status) ~ terms"`` for ``CoxPH``).
        Supported terms: ``bbs(x, ...)``, a P-spline smooth (a bare numeric name
        means ``bbs(name)``, unless the column has at most two distinct values,
        such as a 0/1 indicator, which means ``bols(name)``); ``bols(x)``, a
        linear term (a bare categorical name means ``bols(name)``, an
        unpenalized factor with one coefficient per level after the first); ``brandom(g)``, a penalized random effect;
        ``bspatial(x, y)``, a smooth surface; ``brad(...)``, a low-rank radial
        GP basis; ``bmrf(region, K=K)``, a Markov random field penalty resolved
        from ``env``; and ``a %X% b``, a tensor product of two smooths. A
        numeric ``by=`` column makes a varying coefficient. ``log(x)``,
        ``sqrt(x)`` and arithmetic such as ``I(x**2)`` may be written inside
        ``bols`` and ``bbs``, and ``bols(a:b)`` is the product of two numeric
        columns; new rows need only the original columns. ``df=`` and
        ``lambda=`` have no effect here, because REML estimates the smoothness,
        and a warning names the terms that carry them; ``knots=`` bounds it.
    data : polars DataFrame, pandas DataFrame or dict of columns
    family : {"gaussian", "binomial", "poisson", "gamma", "nbinomial", "coxph"} or a family object
        ``mb.Gaussian()``, ``mb.Binomial()``, ``mb.Poisson()``,
        ``mb.GammaReg()``, ``mb.NBinomial()`` (REML-estimated dispersion
        ``theta``), or ``mb.CoxPH()`` (with ``Surv(time, status)`` response).
        The link is the canonical one: identity, logit, log, log, log, and log
        hazard ratio.
    weights : array, optional
        Prior weights, one per row.
    offset : array or str, optional
        A per-row offset on the link scale, such as log exposure, or the name
        of a numeric column that holds it. It is added to the linear predictor
        and not estimated.
    na_action : {"error", "omit", "impute"}
        ``"error"`` refuses a formula column with a missing value. ``"omit"``
        drops the rows that have one. ``"impute"`` fills a numeric column with
        its training median and adds an indicator term for the rows that were
        missing; the fill is replayed on new rows by :meth:`GamRefit.predict`.
    method : {"REML"}
        Only REML is available.
    factor_ridge : bool, default False
        Put a REML-estimated identity ridge penalty on categorical ``bols``
        level indicators (shrinking level effects toward the reference level).
    env : dict, optional
        Symbol mapping for formula learner arguments such as ``K`` in
        ``bmrf(region, K=K_mat)``.

    Returns
    -------
    GamRefit
        With ``predict`` (``interval=True`` and ``extrapolation=``),
        ``predict_uncertainty``, ``predict_cov``, ``effects``, ``contrast``,
        ``coef``, ``vcov``, ``summary``, and the per-term ``edf`` and
        ``smoothing``.

    Notes
    -----
    The intervals are Bayesian pointwise intervals conditional on the
    smoothing parameters, as :meth:`GamRefit.effects` describes. The
    smoothing parameters are estimated from the same rows the intervals use.
    """
    _check_method(method)
    _check_na_action(na_action)
    family_name = _family_name(family)
    formula = _as_formula(formula)
    refuse_intercept_control(formula, data, "gam")
    if isinstance(offset, str):
        offset = np.asarray(_column(data, offset), dtype=float)
    data, weights, offset, (prepared,), recipe = _prepare_rows(
        [formula], data, weights, offset, na_action)
    lhs, terms = _formula_terms(prepared, data)
    if not terms:
        raise ValueError(
            f"gam has no term to fit: {formula!r} has only an intercept. Add a term, for "
            "example a bbs(x) smooth or a bols(x) linear term")
    warn_factor_by_without_main(terms, data)
    warn_smooth_absorbs_intervention(terms, data)
    _warn_smoothness_arguments(terms, "gam")
    n = _frame_rows(data)
    surv = re.fullmatch(rf"\s*Surv\(\s*({IDENT})\s*,\s*({IDENT})\s*\)\s*", lhs)
    if not surv and re.match(r"\s*Surv\(", lhs):
        raise NotImplementedError(
            "gam() takes Surv(time, status) with one row per subject; fit "
            "Surv(start, stop, status) rows with gamboost or glmboost and "
            "family=CoxPH()")
    if family_name == "CoxPH":
        if not surv:
            raise ValueError("gam with family='coxph' needs a Surv(time, status) response")
        event_time = np.ascontiguousarray(
            np.asarray(_column(data, unquote_name(surv.group(1))), dtype=float)
        )
        y = np.ascontiguousarray(
            np.asarray(_column(data, unquote_name(surv.group(2))), dtype=float)
        )
    else:
        if surv:
            raise ValueError("Surv(time, status) response requires family='coxph' or mb.CoxPH()")
        event_time = None
        y = np.ascontiguousarray(np.asarray(_column(data, unquote_name(lhs)), dtype=float))
    theta_init = None
    if family_name == "NBinomial":
        mu_bar = float(np.mean(y))
        var_y = float(np.var(y))
        theta_init = (mu_bar**2 / (var_y - mu_bar)) if var_y > mu_bar + 1e-6 else 10.0
        theta_init = float(np.clip(theta_init, 0.2, 50.0))
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).ravel()
    if w.size != n:
        raise ValueError(f"weights have {w.size} entries for {n} rows")
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float).ravel()
    if off.size != n:
        raise ValueError(f"offset has {off.size} entries for {n} rows")
    if family_name != "gaussian" and off.size and np.nanmax(np.abs(off)) > 700:
        raise ValueError(
            f"offset has a value of {off[np.nanargmax(np.abs(off))]:g}, and exp(offset) is "
            "outside the range of a double. The offset is on the link scale: for a count "
            "with an exposure column, pass the logarithm of the exposure")
    blocks, names, designs, penalties, bys = _refit_parts(
        terms, data, factor_ridge=bool(factor_ridge), env=env
    )
    core = call_fit(
        _rust.gam_refit_core, names, designs, penalties, bys, y,
        weights=np.ascontiguousarray(w, dtype=float),
        offset=np.ascontiguousarray(off, dtype=float), family=family_name,
        theta=theta_init, time=event_time,
        variables=[[] if _REFIT_BRAD.match(name) else list(_term_columns(name)) for name in names],
        gram=True)
    _warn_refit_convergence(dict(core.convergence()), terms=terms)
    edf, smoothing = {}, {}
    for block in core.blocks():
        edf[block["name"]] = float(block["edf"])
        values = [float(v) for v in block["lambda"]]
        smoothing[block["name"]] = (values[0] if len(values) == 1
                                    else tuple(values) if values else 0.0)
    fit = GamRefit(
        terms=tuple(terms), edf=edf, smoothing=smoothing,
        sigma=float(np.sqrt(core.scale)), conditional_on_selection=False,
        link=core.link, family=family_name, reml_score=float(core.reml_score),
        convergence=dict(core.convergence()), theta=core.theta, held=(),
        _blocks=tuple(blocks), _core=core, _held_model=None, _held_learners=(),
        _held_scale=1.0, _impute=recipe, _training_data=data, _weights=w,
        _y=y, _offset=None if offset is None else off, _response=lhs.strip(),
        _ranges=_training_ranges(terms, data))
    # A Poisson fit's term tests assume the variance equals the mean; counts
    # that vary more (most real counts) make them too small without a sign.
    note = _overdispersion_note(fit.dispersion)
    if note:
        warnings.warn(f"gam: {note}", UserWarning, stacklevel=3)
    # The term tests assume independent rows. Strong residual autocorrelation
    # in row order (two trending series, a time-ordered panel) breaks that, and
    # the summary alone does not show it.
    note = _serial_dependence_note(fit._row_order_autocorrelation())
    if note:
        warnings.warn(f"gam: {note}", UserWarning, stacklevel=3)
    # A column that takes one value per day or per shop has that many values,
    # not one per row, when rows of a day or shop share what the model leaves out.
    note = _cluster_note(fit, data, lhs.strip())
    if note:
        warnings.warn(f"gam: {note}", UserWarning, stacklevel=3)
    return fit


@fit_checkpoint
def gamlss(formulas, data, *, family=None, weights=None, na_action="error",
           method="REML", factor_ridge=False, env=None):
    """Fit a distributional regression by REML from one formula per parameter.

    Workflow, pitfalls and worked analyses: ``mboostrs.agent.agent_guide()``, or
    ``python -m mboostrs guide index`` from a shell. After a fit, run
    ``mboostrs.reference_gap`` to measure what a flexible model still gains.

    Each distribution parameter (``mu`` and ``sigma`` of ``GaussianLSS``, for
    example) takes its own formula. All coefficients are estimated jointly by
    penalized maximum likelihood, and each smooth has its own smoothing
    parameter chosen by REML, as :func:`gamlss_refit` does for a boosted model.

    Parameters
    ----------
    formulas : dict
        ``{parameter: "y ~ terms"}``, with the parameter names of the family. A
        parameter left out has an intercept only. The response is named
        once or repeated: ``{"mu": "y ~ bbs(x)", "sigma": "~ bols(x)"}``. Terms are those of :func:`gam`.
    data : polars DataFrame, pandas DataFrame or dict of columns
    family : LSS family object, default ``mb.GaussianLSS()``
    weights : array, optional
        Prior weights, one per row.
    na_action : {"error", "omit", "impute"}
        As in :func:`gam`. The imputation is shared by all parameters.
    method : {"REML"}
        Only REML is available.
    factor_ridge : bool, default False
        Put a REML-estimated identity ridge penalty on categorical ``bols``
        level indicators.
    env : dict, optional
        Symbol mapping for formula learner arguments such as ``K`` in
        ``bmrf(region, K=K_mat)``.

    Returns
    -------
    GamlssRefit
        With ``predict(parameter=..., interval=True)``, ``predict_uncertainty``,
        ``effects``, ``contrast``, ``draws``, ``coef`` and ``vcov``, per parameter. Each
        parameter is on its own link scale, identity for ``mu`` and log for
        ``sigma``.
    """
    from mboostrs.gamlss import GaussianLSS, _uncensored_survival_family

    _check_method(method)
    _check_na_action(na_action)
    if family is None:
        family = GaussianLSS()
    if not isinstance(formulas, dict) or not formulas:
        raise ValueError(
            "formulas must be a dict such as {'mu': 'y ~ bbs(x)', 'sigma': 'y ~ bols(z)'}; "
            f"got {type(formulas).__name__}")
    name = type(family).__name__
    if getattr(family, "param_names", None) is None:
        raise TypeError(
            f"{name} is a one-parameter family. gamlss() fits a distributional family with a "
            f"formula for each parameter, such as GaussianLSS. Fit {name} by REML with "
            f"mb.gam(\"y ~ bbs(x)\", data, family=mb.{name}()).")
    params = tuple(family.param_names)
    unknown = [k for k in formulas if k not in params]
    if unknown:
        raise ValueError(f"{type(family).__name__} has parameters {params}; the formulas "
                         f"name {unknown}, which it does not have")
    formulas = share_response(formulas)
    for formula in formulas.values():
        refuse_intercept_control(formula, data, "gamlss")
    given = {k: _as_formula(formulas[k]) for k in params if k in formulas}
    responses = {k: partition_tilde(f)[0].strip() for k, f in given.items()}
    if len(set(responses.values())) > 1:
        raise ValueError(f"every formula must name the same response; got {responses}")
    response = next(iter(responses.values()))
    if not response:
        raise ValueError("no formula names a response; write one as 'y ~ bbs(x)'")
    response_name = unquote_name(response)
    if response.replace(" ", "").startswith("Surv("):
        raise ValueError(
            f"gamlss() cannot fit a censored survival response such as {response}. Fit it by "
            f"boosting with mb.gamboostLSS(\"{response} ~ bbs(x)\", data, families=mb.{name}()).")
    if getattr(family, "_multivariate", False):
        raise ValueError(
            f"gamlss() fits one response column, and {name} takes several, such as "
            f"{response}. Fit it by boosting with mb.gamboostLSS(\"{response} ~ bbs(x)\", "
            f"data, families=family).")
    family = _uncensored_survival_family(family, list(given.values()), data)
    text = [given.get(k, f"{quote_response(response)} ~ 1") for k in params]
    data, weights, _, prepared, recipe = _prepare_rows(text, data, weights, None, na_action)
    n = _frame_rows(data)
    y = np.ascontiguousarray(np.asarray(_column(data, response), dtype=float))
    if weights is not None:
        weights = np.ascontiguousarray(np.asarray(weights, dtype=float).ravel())
        if weights.size != n:
            raise ValueError(f"weights have {weights.size} entries for {n} rows")
    chosen, parts = {}, {}
    for p, formula in zip(params, prepared, strict=True):
        _, chosen[p] = _formula_terms(formula, data)
        warn_factor_by_without_main(chosen[p], data)
        parts[p] = _refit_parts(chosen[p], data, factor_ridge=bool(factor_ridge), env=env)
    _warn_smoothness_arguments([t for p in params for t in chosen[p]], "gamlss")
    core = call_fit(
        _rust.gamlss_refit_core, family._rust_name, list(params),
        [parts[p][1] for p in params], [parts[p][2] for p in params],
        [parts[p][3] for p in params], [parts[p][4] for p in params], y,
        weights=weights, start_etas=None,
        variables=[[[] if _REFIT_BRAD.match(t) else list(_term_columns(t)) for t in parts[p][1]]
                   for p in params])
    _warn_refit_convergence(dict(core.convergence()), function="gamlss")
    edf, smoothing, intercepts = {}, {}, {}
    coef = np.asarray(core.coef, dtype=float)
    variance = np.diag(np.asarray(core.cov, dtype=float))
    for info in core.params():
        edf[info["name"]] = {b["name"]: float(b["edf"]) for b in info["blocks"]}
        smoothing[info["name"]] = {
            b["name"]: (float(b["lambda"][0]) if len(b["lambda"]) == 1
                        else tuple(float(v) for v in b["lambda"]) if b["lambda"] else 0.0)
            for b in info["blocks"]}
        start = int(info["start"])
        intercepts[info["name"]] = {"estimate": float(coef[start]),
                                    "se": float(np.sqrt(max(variance[start], 0.0)))}
    refit = GamlssRefit(
        family=type(family).__name__, terms={p: tuple(chosen[p]) for p in params},
        edf=edf, smoothing=smoothing, reml_score=float(core.reml_score),
        convergence=dict(core.convergence()), conditional_on_selection=False,
        intercepts=intercepts,
        intercept_only=tuple(p for p in params if not chosen[p]),
        _blocks={p: tuple(parts[p][0]) for p in params}, _core=core,
        _replay=_Replay(recipe), _training_data=data, _family=family,
        _response=response_name,
        _ranges={p: _training_ranges(chosen[p], data) for p in params})
    _warn_lss_dependence(refit, "gamlss")
    return refit
