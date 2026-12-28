"""One-call discovery: screen -> fit -> diagnose -> propose.

``insights(data, response)`` runs the discovery pipeline in the right order and
returns a single ranked, deduplicated list of findings. It is thin glue over the
existing pieces in :mod:`mboostrs.terms` and :mod:`mboostrs.explore`; it fits no
new statistics of its own.

Pipeline
--------
1. **Screen**: :func:`mboostrs.terms.column_screen` ranks columns by the variance
   their binned means explain; :func:`mboostrs.terms.screen_interactions` ranks
   pairs by held-out residual MSE removed. Both are detections, not fits.
2. **Fit**: an additive specification over the screened mains -- ``bbs`` for
   a column with more than two distinct values, ``bols`` for a two-level one
   -- with ``mstop`` chosen by :func:`mboostrs.explore.tune_mstop`. The
   ``family`` argument is threaded through the fit; ``None`` infers one from
   the response (``{0, 1}`` -> ``Binomial``, non-negative integer counts ->
   ``Poisson``, otherwise the Gaussian default).
3. **Diagnose**: :func:`mboostrs.explore.term_report` (what each term earns,
   shape alternatives), :func:`mboostrs.explore.screen_interactions` on the
   fitted residuals (what is left), :func:`mboostrs.explore.heteroscedasticity`
   (does the spread move with the fitted value or with any numeric column,
   whether or not the mean uses it -- asked only under the Gaussian contract;
   a count or binary response gets the overdispersion check or nothing
   instead), :func:`mboostrs.explore.sensitivity` (the shape of each effect:
   increasing, decreasing, or one that turns).
4. **Propose**: :func:`mboostrs.explore.suggest_specifications` turns the report
   into ranked, measured suggestions; screen-stage detections are merged in and
   deduplicated, measured evidence winning over detected.

A finding's ``basis`` follows the :class:`mboostrs.explore.Suggestion`
convention: ``"measured"`` means the effect was fitted and scored on held-out
folds; ``"detected"`` means structure was found in a residual without any model
of it fitted. ``"design"`` marks a finding about how the rows relate to each
other, which changes how the other findings read.

Before screening, the frame's design is read
(:func:`mboostrs._design.read_design`). When an entity column and a time
column index the rows (a panel), the entity column is left out of the fit,
because a smooth over an identifier fits the identifier's arbitrary order.
When a binary column turns on within entities over time, the coefficient of
its term is a regression coefficient on panel rows, not the treatment's
effect: a ``"design"`` finding says so, gives the staggered
difference-in-differences estimate from :func:`mboostrs.causal.did`, and a
:class:`~mboostrs._design.PanelDesignWarning` is raised.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from mboostrs._extrapolation import ExtrapolationWarning
from mboostrs._frame import read_column
from mboostrs._names import NAME_SRC as N
from mboostrs._names import quote_name, quote_response, unquote_name
from mboostrs._output import export_result


@dataclass(frozen=True)
class Finding:
    """One thing the discovery pipeline found, and what to do about it.

    ``basis`` says what kind of number ``effect_size`` is, following the
    :class:`~mboostrs.explore.Suggestion` convention: ``"measured"`` means the
    effect was fitted and scored on held-out folds; ``"detected"`` means
    structure was found in a residual without any model of it fitted. A
    detected signal says something is there; it does not say which learner
    will capture it.

    For a fitted term, ``effect_size`` is the held-out loss the term
    removes, in the family's loss (squared response units for a Gaussian
    fit), not the size of the term's effect on the response: a term
    that moves the response by 6 can earn 4.7 or 0.05 depending on the
    noise. Read the effect itself from the fitted model.

    ``uncertainty`` is the standard error of ``effect_size`` where one was
    measured, and None where none was: a detection, a spread or dispersion
    check, or a fold set too small to give one.

    ``basis="design"`` marks a finding about the rows' structure (a panel,
    a treatment adopted over time); it comes first, because it changes how
    the findings after it read.
    """

    finding: str
    effect_size: float
    uncertainty: float | None = None
    basis: str = "measured"
    evidence: dict = field(default_factory=dict)
    next_action: str = ""

    def __repr__(self):  # pragma: no cover - display only
        spread = ("" if self.uncertainty is None
                  else f" (±{self.uncertainty:.2g})")
        return (f"{self.finding}: {self.effect_size:+.4g}{spread} "
                f"[{self.basis}] -> {self.next_action}")

    def to_dict(self, *, include_arrays=False):
        """A JSON-safe record of the finding and its evidence."""
        return export_result(self, include_arrays=include_arrays)


def _measured(value):
    """A standard error as a float, or None when none was measured."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


#: Words for the shape labels of :func:`mboostrs.discover._label_curve`.
_SHAPE_WORDS = {"u_shaped": "U-shaped", "inverted_u": "inverted U-shaped",
                "nonmonotone": "non-monotone"}


def _effect_shapes(model, data):
    """The shape word of each fitted variable's effect, keyed by variable.

    The curve and its ``turns`` flag come from the same grid
    :func:`mboostrs.explore.sensitivity` reads. An effect that does not turn
    is ``"increasing"`` or ``"decreasing"`` by the sign of its slope between
    the 10th and 90th percentiles; one that turns is named by the shape of
    its curve (``"U-shaped"``, ``"inverted U-shaped"`` or
    ``"non-monotone"``), because a single direction would misdescribe it. An
    unordered categorical effect has no shape and gets no entry.
    """
    from mboostrs.discover import _label_curve
    from mboostrs.explore import _effects

    shapes = {}
    for row, curve in _effects(model, data, None, 25, (0.1, 0.9), None):
        turns = row.get("turns")
        if turns is None or (isinstance(turns, float) and np.isnan(turns)):
            continue
        if turns:
            shapes[row["variable"]] = _SHAPE_WORDS.get(_label_curve(curve),
                                                       "non-monotone")
            continue
        slope = next((v for k, v in row.items() if k.startswith("slope")),
                     float("nan"))
        if isinstance(slope, (int, float)) and np.isfinite(slope) and slope != 0:
            shapes[row["variable"]] = "increasing" if slope > 0 else "decreasing"
    return shapes


def _term_columns(term, columns):
    """The screened columns a term names, matched as whole names."""
    import re

    named = {unquote_name(name) for name in re.findall(N, term or "")}
    return [c for c in columns if c in named]


def _spread_finding(model, data, response):
    """A detection when the residual spread changes with a column or the fit.

    The test is :func:`mboostrs.explore.heteroscedasticity`, run against the
    fitted value and against every numeric predictor of `data`, whether or
    not the mean uses it, and judged by the rule
    :func:`mboostrs.explore.suggest_specifications` uses. Returns None when
    the spread does not change by that rule.
    """
    from mboostrs.explore import _spread_verdict, heteroscedasticity
    from mboostrs.terms import classify_columns

    try:
        candidates = [kind.name for kind in
                      classify_columns(data, response=response)]
    except (ValueError, TypeError):
        candidates = None
    if candidates is not None:
        candidates = [c for c in candidates if c != response]
    spread = heteroscedasticity(model, data, columns=candidates)
    verdict = _spread_verdict(spread)
    if verdict is None:
        return None
    evidence = {"columns": [], "parameter": "sigma",
                "fitted_t": float(spread["t"]),
                "fitted_spread_ratio": float(spread["spread_ratio"]),
                "tested_columns": list(spread["tested_columns"]),
                "untested_columns": dict(spread["untested_columns"]),
                "by_column": spread["by_column"]}
    driver, ratio = verdict["driver"], verdict["spread_ratio"]
    evidence.update({"driver": driver, "spread_ratio": ratio, "t": verdict["t"]})
    if driver is None:
        return Finding(
            finding=("residual spread moves with the fitted value (standard "
                     f"deviation ratio {ratio:.2g}, 10th to 90th percentile)"),
            effect_size=ratio,
            uncertainty=None,
            basis="detected",
            evidence=evidence,
            next_action=("fit a distributional model (gamboostLSS with "
                         "GaussianLSS) whose sigma has its own predictor, and "
                         "score it against the constant-spread fit on "
                         "held-out data"),
        )
    evidence["columns"] = [driver]
    return Finding(
        finding=(f"residual spread changes with {driver} (standard deviation "
                 f"ratio {ratio:.2g}, 10th to 90th percentile)"),
        effect_size=ratio,
        uncertainty=None,
        basis="detected",
        evidence=evidence,
        next_action=(f"fit a distributional model (gamboostLSS with "
                     f"GaussianLSS) with {driver} in the sigma formula, and "
                     "score it against the constant-spread fit on held-out "
                     "data"),
    )


def _screen_mains(data, response, top_k=8):
    """Top columns by binned-mean variance explained (detection)."""
    from mboostrs.terms import column_screen

    screen = column_screen(data, response)
    rows = []
    for row in screen.head(top_k).iter_rows(named=True):
        curve_r2 = float(row.get("curve_r2", 0.0) or 0.0)
        if curve_r2 <= 0.01:
            continue
        rows.append({
            "column": str(row.get("column", "")),
            "curve_r2": curve_r2,
            "linear_r2": float(row.get("linear_r2", 0.0) or 0.0),
            "hint": str(row.get("hint", "")),
        })
    return rows


def _infer_family(y):
    """The family a response suggests: {0, 1} is binary, integer counts are
    Poisson, anything else gets the Gaussian default."""
    from mboostrs.families import Binomial, Gaussian, Poisson

    present = y[~np.isnan(y)]
    if present.size == 0:
        return Gaussian()
    distinct = np.unique(present)
    if set(distinct.tolist()) == {0.0, 1.0}:
        return Binomial()
    integers = bool(np.all(distinct == np.round(distinct)))
    if integers and distinct.size > 2 and bool(np.all(distinct >= 0)):
        return Poisson()
    return Gaussian()


def _family_name(family) -> str:
    """The family's name, whether it arrived as a class or an instance."""
    return getattr(family, "__name__", None) or type(family).__name__


def _is_gaussian(family) -> bool:
    """Whether the raw residual spread is a heteroscedasticity test for this
    family -- the same contract :func:`mboostrs.explore.heteroscedasticity`
    holds itself to."""
    from mboostrs.families import Gaussian, GaussReg

    return isinstance(family, (Gaussian, GaussReg))


def _null_fit(y, family, offset):
    """``(fitted mean, Pearson residual)`` of the intercept-only model.

    With a log link the intercept is ``log(sum(y) / sum(exp(offset)))``, and
    the residual is divided by the standard deviation the family gives it up to
    a constant (:func:`_mean_scale`), so rows with more exposure do not
    dominate a screen by their larger responses.
    """
    present = np.isfinite(y)
    if offset is None:
        mean = np.full(y.shape, float(np.mean(y[present])))
        return mean, y - mean
    rate = np.sum(y[present]) / np.sum(np.exp(offset[present]))
    mean = rate * np.exp(offset)
    return mean, (y - mean) / _mean_scale(mean, family)


def _mean_scale(mean, family):
    """The response's standard deviation at `mean`, up to a constant: the mean
    itself for a Gamma response, its square root for a count."""
    return mean if _family_name(family) == "GammaReg" else np.sqrt(mean)


def _insights_offset(offset, data, response, y, family):
    """``(offset, data)`` for a log-link family: the offset as an array, and the
    frame without the columns that only restate it."""
    if _family_name(family) not in ("Poisson", "NBinomial", "GammaReg"):
        raise NotImplementedError(
            f"insights takes offset= for the log-link families Poisson, NBinomial and "
            f"GammaReg, not {_family_name(family)}. For a Gaussian response, subtract the "
            "offset from the response before calling")
    named = offset if isinstance(offset, str) else None
    values = np.asarray(read_column(data, named).values if named else offset, dtype=float).ravel()
    if values.shape != y.shape:
        raise ValueError(f"offset has {values.size} entries for {y.size} rows")
    if not np.all(np.isfinite(values)):
        raise ValueError("offset has a missing or infinite value; every row needs its exposure")
    from mboostrs._frame import column_names

    restated = []
    for name in column_names(data):
        if name == response:
            continue
        if name == named:
            restated.append(name)
            continue
        column = read_column(data, name)
        if column.kind != "numeric":
            continue
        x = np.asarray(column.values, dtype=float)
        logged = np.log(x) if np.all(x > 0) else x
        if any(np.ptp(shifted - values) <= 1e-8 * max(1.0, np.ptp(values))
               and np.ptp(values) > 0 for shifted in (x, logged)):
            restated.append(name)
    return values, _without_columns(data, restated)


def _pure_interaction_findings(data, residual, response, family_used, top_pairs, seed):
    """Detections for pairs that matter when no column matters alone.

    A product of two centred columns leaves both marginal curves flat. The
    pair screen scores held-out rows, and pure noise scores about
    ``sqrt(32) / (n / 2)`` of the variance on 16 cells at one standard
    deviation; a pair is reported above three times that and above 1%.
    """
    from mboostrs.terms import screen_interactions

    keep = np.isfinite(residual)
    variance = float(np.var(residual[keep]))
    if variance <= 0 or keep.sum() < 50:
        return []
    if not keep.all():
        from mboostrs._frame import take_rows

        data, residual = take_rows(data, keep), residual[keep]
    pairs = screen_interactions(data, residual, response=response, seed=seed,
                                na_action="impute")
    floor = max(0.01, 3 * np.sqrt(32.0) / (residual.size / 2))
    findings = []
    for pair in pairs[:top_pairs]:
        share = float(pair.removed) / variance
        if share <= floor:
            break
        findings.append(Finding(
            finding=f"interaction between {pair.left} and {pair.right}, with no effect of "
                    "any column alone",
            effect_size=float(pair.removed), uncertainty=None, basis="detected",
            evidence={"columns": [pair.left, pair.right], "removed": float(pair.removed),
                      "share_of_variance": share, "candidates": len(pairs),
                      "family": family_used},
            next_action=(f"fit a joint term for {pair.left} x {pair.right} and score it on "
                         "held-out data"),
        ))
    return findings


def _main_terms(data, response, columns):
    """The additive terms for the screened columns.

    Each column gets the learner :func:`mboostrs.terms.classify_columns`
    names for it, the same dispatch ``suggest_terms`` and ``discover`` use:
    a two-valued column gets ``bols``, an unordered categorical column gets
    ``bols`` up to ``CATEGORICAL_BOLS_MAX_LEVELS`` levels and ``brandom``
    beyond that, and a measurement gets ``bbs``. A string categorical
    column never reaches ``bbs``, so the discovery entry point does not
    raise a formula-authoring error for a call that contains no formula
    (#168).
    """
    from mboostrs.discover import CATEGORICAL_BOLS_MAX_LEVELS
    from mboostrs.terms import DEFAULT_DF, classify_columns

    kinds = {kind.name: kind
             for kind in classify_columns(data, response=response)}
    terms = []
    for column in columns:
        kind = kinds.get(column)
        if kind is None:
            learner = "bols" if read_column(data, column).n_levels <= 2 else "bbs"
            terms.append(f"{learner}({column})")
        elif kind.kind == "categorical":
            if not kind.ordered and kind.levels <= CATEGORICAL_BOLS_MAX_LEVELS:
                terms.append(f"bols({quote_name(column)})")
            else:
                terms.append(f"brandom({quote_name(column)}, df={DEFAULT_DF})")
        elif kind.kind == "binary":
            terms.append(f"bols({quote_name(column)})")
        else:
            terms.append(f"bbs({quote_name(column)})")
    return terms


def _fit_additive(data, response, columns, family=None, seed=0, offset=None):
    """Fit the screened mains and return (model, mstop, formula).

    A column with at most two distinct values enters as ``bols``, a text or
    categorical column as ``brandom`` (one shrunken effect per level), and
    every other column as ``bbs``."""
    from mboostrs._control import boost_control
    from mboostrs.explore import tune_mstop
    from mboostrs.gamboost import gamboost

    def learner(name):
        column = read_column(data, name)
        if column.n_levels <= 2:
            return "bols"
        return "bbs" if column.kind == "numeric" else "brandom"

    terms = " + ".join(f"{learner(c)}({c})" for c in columns)
    formula = f"{quote_response(response)} ~ {terms}"
    extra = {} if offset is None else {"offset": offset}
    tuned = tune_mstop(formula, data, family=family, seed=seed, **extra)
    mstop = int(tuned.mstop)
    model = gamboost(formula, data, family=family,
                     control=boost_control(mstop=mstop), **extra)
    return model, mstop, formula


def _coordinate_surface_finding(data, response, columns, family, mstop, seed):
    """A measured finding when a coordinate tree beats ``bspatial`` for a pair.

    When the screened columns include a coordinate pair (``x`` and ``y``, or
    ``lat`` and ``lon``, and the other names read as coordinates),
    the learners are fitted with the other screened columns on the same five
    folds: ``bspatial(x, y)``, and a tree on the pair, ``btree(x, y)`` or
    ``btree(x, y, maxdepth=3)``, whichever the shape rule picks. The finding
    is emitted when the tree's held-out risk is lower than the surface's by
    more than the standard error of the paired fold differences. Returns None
    when there is no pair, or when the surface is not beaten by that margin.
    """
    from types import SimpleNamespace

    from mboostrs._probe import (
        _paired_gain,
        _relative_gain,
        _risk_floor,
        coordinate_beats,
        score_coordinate_candidates,
    )
    from mboostrs._screen import _coordinate_pair_names
    from mboostrs.cvrisk import cv_weights

    pair = _coordinate_pair_names([SimpleNamespace(name=c) for c in columns])
    if pair is None:
        return None
    x, y = pair
    others = [c for c in columns if c not in pair]
    rest = _main_terms(data, response, others)

    def with_pair(term):
        return f"{quote_response(response)} ~ " + " + ".join(rest + [term])

    stump_term = f"btree({quote_name(x)}, {quote_name(y)}, preset='classic')"
    deep_term = f"btree({quote_name(x)}, {quote_name(y)}, maxdepth=3, preset='classic')"
    surface_term = f"bspatial({quote_name(x)}, {quote_name(y)}, df=6.0)"
    candidates = {"bspatial": with_pair(surface_term),
                  "btree": with_pair(stump_term),
                  "btree3": with_pair(deep_term)}
    n_rows = int(np.asarray(read_column(data, response).values).shape[0])
    folds = cv_weights(n_rows, type="kfold", B=5, seed=seed)
    nu = _boost_nu(mstop)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        scores, _ = score_coordinate_candidates(
            data, response, candidates, family, folds, max(200, int(mstop)), nu)
    surface = scores["bspatial"]
    # The tree is the stump unless the depth-3 tree beats it by the shape
    # rule.
    deeper, _, _ = coordinate_beats(scores["btree"], scores["btree3"])
    tree = scores["btree3"] if deeper else scores["btree"]
    tree_term = deep_term if deeper else stump_term
    if not (np.isfinite(surface.risk) and np.isfinite(tree.risk)):
        return None
    paired = _paired_gain(surface, tree)
    if paired is None:
        return None
    mean, se = paired
    if not mean > se:
        return None
    floor = _risk_floor(family, data, response)
    share = _relative_gain(surface.risk, tree.risk, floor)
    scale = max(surface.risk - floor, 1e-12)
    return Finding(
        finding=f"{tree_term} beats {surface_term}",
        effect_size=float(share),
        uncertainty=_measured(se / scale),
        basis="measured",
        evidence={"columns": [x, y], "term": tree_term,
                  "surface_term": surface_term,
                  "surface_risk": float(surface.risk), "tree_risk": float(tree.risk),
                  "paired_difference": float(mean), "paired_se": float(se),
                  "folds": int(folds.shape[1]), "mstop": int(mstop)},
        next_action=(f"use {tree_term} for the location effect; keep {surface_term} "
                     "only if the surface is needed, and check both on held-out "
                     "data"),
    )


def _boost_nu(mstop):
    """The step length `insights` fits its additive model with."""
    from mboostrs._control import boost_control

    return float(boost_control(mstop=int(mstop)).nu)


def _dedupe_key(finding):
    """Identity of a finding for dedup: the distribution parameter it is
    about and the columns it concerns, sorted. A column can drive both the
    mean and the spread, and those are two findings."""
    parameter = finding.evidence.get("parameter", "mu")
    cols = finding.evidence.get("columns")
    if cols:
        return (parameter, "cols", tuple(sorted(cols)))
    return (parameter, "text", finding.finding)


def _without_columns(data, names):
    """``data`` without the columns ``names``, in the frame's own type."""
    names = [n for n in names if n is not None]
    if not names:
        return data
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if k not in names}
    drop = getattr(data, "drop", None)
    if drop is None:
        return data
    try:
        return drop(names)
    except TypeError:
        return drop(columns=names)


#: Bootstrap draws for the difference-in-differences estimate a design
#: finding reports; the full call in its next action uses the default.
_DESIGN_DID_BOOT = 199


def _design_findings(data, response, reading, seed):
    """Findings for a panel with a binary column that switches within entities.

    One finding per switching column. An absorbing switch (on and stays on)
    gets the staggered difference-in-differences estimate of
    :func:`mboostrs.causal.did`, never-treated entities as controls when
    there are any and not-yet-treated ones otherwise. A switch that turns
    off again has no estimate here; the finding says why.
    """
    from mboostrs._did import did

    findings = []
    for switch in reading.switches:
        evidence = {"columns": [switch.name], "design": "panel",
                    "entity": reading.entity, "time": reading.time,
                    "n_entities": reading.n_entities,
                    "n_periods": reading.n_periods,
                    "pattern": switch.pattern,
                    "adoption_periods": list(switch.adoption_periods),
                    "parameter": "design"}
        call = (f"mb.causal.did(data, {response!r}, {reading.entity!r}, "
                f"{reading.time!r}, treatment={switch.name!r})")
        if switch.pattern != "absorbing":
            findings.append(Finding(
                finding=(f"{switch.name} turns on and off within {reading.entity} "
                         f"over {reading.time}; its coefficient here is not a "
                         "treatment effect"),
                effect_size=float("nan"), uncertainty=None, basis="design",
                evidence=evidence,
                next_action=("estimate the effect with a design that allows "
                             "treatment to switch off; the coefficient in this "
                             "fit pools comparisons across entities and periods"),
            ))
            continue
        control = "never" if switch.n_never else "not_yet"
        try:
            result = did(data, response, reading.entity, reading.time,
                         treatment=switch.name, control=control,
                         n_boot=_DESIGN_DID_BOOT, seed=seed)
        except ValueError as err:
            evidence["did_error"] = str(err)
            findings.append(Finding(
                finding=(f"{switch.name} is adopted over {reading.time} within "
                         f"{reading.entity}; its coefficient here is not a "
                         "treatment effect"),
                effect_size=float("nan"), uncertainty=None, basis="design",
                evidence=evidence,
                next_action=f"declare the design and estimate it with {call}",
            ))
            continue
        evidence.update({"estimate": result.estimate,
                         "standard_error": result.standard_error,
                         "interval": list(result.interval),
                         "control": control,
                         "twfe": result.twfe["estimate"],
                         "pretrend_p_value": result.pretrend["p_value"],
                         "by_cohort": [dict(r) for r in result.by_cohort]})
        kind = "staggered" if switch.staggered else "single-period"
        if control == "not_yet":
            call = call[:-1] + ", control='not_yet')"
        findings.append(Finding(
            finding=(f"{switch.name} is adopted within {reading.entity} over "
                     f"{reading.time} ({kind}, {switch.n_switching} entities "
                     f"switch); difference-in-differences ATT"),
            effect_size=float(result.estimate),
            uncertainty=_measured(result.standard_error),
            basis="design",
            evidence=evidence,
            next_action=(f"report the effect from {call}, with its event-time "
                         "profile and pre-trend test; the bols term for "
                         f"{switch.name} below is a pooled coefficient, not this "
                         "effect"),
        ))
    return findings


def insights(data, response, *, top_mains=8, top_pairs=5, seed=0,  # noqa: C901
             family=None, offset=None):
    """Run screen -> fit -> diagnose -> propose; return ranked findings.

    Parameters
    ----------
    data : frame with the response column and candidate predictors.
    response : name of the response column.
    top_mains : how many screened columns enter the additive fit.
    top_pairs : how many screened pairs are reported as detections.
    seed : random seed threaded through the pipeline.
    family : model family for the fit. ``None`` infers one from the
        response: only values ``{0, 1}`` -> :class:`mboostrs.families.Binomial`,
        non-negative integers with more than two distinct values ->
        :class:`mboostrs.families.Poisson`, anything else the Gaussian
        default. The family used is recorded in every finding's evidence
        under ``"family"``.
    offset : array or column name, optional
        A per-row offset on the link scale, such as log exposure, for the
        Poisson, NBinomial and GammaReg families. Every screen, fit and
        held-out score uses it, and a column that only restates it (the
        exposure, or its logarithm) is not a candidate predictor. Without it,
        counts over unequal exposures show effects and overdispersion that
        belong to the exposure. The comparison of a coordinate tree with
        ``bspatial`` does not run with an offset.

    Returns
    -------
    list of :class:`Finding`, design findings first, then measured, then
    detected, deduplicated across the screen and propose stages.

    Warns
    -----
    PanelDesignWarning
        When the rows are a panel and a binary column switches on within
        entities: the fitted coefficient of that column is not its effect.
    """
    from mboostrs.explore import suggest_specifications, term_report
    from mboostrs.families import Poisson
    from mboostrs.terms import screen_interactions

    y = np.asarray(read_column(data, response).values, dtype=float)

    if family is None:
        family = _infer_family(y)
    family_used = _family_name(family)
    if offset is not None:
        offset, data = _insights_offset(offset, data, response, y, family)

    # 0. Design --------------------------------------------------------
    # A panel's entity column indexes rows; it is not a measurement, and a
    # smooth over it fits whatever order the ids were assigned in.
    from mboostrs._design import PanelDesignWarning, read_design

    reading = read_design(data, response)
    design = []
    if reading.is_panel:
        if reading.switches:
            design = _design_findings(data, response, reading, seed)
            names = ", ".join(repr(s.name) for s in reading.switches)
            warnings.warn(
                f"the rows are a panel ({reading.describe()}). The fitted "
                f"coefficient of {names} is not a treatment effect; see the "
                "design finding, or mb.causal.did.",
                PanelDesignWarning, stacklevel=2)
        data = _without_columns(data, [reading.entity])

    # 1. Screen ---------------------------------------------------------
    _, null_residual = _null_fit(y, family, offset)
    screened = data
    if offset is not None:
        from mboostrs.transforms import _with_columns

        screened = _with_columns(data, {response: null_residual})
    mains = _screen_mains(screened, response, top_k=top_mains)
    if not mains:
        return design + _pure_interaction_findings(
            data, null_residual, response, family_used, top_pairs, seed)
    columns = [m["column"] for m in mains]

    # 2. Fit, 3. Diagnose -------------------------------------------------
    # The fold fits inside tune_mstop and term_report predict on rows a
    # fold's spline basis never saw, which is what their own extrapolation
    # policy is for -- not something to report to the caller of insights().
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        model, mstop, formula = _fit_additive(data, response, columns,
                                              family=family, seed=seed, offset=offset)
        fitted = np.asarray(model.predict(type="response"), dtype=float).ravel()
        resid = y - fitted
        if offset is not None:
            resid = resid / _mean_scale(fitted, family)

        report = term_report(formula, data, response=response, family=family,
                             mstop=mstop, seed=seed, offset=offset)
        screened_pairs = screen_interactions(data, resid, response=response,
                                             seed=seed)
        try:
            shapes = _effect_shapes(model, data)
        except ValueError:
            # sensitivity() cannot yet map a bols(<string column>) term's
            # derived __by<k> column back to its source (#309); the findings
            # then carry no shape rather than the whole call failing.
            shapes = {}

    findings = []

    # Measured: what each fitted term earns (from term_report).
    for contrib in getattr(report, "contributions", []):
        term = contrib.get("term", "") if isinstance(contrib, dict) else getattr(
            contrib, "term", "")
        earned = contrib.get("earns", 0.0) if isinstance(contrib, dict) else getattr(
            contrib, "earns", 0.0)
        se = contrib.get("se", 0.0) if isinstance(contrib, dict) else getattr(
            contrib, "se", 0.0)
        cols = _term_columns(term, columns)
        shape = shapes.get(cols[0], "") if len(cols) == 1 else ""
        evidence = {"columns": cols, "term": term, "mstop": mstop,
                    "out_of_fold_gain": float(earned)}
        if shape:
            evidence["shape"] = shape
        action = (f"keep {term}" if earned > 0
                  else f"consider dropping {term}; refit and compare")
        switch = reading.switch(cols[0]) if len(cols) == 1 else None
        if switch is not None:
            evidence["design"] = "panel"
            action += (f"; the term predicts, but it is not the effect of "
                       f"{cols[0]}: see the design finding")
        findings.append(Finding(
            finding=f"held-out gain of {term}" + (f", {shape} effect" if shape else ""),
            effect_size=float(earned),
            uncertainty=_measured(se),
            basis="measured",
            evidence=evidence,
            next_action=action,
        ))

    # Measured: a coordinate tree that beats the smooth surface on the pair.
    coordinate = None if offset is not None else _coordinate_surface_finding(
        data, response, columns, family, mstop, seed)
    if coordinate is not None:
        findings.append(coordinate)

    # Detected: residual spread -> distributional suggestion. Only a Gaussian
    # contract makes the raw residual spread a test; a Binomial or a Poisson
    # fit has spread that legitimately moves with the mean, so the spread
    # finding would fire on a perfectly correct fit. The spread is tested
    # against every numeric column as well as the fitted value: a column that
    # moves only the spread is invisible to the fitted-value test.
    if _is_gaussian(family):
        spread = _spread_finding(model, data, response)
        if spread is not None:
            findings.append(spread)
    elif isinstance(family, Poisson):
        # For counts the question is not whether the spread moves with the
        # mean (Poisson says it does) but whether it moves *more* than the
        # mean: the Pearson dispersion, which is 1 for a true Poisson.
        mu = np.asarray(model.predict(type="response"), dtype=float).ravel()
        keep = np.isfinite(y) & np.isfinite(mu) & (mu > 0)
        n_kept = int(keep.sum())
        if n_kept > 1:
            dispersion = float(
                np.sum((y[keep] - mu[keep]) ** 2 / mu[keep]) / (n_kept - 1))
            if dispersion > 1.5:
                findings.append(Finding(
                    finding="counts are overdispersed relative to Poisson",
                    effect_size=dispersion,
                    uncertainty=None,
                    # In-sample residual structure with no model of it
                    # fitted: a detection, not a held-out measurement.
                    basis="detected",
                    evidence={"columns": [], "dispersion": dispersion},
                    next_action=("compare NegBinomial (or a Poisson-scale "
                                 "LSS) against Poisson on held-out risk"),
                ))

    # Detected: screened pairs on the residual (no model fitted).
    for pair in list(screened_pairs)[:top_pairs]:
        left = pair.left if hasattr(pair, "left") else pair[0]
        right = pair.right if hasattr(pair, "right") else pair[1]
        removed = pair.removed if hasattr(pair, "removed") else pair[2]
        if removed <= 0:
            continue
        findings.append(Finding(
            finding=f"interaction between {left} and {right}",
            effect_size=float(removed),
            uncertainty=None,
            basis="detected",
            evidence={"columns": [left, right], "removed": float(removed),
                      # Every pair the screen ranked, not only the reported ones.
                      "candidates": len(screened_pairs)},
            next_action=(f"add an interaction term for {left} x {right}, "
                         "refit, and score it before believing it"),
        ))

    # Measured: suggestions from the report (one change at a time).
    import re
    for sugg in suggest_specifications(report, screened=screened_pairs):
        # Columns named in the suggestion term: 'bbs(x2) %X% bbs(x3)' or
        # the screened-pair form 'x2 x x3'.
        cols = sorted({unquote_name(c) for c in re.findall(rf"bbs\(({N})\)", sugg.term or "")})
        if not cols:
            m = re.fullmatch(r"\s*(\w+)\s*x\s*(\w+)\s*", sugg.term or "")
            cols = sorted(m.groups()) if m else []
        if not cols:
            cols = _term_columns(sugg.term, columns)
        findings.append(Finding(
            finding=sugg.reason,
            effect_size=float(sugg.expected_gain),
            uncertainty=None,
            basis=sugg.basis,
            evidence={"columns": cols, "term": sugg.term,
                      "specification": sugg.specification,
                      **dict(sugg.evidence)},
            next_action=sugg.action,
        ))

    # 4. Deduplicate: measured wins over detected for the same columns ----
    for f in findings:
        f.evidence["family"] = family_used
    best = {}
    for f in findings:
        key = _dedupe_key(f)
        prev = best.get(key)
        if prev is None:
            best[key] = f
        elif prev.basis == "detected" and f.basis == "measured":
            best[key] = f
    findings = list(best.values())

    # Rank: measured first, then by |effect_size| descending. Design
    # findings lead, because they change how the rest read.
    findings.sort(key=lambda f: (0 if f.basis == "measured" else 1,
                                 -abs(f.effect_size)
                                 if np.isfinite(f.effect_size) else 0.0))
    for f in design:
        f.evidence["family"] = family_used
    return design + findings
