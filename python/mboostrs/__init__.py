"""mboostrs — Component-wise functional gradient boosting (R mboost semantics in Rust).

AI agents and new users: call ``mboostrs.agent.agent_guide()`` for the analysis
workflow and ``mboostrs.agent.agent_guide("index")`` for its topic sections
(missing values, uncertainty, categoricals, costs, unattended pipelines);
``python -m mboostrs skill install`` installs it as a coding-agent skill
(also at ``docs/skills/analyzing-data-with-mboostrs/SKILL.md``);
``mboostrs.insights(df, response)`` proposes candidate findings to verify.
"""

from mboostrs import datasets
from mboostrs._compat import MOVED_IN_0_3_0 as _MOVED_IN_0_3_0
from mboostrs._compat import warn_deprecated as _warn_deprecated
from mboostrs._control import BoostControl, boost_control
from mboostrs._errors import (
    MboostrsError,
    MboostrsKeyError,
    MboostrsRuntimeError,
    MboostrsValueError,
)
from mboostrs._preflight import validate
from mboostrs._provenance import provenance
from mboostrs._warning_collect import collect_warnings
from mboostrs.absorption import scale_absorption
from mboostrs.build import build_info
from mboostrs.capabilities import (
    capabilities,
    family_capabilities,
    learner_capabilities,
    method_capabilities,
    validation_capabilities,
)
from mboostrs.capacity import select_capacity
from mboostrs.compare import CompareSpec, compare_to_r
from mboostrs.competing import cause_specific_cox, cumulative_incidence
from mboostrs.conformal import (
    ConformalReliabilityWarning,
    adaptive_conformal_stream,
    conformal_interval,
)
from mboostrs.cost import estimate_cost
from mboostrs.cvrisk import cv_weights, make_grid, weighted_median
from mboostrs.decision import DecisionReport, decision_from_distribution
from mboostrs.declarations import check_declarations
from mboostrs.diagnostics import (
    acf_residuals,
    calibration_frame,
    centile_fan_data,
    coef_all,
    coverage,
    density_overlay_data,
    deviance_increment,
    deviance_profile,
    interval_metrics,
    ipc_weights,
    outlier_frame,
    pit,
    predict_all,
    q_stats,
    quantile_residuals,
    residual_frame,
    same_family_gap,
    worm_data,
)
from mboostrs.direct_gam import gam
from mboostrs.discover import discover
from mboostrs.distribution_evaluation import (
    evaluate_distribution,
)
from mboostrs.double_model import DoubleModel
from mboostrs.effects import (
    accumulated_local_effect,
    average_elasticity,
    average_marginal_effect,
    distributional_contrast,
    prediction_contrast,
    prediction_profile,
)
from mboostrs.equivalence import (
    equivalence_sets,
    selection_report,
    substitution_sets,
)
from mboostrs.explore import (
    compare_specifications,
    cv_risk,
    evaluate_specification,
    heteroscedasticity,
    holdout,
    pair_term_for,
    sensitivity,
    suggest_specifications,
    term_report,
    tune_mstop,
)
from mboostrs.families import (
    AUC,
    AdaExp,
    Binomial,
    Cindex,
    CoxPH,
    Expectile,
    GammaReg,
    Gaussian,
    GaussReg,
    Gehan,
    HingeLoss,
    Huber,
    Hurdle,
    Laplace,
    Loglog,
    Lognormal,
    Multinomial,
    NBinomial,
    Poisson,
    PropOdds,
    Quantile,
    Weibull,
)
from mboostrs.folds import (
    FoldScheme,
    blocked_folds,
    grouped_folds,
    known_group_folds,
    loo_folds,
    repeated_kfold_folds,
    rolling_folds,
    stratified_folds,
)
from mboostrs.formula import expand_formula, parse_formula, parse_gamboost_formula
from mboostrs.gamboost import GAMBoostModel, gamboost
from mboostrs.gamlss import (
    BCCGLSS,
    BCPELSS,
    BCTLSS,
    JSULSS,
    PIGLSS,
    ZINBLSS,
    BetaLSS,
    BinomialLSS,
    DirichletLSS,
    GammaLSS,
    GaussianKnownVarLSS,
    GaussianLSS,
    GeometricLSS,
    GumbelLSS,
    InverseGaussianLSS,
    LogisticLSS,
    LogLogLSS,
    LogNormalLSS,
    LSSModel,
    NBinomialLSS,
    NegativeBinomialLSS,
    Pareto2LSS,
    PoissonLSS,
    StudentTLSS,
    WeibullLSS,
    ZeroAdjustedGammaLSS,
    ZeroAdjustedPoissonLSS,
    ZIPoLSS,
    cvrisk_gamboostLSS,
    cvrisk_glmboostLSS,
    diagonal_grid,
    gamboostLSS,
    glmboostLSS,
    make_grid_lss,
    stabsel_gamboostLSS,
    stabsel_glmboostLSS,
)
from mboostrs.glmboost import GLMBoostModel, glmboost
from mboostrs.graph_search import graph_search

# `insights` is bound to the function, not the submodule of the same name: the
# from-import runs after the submodule is bound on the package and replaces it.
from mboostrs.insights import insights
from mboostrs.interactions import expand_interactions, learner_design
from mboostrs.learners import (
    Bbs,
    Bconstrained,
    Bkernel,
    Bmono,
    Bmrf,
    Bns,
    Bols,
    Brad,
    Brandom,
    Bspatial,
    Btree,
    Buser,
    Hinge,
)
from mboostrs.model_selection import (
    FAMILY_SETS,
    compare_models,
    family_set,
    gaic_table,
    profile_mstop,
    r_squared,
    scan_lss_families,
)
from mboostrs.quantile import MultiQuantileModel, quantile_boost
from mboostrs.rearrange import rearrange_quantiles
from mboostrs.reference_gap import reference_gap
from mboostrs.residual_checks import (
    cluster_residual_check,
    influence_check,
    revision_checks,
    time_residual_check,
)
from mboostrs.residual_scan import scan_residuals
from mboostrs.result_json import dump_result_json, load_result_json
from mboostrs.sample_selection import sample_selection
from mboostrs.score_audit import score_audit
from mboostrs.selection import (
    deselect,
    gam_refit,
    gamlss_refit,
    probe,
)
from mboostrs.serialize import load_model, save_model
from mboostrs.shrinkage import shrink_effects
from mboostrs.specification_curve import specification_curve
from mboostrs.split_refit import split_refit
from mboostrs.stabsel import stabsel
from mboostrs.staged import (
    StagedBoostModel,
    StageSpec,
    autofit,
    staged,
    stages_from_spec,
)
from mboostrs.summary import compare_summaries
from mboostrs.survey import survey_mean, survey_regression
from mboostrs.survival_evaluation import evaluate_survival
from mboostrs.table_exploration import explore_table
from mboostrs.terms import (
    classify_columns,
    column_screen,
    expand_pairs,
    label_evidence,
    screen_discontinuities,
    screen_interactions,
    suggest_terms,
)
from mboostrs.transforms import MissingnessWarning, imputation_diagnostics
from mboostrs.uncertainty import EmpiricalCopulaWarp


def digest(obj) -> str:
    """Return a concise, deterministic summary card of a fitted mboostrs object."""
    fn = getattr(obj, "digest", None)
    if not callable(fn):
        raise TypeError(
            f"digest() expects a fitted mboostrs model or result with a .digest() method; "
            f"got {type(obj).__name__}"
        )
    return fn()

from mboostrs import (  # noqa: F401
    agent,
    causal,
    conformal,
    diagnostics,
    families,
    learners,
    quantile,
    results,
)

# Importing public names from these submodules causes Python to bind the
# submodule itself on the package.  They are implementation modules, not part
# of the flat public API (unlike ``datasets`` and ``plot`` above).
for _submodule in (
    "build", "compare", "competing", "cvrisk", "explain", "serialize", "shrinkage",
    "survey",
):
    globals().pop(_submodule, None)
del _submodule
# These two submodules share their name with a function that moved in 0.3.0
# (``mb.agent.api_card``, ``mb.causal.effect_modifiers``). Unbinding them
# lets ``mb.api_card`` reach ``__getattr__``, which warns and returns the
# function, as it did before the move.
for _submodule in ("api_card", "effect_modifiers"):
    globals().pop(_submodule, None)
del _submodule

__version__ = "0.3.0"


def __getattr__(name):
    """Load `mboostrs.plot` the first time something asks for it.

    Importing it eagerly cost **509 ms of a 559 ms** `import mboostrs` -- 453
    of them inside `altair`, which pulls `jsonschema` and, through it,
    `rfc3987_syntax`, whose module body alone took 349 ms (measured with
    `python -X importtime`). Every caller paid that to fit a model, and a
    caller who never draws a chart paid it for nothing.

    `mboostrs.plot` still resolves on first use, so `mb.plot.plot_risk(fit)`
    and `from mboostrs import plot` are unchanged; only the moment of the
    import moves. PEP 562 module `__getattr__` is what makes that possible
    without a stub object standing in for the module.
    """
    if name == "plot":
        import importlib

        try:
            module = importlib.import_module("mboostrs.plot")
        except ImportError as exc:
            # An AttributeError, not the ImportError itself: hasattr() and
            # inspect.getmembers() -- the first calls an agent makes to
            # discover the API -- only skip a name whose lookup raises
            # AttributeError (#308). `from mboostrs import plot` and
            # `import mboostrs.plot` go through the import system and still
            # raise plot.py's ImportError with the install hint.
            raise AttributeError(str(exc)) from exc
        globals()["plot"] = module
        return module
    if name in _MOVED_IN_0_3_0:
        # `from mboostrs import X` looks X up twice: once inside importlib
        # (a hasattr check) and once from the caller's line. Warn on the
        # second, so the warning points at the caller and appears once.
        import sys

        if not sys._getframe(1).f_code.co_filename.startswith("<frozen importlib"):
            _warn_deprecated(f"mboostrs.{name}")
        return getattr(globals()[_MOVED_IN_0_3_0[name]], name)
    if name in _REMOVED_IN_0_3_0:
        raise AttributeError(
            f"mboostrs.{name} was removed in 0.3.0. {_REMOVED_IN_0_3_0[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_AUTOFIT = "Use mb.autofit(data, response) for an automatic model."
_SEARCH = ("Use mb.autofit for an automatic model, or mb.discover to see what "
           "is in the data.")
#: The automatic-fit entry points retired in 0.3.0, with what to use instead.
_REMOVED_IN_0_3_0 = {
    "autospec": _AUTOFIT,
    "fit": _AUTOFIT,
    "Fit": _AUTOFIT,
    "reproduce": "It replayed the decision trail of mb.fit, which was removed with it.",
    "DecisionTrail": "It recorded mb.fit's decisions, and was removed with it.",
    "ReproductionResult": "It was the result of mb.reproduce, which was removed.",
    "open_search": _SEARCH,
    "SearchSession": _SEARCH,
    "SearchEvidence": _SEARCH,
    "modeler_loop": _SEARCH,
    "auto_policy": _SEARCH,
    "OrderedCategoryWarning": "autospec raised it; autospec was removed.",
    "CostBudget": "It set the budget of the search session and the policy ladder, "
                  "which were removed. " + _SEARCH,
    "Spent": "It reported what the policy ladder spent, and was removed with it.",
    "FitCache": "It cached the policy ladder's fits, and was removed with it.",
    "PairedTest": "It compared rungs of the policy ladder, and was removed with it.",
    "PolicyResult": "It was the result of mb.auto_policy, which was removed. " + _SEARCH,
    "ModelerResult": "It was the result of mb.modeler_loop, which was removed. " + _SEARCH,
    "SpecificationJudgment": "It was a step of mb.modeler_loop, which was removed.",
    "Transcript": "It recorded mb.modeler_loop's steps, and was removed with it.",
}


#: Submodules that hold public names outside the top level, as
#: ``mb.<submodule>.<name>``. Tools that list the whole API read this.
_PUBLIC_SUBMODULES = ("agent", "causal", "results")


def _public_api():
    """Every public name and its object: the top level, then each name in
    :data:`_PUBLIC_SUBMODULES`, keyed as ``"causal.aipw"``. ``plot`` is left
    out when Altair, an optional dependency, is not installed."""
    names = {name: globals()[name] for name in __all__ if name != "plot"}
    if "plot" in __all__:
        try:
            names["plot"] = __getattr__("plot")
        except (AttributeError, ImportError):
            pass
    for module_name in _PUBLIC_SUBMODULES:
        module = globals()[module_name]
        names.update({f"{module_name}.{name}": getattr(module, name)
                      for name in module.__all__})
    return names


def __dir__():
    return sorted([*globals(), "plot"])

__all__ = [
    "dump_result_json",
    "load_result_json",
    "digest",
    "insights",
    "discover",
    "explore_table",
    "graph_search",
    "reference_gap",
    "score_audit",
    "sample_selection",
    "shrink_effects",
    "cumulative_incidence",
    "cause_specific_cox",
    "survey_mean",
    "survey_regression",
    "collect_warnings",
    "check_declarations",
    "select_capacity",
    "compare_specifications",
    "cv_risk",
    "average_marginal_effect",
    "accumulated_local_effect",
    "average_elasticity",
    "distributional_contrast",
    "prediction_profile",
    "evaluate_specification",
    "evaluate_distribution",
    "holdout",
    "prediction_contrast",
    "sensitivity",
    "suggest_specifications",
    "pair_term_for",
    "tune_mstop",
    "specification_curve",
    "evaluate_survival",
    "deselect",
    "equivalence_sets",
    "substitution_sets",
    "selection_report",
    "probe",
    "gam",
    "gamlss",
    "gam_refit",
    "gamlss_refit",
    "split_refit",
    "term_report",
    "classify_columns",
    "label_evidence",
    "expand_pairs",
    "scan_residuals",
    "screen_interactions",
    "screen_discontinuities",
    "column_screen",
    "suggest_terms",

    "__version__",
    "boost_control",
    "build_info",
    "provenance",
    "BoostControl",
    "compare_summaries",
    "capabilities",
    "family_capabilities",
    "learner_capabilities",
    "method_capabilities",
    "validation_capabilities",
    "ConformalReliabilityWarning",
    "MissingnessWarning",
    "load_model",
    "save_model",
    "adaptive_conformal_stream",
    "conformal_interval",
    "rearrange_quantiles",
    "calibration_frame",
    "centile_fan_data",
    "coef_all",
    "coverage",
    "density_overlay_data",
    "deviance_increment",
    "deviance_profile",
    "ipc_weights",
    "interval_metrics",
    "outlier_frame",
    "pit",
    "predict_all",
    "q_stats",
    "quantile_residuals",
    "residual_frame",
    "same_family_gap",
    "worm_data",
    "glmboost",
    "GLMBoostModel",
    "estimate_cost",
    "gamboost",
    "GAMBoostModel",
    "Gaussian",
    "Binomial",
    "NBinomial",
    "Hurdle",
    "PropOdds",
    "Poisson",
    "Laplace",
    "GammaReg",
    "GaussReg",
    "AdaExp",
    "Quantile",
    "MultiQuantileModel",
    "quantile_boost",
    "Expectile",
    "Huber",
    "CoxPH",
    "Weibull",
    "Loglog",
    "Lognormal",
    "HingeLoss",
    "Hinge",
    "Multinomial",
    "AUC",
    "Gehan",
    "Cindex",
    "BCCGLSS",
    "BCPELSS",
    "BCTLSS",
    "BetaLSS",
    "BinomialLSS",
    "DirichletLSS",
    "GammaLSS",
    "GaussianLSS",
    "GaussianKnownVarLSS",
    "GeometricLSS",
    "GumbelLSS",
    "ZeroAdjustedGammaLSS",
    "LogisticLSS",
    "InverseGaussianLSS",
    "JSULSS",
    "LogLogLSS",
    "LogNormalLSS",
    "NBinomialLSS",
    "NegativeBinomialLSS",
    "Pareto2LSS",
    "PIGLSS",
    "PoissonLSS",
    "StudentTLSS",
    "WeibullLSS",
    "ZeroAdjustedPoissonLSS",
    "ZINBLSS",
    "ZIPoLSS",
    "LSSModel",
    "glmboostLSS",
    "gamboostLSS",
    "cvrisk_glmboostLSS",
    "cvrisk_gamboostLSS",
    "stabsel_glmboostLSS",
    "stabsel_gamboostLSS",
    "make_grid_lss",
    "Bols",
    "Bbs",
    "Bmrf",
    "Bmono",
    "Bns",
    "Bspatial",
    "Btree",
    "Brandom",
    "Bkernel",
    "Bconstrained",
    "Buser",
    "Brad",
    "expand_formula",
    "expand_interactions",
    "learner_design",
    "parse_formula",
    "parse_gamboost_formula",
    "acf_residuals",
    "cv_weights",
    "heteroscedasticity",
    "cluster_residual_check",
    "imputation_diagnostics",
    "influence_check",
    "time_residual_check",
    "revision_checks",
    "scale_absorption",
    "diagonal_grid",
    "FoldScheme",
    "blocked_folds",
    "grouped_folds",
    "known_group_folds",
    "loo_folds",
    "repeated_kfold_folds",
    "rolling_folds",
    "stratified_folds",
    "r_squared",
    "weighted_median",
    "make_grid",
    "stabsel",
    "staged",
    "autofit",
    "stages_from_spec",
    "StagedBoostModel",
    "DoubleModel",
    "StageSpec",
    "DecisionReport",
    "decision_from_distribution",
    "EmpiricalCopulaWarp",
    "validate",
    "compare_models",
    "CompareSpec",
    "compare_to_r",
    "gaic_table",
    "profile_mstop",
    "scan_lss_families",
    "FAMILY_SETS",
    "family_set",
    "agent",
    "causal",
    "datasets",
    "plot",
    "results",
    "MboostrsError",
    "MboostrsValueError",
    "MboostrsRuntimeError",
    "MboostrsKeyError",
]
