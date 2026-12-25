"""Task routes: which calls, in which order, and which topics, for one task.

The guide's topics explain methods; a task needs a few of them and a few
calls, and an agent that does not know which pays for reading many topics to
find out. A route names them. From the routes this module renders:

* ``agent_guide("tasks")``: the task menu, one line per task with its entry
  call, short enough to read before deciding whether the package covers the
  task at all;
* ``agent_guide(task="<task>")``: one page per task, assembled from the
  ``api_card`` of each call and the route's decisions, with the topics to
  read only when a decision needs them;
* the route table of the skill's entry page (``SKILL.md``), between its
  ``routes`` markers, which a test keeps equal to :func:`route_table`.

The decisions are the only prose a route holds. They state what the route
forces on the analyst, in a line each; the methods stay in the topics.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MENU_LIMIT", "PAGE_LIMIT", "ROUTES", "Route", "route_page", "route_table",
           "task_menu"]

#: The task menu stays below this many characters.
MENU_LIMIT = 2000
#: Each task page stays below this many characters.
PAGE_LIMIT = 4500


@dataclass(frozen=True)
class Route:
    """One task: what it is, its calls in order, its decisions, its topics."""

    #: The task as a user states it, for the menu and the skill's table.
    need: str
    #: The entry call or calls, with code in backticks as the skill's
    #: table shows it; the menu drops the backticks.
    entry: str
    #: Public names whose ``api_card`` the page shows, in call order.
    calls: tuple[str, ...]
    #: What the route forces the analyst to decide or check, a line each.
    decisions: tuple[str, ...]
    #: Guide topics to read when a decision needs more.
    topics: tuple[str, ...]


ROUTES: dict[str, Route] = {
    "explore": Route(
        need="Explore a table, no target",
        entry="`mb.explore_table`",
        calls=("explore_table",),
        decisions=(
            "Record what one row is and each column's meaning, units and timing "
            "before any screen.",
            "Do not invent an outcome; propose questions instead.",
        ),
        topics=("before-the-first-fit", "answering-a-question", "figures", "writing-the-report"),
    ),
    "predict": Route(
        need="Model and predict an outcome",
        entry="`mb.gamboost` + `mb.tune_mstop`",
        calls=("holdout", "gamboost", "tune_mstop"),
        decisions=(
            "Write the formula from a hypothesis about how the data arose; "
            "diagnose the fit, revise one thing, and compare on shared folds.",
            "Reserve evaluation rows by the deployment unit (rows, groups or "
            "future times) before tuning.",
            "Use the tuned .model and check .at_boundary before trusting mstop.",
            "Predict with type='response' for means or probabilities.",
        ),
        topics=("intelligent-use", "golden-path", "diagnostics", "fit-and-tune", "pitfalls",
                "comparing-factors", "writing-the-report"),
    ),
    "autofit": Route(
        need="Automatic baseline for your model",
        entry="`mb.autofit(data, 'y')`",
        calls=("autofit",),
        decisions=(
            "Fit your own specification first; this is one baseline for it. "
            "CatBoost and Kumo are others.",
            "Check the family it chose.",
            "Pass groups= or time= when evaluation must split by group or time, "
            "and check whether those columns also enter the predictors.",
            "Check model.surrogate_used: the default 'auto' falls back to "
            "the pure mboostrs route, with a warning, when onceover_kumo "
            "or its weights are absent; 'kumo' requires it.",
            "Compare model.active_stages with the column review.",
            "Predictive specification only: no estimand, no instrument; "
            "use the causal routes for effects.",
            "model.cv_risk is conditional on a spec discovered using all "
            "labels and optimistic: never compare it with honest CV or "
            "weight an ensemble by it; nested CV or untouched rows give "
            "the honest estimate.",
        ),
        topics=("intelligent-use", "autofit", "before-the-first-fit"),
    ),
    "reml": Route(
        need="REML smooth regression",
        entry="`mb.gam`",
        calls=("gam",),
        decisions=(
            "Every term is in the fit; there is no boosting path to tune.",
            "Read .convergence and the warnings before the effects.",
        ),
        topics=("direct-reml-gam", "uncertainty", "comparing-factors"),
    ),
    "distributional": Route(
        need="Location, scale and more",
        entry="`mb.gamboostLSS` or `mb.gamlss`",
        calls=("gamboostLSS", "gamlss", "evaluate_distribution"),
        decisions=(
            "Choose the family from the response's support (positive, counts, "
            "bounded) before the formulas.",
            "Score the distributional fit against the constant-spread one on "
            "held-out rows, not on the training rows.",
            "Name the parameter of each prediction: predict_parameters, not "
            "the location alone.",
        ),
        topics=("distributional-branch", "direct-reml-gam"),
    ),
    "counts": Route(
        need="Counts with excess zeros",
        entry="`mb.gamboostLSS` with `ZIPoLSS`",
        calls=("gamboostLSS", "ZIPoLSS"),
        decisions=(
            "Compare against Poisson and NBinomial on held-out risk before "
            "keeping the zero-inflation part.",
        ),
        topics=("distributional-branch",),
    ),
    "survival": Route(
        need="Time to one or more kinds of event",
        entry="`mb.cumulative_incidence`; `mb.cause_specific_cox`",
        calls=("cumulative_incidence", "cause_specific_cox", "glmboost"),
        decisions=(
            "With competing events, report cumulative incidence, not one minus "
            "Kaplan-Meier.",
            "A boosted CoxPH fit carries no standard error; cause_specific_cox "
            "gives one in one fit.",
        ),
        topics=("competing-risks",),
    ),
    "discover": Route(
        need="Explore a specified outcome",
        entry="`mb.discover`",
        calls=("discover",),
        decisions=(
            "Findings are proposals to verify on held-out data.",
        ),
        topics=("answering-a-question", "discover", "discover-limits", "comparing-factors",
                "writing-the-report"),
    ),
    "causal": Route(
        need="Average effect of a treatment",
        entry="`mb.causal.CausalSpec` + `mb.causal.aipw`",
        calls=("causal.CausalSpec", "causal.causal_trap_report", "causal.aipw"),
        decisions=(
            "Adjust for baseline confounders only; exclude post-treatment columns.",
            "Run causal_trap_report first: a blocking finding means no estimate.",
            "Check overlap and sensitivity before reporting.",
        ),
        topics=("causal", "causal-roles", "causal-average", "writing-the-report"),
    ),
    "heterogeneity": Route(
        need="How the effect varies",
        entry="`mb.causal.effect_model`; `mb.causal.subgroup_effects`",
        calls=("causal.effect_model", "causal.subgroup_effects"),
        decisions=(
            "Smooth modifiers: effect_model. Discrete subgroups: "
            "subgroup_effects, not a brandom term.",
            "Adjust for the number of subgroups scanned.",
        ),
        topics=("causal-heterogeneity", "causal-subgroups"),
    ),
    "transport": Route(
        need="Effect in another population",
        entry="`EffectModel.transport`",
        calls=("causal.effect_model", "causal.EffectModel.transport"),
        decisions=(
            "State the share of the target outside the source's range and both "
            "extrapolations.",
        ),
        topics=("causal-transport",),
    ),
    "panel": Route(
        need="Staggered adoption in panel data",
        entry="`mb.causal.did`",
        calls=("causal.did",),
        decisions=(
            "Report the group-time average, not the two-way fixed-effects "
            "coefficient.",
            "Read the pre-trend test and the event-time profile.",
        ),
        topics=("causal-panel",),
    ),
    "interrupted": Route(
        need="One series, known interruption",
        entry="`mb.causal.its`",
        calls=("causal.its",),
        decisions=(
            "Keep the pre-intervention trend straight; a smooth over time absorbs "
            "the effect.",
        ),
        topics=("causal-interrupted",),
    ),
    "measurement-error": Route(
        need="Exposure measured with error",
        entry="`mb.causal.regression_calibration`",
        calls=("causal.regression_calibration", "causal.iv_effect"),
        decisions=(
            "One noisy measurement cannot correct itself: use replicates or a "
            "validation subset.",
        ),
        topics=("measurement-error", "causal-instruments"),
    ),
    "score-audit": Route(
        need="Audit an outside score",
        entry="`mb.score_audit`",
        calls=("score_audit",),
        decisions=(
            "Recalibrate within each group before choosing a threshold.",
            "With costs, the cutoff on a calibrated probability is fp / (fp + fn).",
        ),
        topics=("score-audit",),
    ),
    "estimates": Route(
        need="Many estimates with standard errors",
        entry="`mb.shrink_effects`",
        calls=("shrink_effects",),
        decisions=(
            "Judge the top units by their shrunk estimates, not the raw ones.",
            "Quote the count of real effects with its interval; it is weakly "
            "identified.",
        ),
        topics=("shrink-effects",),
    ),
    "selection": Route(
        need="Outcome seen only on selected rows",
        entry="`mb.sample_selection`",
        calls=("sample_selection",),
        decisions=(
            "Name a column that moves selection but not the outcome, and argue it "
            "from how the data arose.",
            "Report the corrected figures beside the naive ones.",
        ),
        topics=("sample-selection", "missing-data"),
    ),
    "spillover": Route(
        need="Randomized treated shares",
        entry="`mb.causal.saturation_effects`",
        calls=("causal.saturation_effects",),
        decisions=(
            "Report direct and spillover effects; the treated-minus-untreated "
            "difference is neither.",
            "Treating everyone beyond the largest share tested is an extrapolation.",
        ),
        topics=("causal-spillover",),
    ),
    "attrition": Route(
        need="Unequal attrition in a trial",
        entry="`mb.causal.attrition_bounds`",
        calls=("causal.attrition_bounds", "causal.aipw"),
        decisions=(
            "Report the bounds beside any adjusted estimate; missing at random "
            "is an assumption.",
            "Give the outcome's real range as support= for the Manski bounds.",
        ),
        topics=("attrition-bounds", "causal-average"),
    ),
    "discontinuity": Route(
        need="Treatment switching at a cutoff",
        entry="`mb.causal.rd_effect`",
        calls=("causal.rd_effect",),
        decisions=(
            "Pass treatment= when the cutoff changes the chance of treatment "
            "rather than deciding it.",
            "Read the density test and the covariate jumps before the estimate.",
            "The effect holds at the cutoff, not across the range.",
        ),
        topics=("causal-discontinuity",),
    ),
    "bunching": Route(
        need="Bunching below a threshold",
        entry="`mb.causal.bunching`",
        calls=("causal.bunching",),
        decisions=(
            "Notch or kink: a notch leaves a hole above the threshold, a kink does not.",
            "Compare a few degrees and bin widths; the counterfactual is a model.",
        ),
        topics=("causal-bunching",),
    ),
}


def task_menu() -> str:
    """One line per task: its name, the need, and the entry call."""
    width = max(len(name) for name in ROUTES)
    lines = ["mboostrs tasks. Read one with mboostrs.agent.agent_guide(task=\"<task>\").", ""]
    lines += [f"  {name:<{width}}  {route.need}: {route.entry.replace('`', '')}"
              for name, route in ROUTES.items()]
    return "\n".join(lines) + "\n"


def route_page(task: str) -> str:
    """The page for one task: its calls with their cards, then its decisions
    and the topics behind them."""
    from mboostrs.agent_docs import TOPICS
    from mboostrs.api_card import api_card

    if task not in ROUTES:
        raise ValueError(f"unknown task {task!r}; the tasks are {', '.join(ROUTES)}")
    route = ROUTES[task]
    parts = [f"# Task: {route.need}", "", f"Start with {route.entry}.", "",
             "## Calls, in order", ""]
    for number, name in enumerate(route.calls, start=1):
        parts += [f"{number}. {name}", "", "```", api_card(name), "```", ""]
    parts += ["## Decisions this task forces", ""]
    parts += [f"- {line}" for line in route.decisions]
    parts += ["", "## Read when a decision needs more", ""]
    parts += [f"- {topic}: {TOPICS[topic][1]}" for topic in route.topics]
    return "\n".join(parts) + "\n"


def route_table() -> str:
    """The skill's route table, one row per task."""
    rows = ["| Task | Start with | Page |", "|---|---|---|"]
    rows += [f"| {route.need} | {route.entry} | `{name}` |"
             for name, route in ROUTES.items()]
    return "\n".join(rows) + "\n"
