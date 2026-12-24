---
name: analyzing-data-with-mboostrs
description: Explore a table with or without a target, review column roles, and fit, tune, interpret and save mboostrs models. Covers additive boosting, REML GAMs, distributional regression, causal analysis.
---

# Analyzing data with mboostrs

## Understand the table first

Before screening, choosing terms or calling an automatic fit, identify
what one row represents and review **every column** (data dictionary,
sample values). Record each field’s meaning, units, timing, role and
use or exclusion. Never assign meaning by name pattern, regex or dtype;
these and automatic suggestions are clues only. If renumbering a code
should leave predictions unchanged, fit no numeric trend to it. Resolve
material ambiguities with the analyst or state what you left out and why.

[Review column roles](topics/before-the-first-fit.md) first. With no
target, explore and propose questions without inventing an outcome. Use
[the runnable first analysis](topics/golden-path.md) ("golden-path") to
tune, predict and check a fit.

## Check the installed API

```sh
python -m mboostrs guide before-the-first-fit golden-path
python -m mboostrs sig tune_mstop
python -m mboostrs guide tasks task:panel
```

`mb.agent.agent_guide(name)` gives a topic; `mb.agent.api_card(name)`
a signature, return type and example. 

## Choose the fitting route

`mb.agent.agent_guide(task="panel")` gives a task's calls, signatures
and forced decisions.

<!-- routes:start -->
| Task | Start with | Page |
|---|---|---|
| Explore a table, no target | `mb.explore_table` | `explore` |
| Model and predict an outcome | `mb.gamboost` + `mb.tune_mstop` | `predict` |
| Automatic baseline for your model | `mb.autofit(data, 'y')` | `autofit` |
| REML smooth regression | `mb.gam` | `reml` |
| Location, scale and more | `mb.gamboostLSS` or `mb.gamlss` | `distributional` |
| Counts with excess zeros | `mb.gamboostLSS` with `ZIPoLSS` | `counts` |
| Time to one or more kinds of event | `mb.cumulative_incidence`; `mb.cause_specific_cox` | `survival` |
| Explore a specified outcome | `mb.discover` | `discover` |
| Average effect of a treatment | `mb.causal.CausalSpec` + `mb.causal.aipw` | `causal` |
| How the effect varies | `mb.causal.effect_model`; `mb.causal.subgroup_effects` | `heterogeneity` |
| Effect in another population | `EffectModel.transport` | `transport` |
| Staggered adoption in panel data | `mb.causal.did` | `panel` |
| One series, known interruption | `mb.causal.its` | `interrupted` |
| Exposure measured with error | `mb.causal.regression_calibration` | `measurement-error` |
| Audit an outside score | `mb.score_audit` | `score-audit` |
| Many estimates with standard errors | `mb.shrink_effects` | `estimates` |
| Outcome seen only on selected rows | `mb.sample_selection` | `selection` |
| Randomized treated shares | `mb.causal.saturation_effects` | `spillover` |
| Unequal attrition in a trial | `mb.causal.attrition_bounds` | `attrition` |
| Treatment switching at a cutoff | `mb.causal.rd_effect` | `discontinuity` |
| Bunching below a threshold | `mb.causal.bunching` | `bunching` |
<!-- routes:end -->

Work as a modeller, in the loop of "intelligent-use" (read it before the
first fit): declare the estimand; hypothesize the data generating process;
fit the simplest specification; diagnose it with `mb.scan_residuals`; revise
one thing; test it on shared folds; repeat. `mb.gam` and `mb.gamboost` fit your formula, `mb.glmboost`
fits linear learners, `mb.staged` adds stages by hand, and
`mb.quantile_boost` fits joint quantiles.

Build a candidate set with any tool: CatBoost, Kumo (`onceover[kumo]`), your
own code, as benchmarks and for ideas. `mb.autofit` is one
automatic baseline; never report `autofit` alone. With `onceover_kumo` and
its weights installed, Kumo proposes its specification;
`model.surrogate_used` says if it did. Its `cv_risk` is conditional on a
spec discovered using all labels and optimistic: never compare it with
honest CV or weight an ensemble by it; use nested CV or untouched rows.
`mb.fit`/`mb.autospec` were removed in 0.3.0.

Respect a supplied formula; flag conflicts with the column review first.

## Decisions that affect correctness

- Reserve evaluation rows before screening, imputation, tuning or term
  selection, and split the same way inside tuning (`folds=`):

  | Prediction is for | Test rows | Folds |
  |---|---|---|
  | new rows | `mb.holdout(data)` | `folds=5` |
  | new groups | `mb.holdout(data, groups="g")` | `mb.grouped_folds(g, B=5)` |
  | future times | `mb.holdout(data, time="t")` | `mb.rolling_folds(n, B=5, time=t, embargo=gap)` |

  Set `embargo` to at least the outcome's length in time, so no training
  outcome overlaps a judged row.
- Match family to response support; binary is 0/1. Use
  `type="response"` for probabilities/means: `predict` on a boosted fit
  defaults to the link scale.
- For groups absent from training pass `unseen_levels="zero_effect"` to
  `mb.gam(...).predict`.
- Terms are formula syntax, not Python constructors:
  `"y ~ bols(x) + bbs(z, df=4) + brandom(site, df=4)"`; a two-column
  surface is `bbs(x, z)` (= `bspatial(x, z)`); `bmrf(region, K=K)` is
  areal (0-based codes), `bmono(x)` monotone. Exclude IDs/post-outcome
  columns; set a missing-data policy; keep category dtypes consistent.
- Boosting: inspect `tune_mstop`'s `.mstop`/`.at_boundary`, use `.model`
  (reuses its fitted path); a boundary optimum needs more search or a
  reported budget limit. REML: inspect `.convergence`/warnings; no stop
  count to tune.
- Term gains, selection frequency, coefficient intervals and causal
  effects answer different questions; a CV standard error is not an
  effect interval. Read the uncertainty route before inferential claims.

## Open only the references needed

Each quoted name works with `python -m mboostrs guide NAME`.

| Need | Topics |
|---|---|
| First model and call conventions | "intelligent-use", "golden-path", "quick-reference", "autofit" |
| Data roles, missing values, categorical levels | "before-the-first-fit", "missing-data", "categoricals" |
| Draft or inspect a formula | "screen-and-draft", "interactions-and-terms" |
| Tune boosting and define evaluation folds | "fit-and-tune", "pitfalls" |
| REML and uncertainty after term search | "direct-reml-gam", "uncertainty", "uncertainty-selection" |
| Residual patterns or a weak held-out score | "diagnostics", "modeling-tactics", "specification-search" |
| Scores, estimates, noisy or missing data | "score-audit", "shrink-effects", "survey", "measurement-error", "sample-selection", "attrition-bounds", "competing-risks" |
| Distributions and scenario comparisons | "distributional-branch", "sensitivity-and-contrasts" |
| Interpret and report a fit | "reading-a-fit", "interpretation", "explain", "closing-the-analysis" |
| Automated exploration and compute budgets | "insights", "discover", "discover-limits", "costs", "unattended-pipelines" |
| Python, R and Rust names; saving a model | "task-map", "task-map-interpret-export" |
| Causal designs | "causal", "causal-roles", "causal-average", "causal-outcome-models", "causal-heterogeneity", "causal-effect-model-checks", "causal-effect-modifiers", "causal-transport", "causal-subgroups", "causal-overlap-sensitivity", "causal-instruments", "causal-panel", "causal-interrupted", "causal-spillover", "causal-discontinuity", "causal-bunching" |

Worked analyses: "example:rent-analysis", "example:claims-distributional",
"example:readmissions-pitfalls", "example:pm25-reference-gap",
"example:disc-screening". Do not copy their thresholds.

## Finish at the requested scope

Diagnose when it answers a live question; budget searches with "costs".
Keep final test rows out of revisions.

Report formula, family, split, tuning/convergence status, measured
performance, warnings, limitations. Save with `mb.save_model(model, path)`.

`python -m mboostrs skill install` copies this folder to
`.claude/skills/` (`--dest DIR` for another directory).
