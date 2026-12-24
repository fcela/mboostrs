# Python API manual

One page per public function and class exported by `mboostrs` and its `agent`, `causal` and `results` submodules, generated from the installed package by `tools/generate_api_manual.py`. Each page gives the live signature, the parameters, return value and errors from the docstring, and a link to the source lines. Class pages document every public method and property. The task-oriented [API reference](../appendix/api_reference.ipynb) groups the same names by purpose.

Frequently used entries: [`gamboost`](functions/gamboost.md), [`glmboost`](functions/glmboost.md), [`GAMBoostModel.predict`](classes/GAMBoostModel.md#gamboostmodel-predict), [`LSSModel.predict`](classes/LSSModel.md#lssmodel-predict), [`CvRiskResult`](classes/CvRiskResult.md), [`FoldScheme`](classes/FoldScheme.md).

## Functions

| Name | Summary |
|---|---|
| [`accumulated_local_effect`](functions/accumulated_local_effect.md) | Estimate a centered univariate accumulated local effect. |
| [`acf_residuals`](functions/acf_residuals.md) | Compute residual autocorrelation and autocorrelation of selected powers. |
| [`adaptive_conformal_stream`](functions/adaptive_conformal_stream.md) | Online Adaptive Conformal Inference (Gibbs & Candès, 2021). |
| [`agent.agent_guide`](functions/agent_guide.md) | Return the agent skill text, a topic section, a task page, or a file path. |
| [`causal.aipw`](functions/aipw.md) | Cross-fitted augmented inverse-probability estimate for binary treatment. |
| [`agent.api_card`](functions/api_card.md) | A bounded card for one function, method or class. |
| [`causal.attrition_bounds`](functions/attrition_bounds.md) | Bound a randomized effect when outcomes are missing at different rates. |
| [`autofit`](functions/autofit.md) | Discover and fit a CV-gated staged model or a distributional double model. |
| [`average_elasticity`](functions/average_elasticity.md) | Average a finite elasticity or semi-elasticity of response prediction. |
| [`average_marginal_effect`](functions/average_marginal_effect.md) | Average row-specific finite derivatives of the full fitted prediction. |
| [`blocked_folds`](functions/blocked_folds.md) | Split rows into contiguous held-out blocks. |
| [`boost_control`](functions/boost_control.md) | The control record a fitting function takes. |
| [`build_info`](functions/build_info.md) | Return immutable compile-time identity for the loaded Rust extension. |
| [`causal.bunching`](functions/bunching.md) | Excess mass below a notch, or at a kink, against a polynomial counterfactual. |
| [`calibration_frame`](functions/calibration_frame.md) | Compare observed and fitted means within bins. |
| [`capabilities`](functions/capabilities.md) | Return family, learner, Python-method and workflow capability tables. |
| [`causal.causal_trap_report`](functions/causal_trap_report.md) | Check a declared causal design against the data before estimating it. |
| [`cause_specific_cox`](functions/cause_specific_cox.md) | Cox model of one cause's hazard with partial-likelihood standard errors. |
| [`centile_fan_data`](functions/centile_fan_data.md) | Observed responses and fitted centiles ordered by one numeric covariate. |
| [`check_declarations`](functions/check_declarations.md) | Test each declaration of a specification against the data. |
| [`causal.ci_test`](functions/ci_test.md) | Test whether ``x`` and ``y`` are independent given ``given``. |
| [`classify_columns`](functions/classify_columns.md) | Describe each predictor and name the learner suggested for it. |
| [`cluster_residual_check`](functions/cluster_residual_check.md) | Measure the share of response-residual variance between clusters. |
| [`coef_all`](functions/coef_all.md) | Return one coefficient row per learner, boosting step and component. |
| [`collect_warnings`](functions/collect_warnings.md) | Show each repeated warning once, with a count, when the block ends. |
| [`column_screen`](functions/column_screen.md) | Scatterplot diagnostics of the response against each column. |
| [`compare_models`](functions/compare_models.md) | Compare models across multiple metrics. |
| [`compare_specifications`](functions/compare_specifications.md) | Score several candidate models on the same folds. |
| [`compare_summaries`](functions/compare_summaries.md) | Put several fitted models side by side as one :class:`Summary`. |
| [`compare_to_r`](functions/compare_to_r.md) | Compare a mboostrs fit against R mboost. |
| [`conformal_interval`](functions/conformal_interval.md) | Distribution-free prediction intervals for a fitted standard model. |
| [`causal.confounding_benchmark`](functions/confounding_benchmark.md) | Benchmark sensitivity by omitting one measured covariate at a time. |
| [`causal.confounding_sensitivity`](functions/confounding_sensitivity.md) | Bias grid for one omitted baseline confounder under an additive model. |
| [`coverage`](functions/coverage.md) | Compute empirical coverage of prediction intervals. |
| [`cumulative_incidence`](functions/cumulative_incidence.md) | Cumulative incidence of each cause, by group (Aalen-Johansen). |
| [`cv_risk`](functions/cv_risk.md) | Out-of-fold risk of a right-hand side. |
| [`cv_weights`](functions/cv_weights.md) | Generate cross-validation fold weights. |
| [`cvrisk_gamboostLSS`](functions/cvrisk_gamboostLSS.md) | Cross-validated risk for a mixed structured ``gamboostLSS`` model. |
| [`cvrisk_glmboostLSS`](functions/cvrisk_glmboostLSS.md) | Cross-validated risk for a linear GAMLSS over a grid of per-parameter |
| [`decision_from_distribution`](functions/decision_from_distribution.md) | Compute optimal asymmetric-loss commitments from a predictive distribution. |
| [`density_overlay_data`](functions/density_overlay_data.md) | Observed and average fitted response distributions on one grid. |
| [`deselect`](functions/deselect.md) | Drop base learners with a small share of the risk reduction, then refit. |
| [`deviance_increment`](functions/deviance_increment.md) | Per-observation deviance contributions. |
| [`deviance_profile`](functions/deviance_profile.md) | Bin joint deviance contributions along a numeric covariate. |
| [`diagonal_grid`](functions/diagonal_grid.md) | A grid whose points give every distribution parameter the same budget. |
| [`causal.did`](functions/did.md) | Average effect of a treatment adopted at different times (staggered DiD). |
| [`digest`](functions/digest.md) | Return a concise, deterministic summary card of a fitted mboostrs object. |
| [`discover`](functions/discover.md) | Run the rule-driven analysis of ``response`` on ``data``. |
| [`distributional_contrast`](functions/distributional_contrast.md) | Contrast a fitted LSS mean, quantile, or exceedance probability. |
| [`dump_result_json`](functions/dump_result_json.md) | Serialize a result dictionary or JSON data with reversible nonfinite values. |
| [`causal.effect_model`](functions/effect_model.md) | Estimate the conditional average treatment effect ``tau(x)``. |
| [`causal.effect_modifiers`](functions/effect_modifiers.md) | Test whether the effect changes along each covariate, using the AIPW scores. |
| [`agent.elicit_causal_spec`](functions/elicit_causal_spec.md) | Interview a judgment layer for a causal design and validate it. |
| [`equivalence_sets`](functions/equivalence_sets.md) | Learners whose design spaces overlap at or above ``threshold``. |
| [`estimate_cost`](functions/estimate_cost.md) | Count the fits of a call and time one fit, without running the call. |
| [`evaluate_distribution`](functions/evaluate_distribution.md) | Evaluate a fitted scalar-response LSS distribution on supplied data. |
| [`evaluate_specification`](functions/evaluate_specification.md) | Evaluate one specification and retain its held-out evidence. |
| [`evaluate_survival`](functions/evaluate_survival.md) | Brier score and time-dependent AUC of a CoxPH model at fixed horizons. |
| [`expand_formula`](functions/expand_formula.md) | Resolve ``.`` and ``- term`` against the data, returning a plain formula. |
| [`expand_interactions`](functions/expand_interactions.md) | Rewrite ``a %X% b`` terms into buser references. |
| [`expand_pairs`](functions/expand_pairs.md) | Interaction terms for ``pairs``, or for every pair when none are given. |
| [`explore_table`](functions/explore_table.md) | Audit keys, ordering, redundancy and replicated associations before choosing a target. |
| [`family_capabilities`](functions/family_capabilities.md) | Return family support and evidence rows for both frontends. |
| [`family_set`](functions/family_set.md) | Return the candidate LSS family names for one response support. |
| [`gaic_table`](functions/gaic_table.md) | Compare same-sample fits using an explicitly named stopping criterion. |
| [`gam`](functions/gam.md) | Fit a penalized GAM by REML from a formula, with no boosting. |
| [`gam_refit`](functions/gam_refit.md) | Refit a boosted model's terms as one penalized GAM with REML smoothing. |
| [`gamboost`](functions/gamboost.md) | Fit a component-wise boosted additive model. |
| [`gamboostLSS`](functions/gamboostLSS.md) | Fit a distributional additive model with linear, spline, and structured learners. |
| [`gamlss`](functions/gamlss.md) | Fit a distributional regression by REML from one formula per parameter. |
| [`gamlss_refit`](functions/gamlss_refit.md) | Refit a distributional model's terms as one penalized likelihood with |
| [`glmboost`](functions/glmboost.md) | Fit a component-wise boosted linear model. |
| [`glmboostLSS`](functions/glmboostLSS.md) | Fit a linear GAMLSS by component-wise boosting. |
| [`graph_search`](functions/graph_search.md) | Fit and test graph-based specifications on common outer folds. |
| [`grouped_folds`](functions/grouped_folds.md) | K-fold splits that keep each group entirely on one side. |
| [`heteroscedasticity`](functions/heteroscedasticity.md) | Measure how residual spread changes across fitted values. |
| [`holdout`](functions/holdout.md) | Split a frame into a search part and a test part. |
| [`imputation_diagnostics`](functions/imputation_diagnostics.md) | Report the R-squared of each model-based predictor fill, by column. |
| [`influence_check`](functions/influence_check.md) | Use leverage and deletion refits to assess changes associated with individual rows. |
| [`insights`](functions/insights.md) | Run screen -> fit -> diagnose -> propose; return ranked findings. |
| [`agent.install_skill`](functions/install_skill.md) | Copy the skill, its topics and examples to ``dest/analyzing-data-with-mboostrs/``. |
| [`interval_metrics`](functions/interval_metrics.md) | Weighted coverage, width, and proper central-interval score. |
| [`ipc_weights`](functions/ipc_weights.md) | Inverse probability of censoring weights (mboost ``IPCweights``). |
| [`causal.its`](functions/its.md) | Level and slope change of an interrupted time series. |
| [`causal.iv_effect`](functions/iv_effect.md) | Cross-fitted partially linear instrumental-variable estimate for a binary |
| [`known_group_folds`](functions/known_group_folds.md) | K-fold splits in which every held-out row has a group-mate in training. |
| [`label_evidence`](functions/label_evidence.md) | Read a whole-number column against the response; see `LabelEvidence`. |
| [`learner_capabilities`](functions/learner_capabilities.md) | Return base-learner support and evidence rows for both frontends. |
| [`learner_design`](functions/learner_design.md) | Build a reusable design and penalty for one base-learner term. |
| [`agent.llm_describe`](functions/llm_describe.md) | Send the model's description to a language model and return the reply. |
| [`agent.llm_explain_prompt`](functions/llm_explain_prompt.md) | Render a fitted model as a prompt for a language model. |
| [`load_model`](functions/load_model.md) | Read a model artifact written by :func:`save_model`. |
| [`load_result_json`](functions/load_result_json.md) | Decode a :func:`dump_result_json` document into plain Python result data. |
| [`loo_folds`](functions/loo_folds.md) | Leave-one-out: fold ``i`` holds out row ``i`` alone (``n`` folds). |
| [`make_grid`](functions/make_grid.md) | Build a per-parameter ``mstop`` grid for distributional cross-validation. |
| [`make_grid_lss`](functions/make_grid_lss.md) | Per-parameter 1-D mstop grid, mirroring gamboostLSS::make.grid's marginal |
| [`method_capabilities`](functions/method_capabilities.md) | Return public method support for ``frontend='python'`` or ``'r'``. |
| [`causal.negative_control`](functions/negative_control.md) | Estimate a prespecified negative-control exposure or outcome effect. |
| [`outlier_frame`](functions/outlier_frame.md) | Observations ranked by absolute residual, largest first. |
| [`causal.overlap_report`](functions/overlap_report.md) | Summarize where the estimated propensity leaves the overlap bounds. |
| [`pair_term_for`](functions/pair_term_for.md) | The learner that carries an interaction between two columns. |
| [`parse_formula`](functions/parse_formula.md) | Split a linear formula into its response and predictor names. |
| [`parse_gamboost_formula`](functions/parse_gamboost_formula.md) | Parse an additive formula into its response and learner objects. |
| [`pit`](functions/pit.md) | Probability integral transform for LSS models with CDF support. |
| [`predict_all`](functions/predict_all.md) | Return a table of fitted values (and response for in-sample). |
| [`prediction_contrast`](functions/prediction_contrast.md) | Average a full-model prediction change over the supplied rows. |
| [`prediction_profile`](functions/prediction_profile.md) | Weighted partial dependence and optional individual conditional curves. |
| [`probe`](functions/probe.md) | Select terms by the first entry of a permuted shadow, then refit them. |
| [`profile_mstop`](functions/profile_mstop.md) | Evaluate a model at different mstop values. |
| [`provenance`](functions/provenance.md) | Return build, environment and optional data identity metadata for a result. |
| [`q_stats`](functions/q_stats.md) | Binned quantile-residual moment summaries. |
| [`quantile_boost`](functions/quantile_boost.md) | Simultaneously CV-tune and fit multiple conditional quantile models in one Rust pass. |
| [`quantile_residuals`](functions/quantile_residuals.md) | Randomized quantile residuals. |
| [`r_squared`](functions/r_squared.md) | Generalized R-squared for a distributional model, as ``gamlss::Rsq``. |
| [`causal.rank_by_effect`](functions/rank_by_effect.md) | Rank new rows by estimated effect, using only rows with overlap. |
| [`causal.rd_effect`](functions/rd_effect.md) | Effect at a cutoff of a running variable (sharp or fuzzy RD). |
| [`rearrange_quantiles`](functions/rearrange_quantiles.md) | Predict several quantile or expectile fits and sort each row across levels. |
| [`reference_gap`](functions/reference_gap.md) | Compare a specification with a tree reference and rank candidate revisions. |
| [`causal.regression_calibration`](functions/regression_calibration.md) | Slope of an outcome on an exposure that is measured with error. |
| [`repeated_kfold_folds`](functions/repeated_kfold_folds.md) | ``repeats`` independent k-fold partitions, side by side. |
| [`residual_frame`](functions/residual_frame.md) | Diagnostic residual table for any model. |
| [`revision_checks`](functions/revision_checks.md) | Run the cluster, time and influence checks and report their revisions. |
| [`rolling_folds`](functions/rolling_folds.md) | Rolling-origin splits: train on the past, judge on what comes next. |
| [`same_family_gap`](functions/same_family_gap.md) | Compare a linear boost at its cross-validated step with the same-family GLM. |
| [`sample_selection`](functions/sample_selection.md) | Fit an outcome observed only for selected rows, with Heckman's model. |
| [`causal.saturation_effects`](functions/saturation_effects.md) | Direct and spillover effects in a design that randomizes treated shares. |
| [`save_model`](functions/save_model.md) | Write `model` to `path` as a schema-versioned JSON artifact. |
| [`scale_absorption`](functions/scale_absorption.md) | Test whether a fitted LSS scale effect survives a more flexible mean. |
| [`scan_lss_families`](functions/scan_lss_families.md) | Scan candidate LSS families and rank by a metric. |
| [`scan_residuals`](functions/scan_residuals.md) | Scan the residuals of a fitted model for structure it leaves out. |
| [`score_audit`](functions/score_audit.md) | Audit an external probability score: calibration, recalibration, costs. |
| [`screen_discontinuities`](functions/screen_discontinuities.md) | Screen for axis-aligned and diagonal step discontinuities. |
| [`screen_interactions`](functions/screen_interactions.md) | Rank candidate pairs by the residual variation they explain out of sample. |
| [`select_capacity`](functions/select_capacity.md) | Extend a formula with interaction capacity only where it pays. |
| [`selection_report`](functions/selection_report.md) | Equivalence sets, substitution sets and deselection, read together. |
| [`sensitivity`](functions/sensitivity.md) | How much the fitted function moves across each variable's range. |
| [`shrink_effects`](functions/shrink_effects.md) | Shrink many effect estimates and count the real ones. |
| [`specification_curve`](functions/specification_curve.md) | Score the specifications a search touched on one shared fold partition. |
| [`split_refit`](functions/split_refit.md) | Choose terms on one random half of the rows and estimate them by REML on |
| [`stabsel`](functions/stabsel.md) | Stability selection for mboostrs models. |
| [`stabsel_gamboostLSS`](functions/stabsel_gamboostLSS.md) | Stability selection for a mixed structured ``gamboostLSS`` model. |
| [`stabsel_glmboostLSS`](functions/stabsel_glmboostLSS.md) | Stability selection for a linear GAMLSS (R's stabsel.mboostLSS). |
| [`stages_from_spec`](functions/stages_from_spec.md) | Decompose a DGP specification (e.g. ``onceover_kumo.DgpSpec``) into stages. |
| [`stratified_folds`](functions/stratified_folds.md) | K-fold splits that preserve the class proportions of ``y``. |
| [`causal.subgroup_effects`](functions/subgroup_effects.md) | Treatment effect in each subgroup, with multiplicity and shrinkage. |
| [`substitution_sets`](functions/substitution_sets.md) | Learners that stability selection picks in turn rather than together. |
| [`suggest_specifications`](functions/suggest_specifications.md) | Rank candidate changes by their expected held-out gain. |
| [`suggest_terms`](functions/suggest_terms.md) | The main-effect right-hand side suggested for ``data``. |
| [`survey_mean`](functions/survey_mean.md) | Estimate a population mean from a weighted, stratified, clustered sample. |
| [`survey_regression`](functions/survey_regression.md) | Fit a linear regression to a weighted, stratified, clustered sample. |
| [`term_report`](functions/term_report.md) | Refit a specification without each term, and each term in other shapes. |
| [`time_residual_check`](functions/time_residual_check.md) | Test whether residuals are correlated across ordered time points. |
| [`tune_mstop`](functions/tune_mstop.md) | Cross-validate the step count, doubling the grid while the risk still falls. |
| [`validate`](functions/validate.md) | The issues that ``predict(newdata)`` would meet, before it runs. |
| [`validation_capabilities`](functions/validation_capabilities.md) | Return the explicit validation ledger behind advertised capabilities. |
| [`weighted_median`](functions/weighted_median.md) | The weighted median, matching ``gamboostLSS:::weighted.median``. |
| [`worm_data`](functions/worm_data.md) | Return worm-plot deviation data. |

## Classes

| Name | Summary |
|---|---|
| [`causal.AIPWResult`](classes/AIPWResult.md) | Cross-fitted AIPW estimate with reconstructible row contributions. |
| [`results.ALE1DResult`](classes/ALE1DResult.md) | A centered univariate accumulated-local-effect curve and its support. |
| [`AUC`](classes/AUC.md) | Smoothed 1 - AUC ranking loss (mboost::AUC()). |
| [`AdaExp`](classes/AdaExp.md) | Exponential loss, ``exp(-(2y - 1) f)`` — the AdaBoost loss. |
| [`results.AdaptiveConformalStream`](classes/AdaptiveConformalStream.md) | Online Adaptive Conformal Inference stream (Gibbs & Candès, 2021). |
| [`results.AicResult`](classes/AicResult.md) | An information-criterion path: the value at each iteration, the |
| [`agent.Assumption`](classes/Assumption.md) | One causal statement with its provenance, never inferred from data. |
| [`agent.AssumptionLedger`](classes/AssumptionLedger.md) | The causal statements a run depends on, tagged by who vouched for them. |
| [`causal.AttritionBounds`](classes/AttritionBounds.md) | Responder difference, Lee and Manski bounds, and the tipping point. |
| [`BCCGLSS`](classes/BCCGLSS.md) | Box-Cox-Cole-Green family: ``mu`` (log link, median), ``sigma`` |
| [`BCPELSS`](classes/BCPELSS.md) | Box-Cox power-exponential family with four fitted parameters. |
| [`BCTLSS`](classes/BCTLSS.md) | Box-Cox t family with ``mu``, ``sigma``, ``nu``, and ``tau``. |
| [`causal.BLPProjection`](classes/BLPProjection.md) | A linear projection of the effect on covariates, usable as a ranking source. |
| [`Bbs`](classes/Bbs.md) | Penalized B-spline (P-spline) base-learner (R `bbs`). |
| [`Bconstrained`](classes/Bconstrained.md) | Constrained P-spline base-learner (R `bconstrained`). |
| [`BetaLSS`](classes/BetaLSS.md) | Beta location-precision family: ``mu`` (logit link, mean in (0,1)), |
| [`Binomial`](classes/Binomial.md) | Binomial log-likelihood with a logit link, for a two-class response. |
| [`BinomialLSS`](classes/BinomialLSS.md) | Binomial location family: ``mu`` (logit link, probability). |
| [`Bkernel`](classes/Bkernel.md) | Kernel base-learner (R `bkernel`). |
| [`Bmono`](classes/Bmono.md) | Monotone-constrained P-spline learner (R `bmono`). |
| [`Bmrf`](classes/Bmrf.md) | Markov Random Field base-learner (R `bmrf`). |
| [`Bns`](classes/Bns.md) | Ridge-penalized B-spline base-learner (mboostrs extension). |
| [`Bols`](classes/Bols.md) | Ordinary least-squares base-learner (R `bols`). |
| [`BoostControl`](classes/BoostControl.md) | How long to boost, and how far each step goes. |
| [`Brad`](classes/Brad.md) | Radial-basis base-learner (R `brad`, extended with ARD scaling and kernels). |
| [`Brandom`](classes/Brandom.md) | Random-effects base-learner (R `brandom`). |
| [`Bspatial`](classes/Bspatial.md) | Tensor-product P-spline base-learner (R `bspatial`). |
| [`Btree`](classes/Btree.md) | Tree base-learner (R `btree`). Fits decision stumps by default. |
| [`causal.BunchingResult`](classes/BunchingResult.md) | Excess and missing mass at a threshold, with the counterfactual. |
| [`Buser`](classes/Buser.md) | User-supplied base-learner (R `buser`). |
| [`causal.CITest`](classes/CITest.md) | A test of ``x`` independent of ``y`` given the columns in ``given``. |
| [`results.CapacitySelection`](classes/CapacitySelection.md) | The capacity ladder :func:`select_capacity` measured, and what it kept. |
| [`agent.CausalDraft`](classes/CausalDraft.md) | A proposed causal design: a spec a person has not yet confirmed. |
| [`causal.CausalSpec`](classes/CausalSpec.md) | A binary-treatment causal question and its adjustment design. |
| [`results.CauseSpecificCox`](classes/CauseSpecificCox.md) | A Cox model of one cause's hazard, the other causes censored. |
| [`Cindex`](classes/Cindex.md) | Uno's IPCW-weighted concordance ("C-index") loss (mboost::Cindex()). |
| [`results.ColumnKind`](classes/ColumnKind.md) | What a column looks like, the learner that follows, and what else it |
| [`results.CompareReport`](classes/CompareReport.md) | Structured comparison report between Python and R. |
| [`CompareSpec`](classes/CompareSpec.md) | Specification for a single model comparison. |
| [`results.ConformalInterval`](classes/ConformalInterval.md) | Prediction intervals with their calibration evidence attached. |
| [`ConformalReliabilityWarning`](classes/ConformalReliabilityWarning.md) | Warning emitted when conformal reliability diagnostics detect risk to coverage. |
| [`results.ContrastResult`](classes/ContrastResult.md) | A standardized full-model prediction contrast and its row contributions. |
| [`CoxPH`](classes/CoxPH.md) | Cox partial likelihood for right-censored survival data. |
| [`results.CumulativeIncidence`](classes/CumulativeIncidence.md) | Cumulative incidence of each cause, by group, at stated times. |
| [`results.CvReport`](classes/CvReport.md) | Summary of a cross-validation run for standard and distributional models. |
| [`results.CvRiskResult`](classes/CvRiskResult.md) | Cross-validated risk along the boosting path. |
| [`DecisionReport`](classes/DecisionReport.md) | Result of :func:`decision_from_distribution`. |
| [`results.DeclarationCheck`](classes/DeclarationCheck.md) | The test of one declaration against the fit. |
| [`results.Deselection`](classes/Deselection.md) | The terms :func:`deselect` kept and dropped, and the refitted model. |
| [`causal.DiDResult`](classes/DiDResult.md) | Group-time ATTs under staggered adoption and their averages. |
| [`DirichletLSS`](classes/DirichletLSS.md) | Dirichlet family for compositional responses: ``K`` concentration |
| [`results.DiscontinuityHit`](classes/DiscontinuityHit.md) | One evaluated boundary from :func:`screen_discontinuities`. |
| [`results.DiscoveryResult`](classes/DiscoveryResult.md) | What :func:`discover` found, with the decisions that produced it. |
| [`results.DistributionEvaluationResult`](classes/DistributionEvaluationResult.md) | Row-level distribution scores and aggregate predictive diagnostics. |
| [`DoubleModel`](classes/DoubleModel.md) | A distributional fit from two staged models and an optional joint refit. |
| [`results.EffectContrast`](classes/EffectContrast.md) | The average change in a linear predictor when covariates move, with its interval. |
| [`causal.EffectModel`](classes/EffectModel.md) | A conditional average treatment effect ``tau(x)``, fitted by the |
| [`causal.EffectModifiers`](classes/EffectModifiers.md) | Per-covariate tests of effect modification, with a joint projection. |
| [`results.ElasticityResult`](classes/ElasticityResult.md) | Average and row-specific finite log-response derivatives. |
| [`EmpiricalCopulaWarp`](classes/EmpiricalCopulaWarp.md) | Invertible empirical rank-Gaussian target warp (``y <-> z``). |
| [`results.EquivalenceSets`](classes/EquivalenceSets.md) | Groups of learners whose design spaces overlap at or above a threshold. |
| [`results.EvaluationResult`](classes/EvaluationResult.md) | Held-out predictions, scoring semantics and provenance for one specification. |
| [`results.ExecutionReport`](classes/ExecutionReport.md) | Versioned summary of the numerical route used by a fitted model. |
| [`Expectile`](classes/Expectile.md) | Asymmetric squared error loss for expectile regression. |
| [`results.FamilySelectionEvidence`](classes/FamilySelectionEvidence.md) | Audit record of automatic family selection inside :func:`autofit`. |
| [`results.Finding`](classes/Finding.md) | One thing the discovery pipeline found, and what to do about it. |
| [`results.FittedStage`](classes/FittedStage.md) | Immutable record of one completed boosting stage. |
| [`FoldScheme`](classes/FoldScheme.md) | An ``(n, B)`` in-bag weight matrix, and what it means. |
| [`GAMBoostModel`](classes/GAMBoostModel.md) | Fitted generalized additive boosting model. |
| [`GLMBoostModel`](classes/GLMBoostModel.md) | Fitted gradient boosting model with one linear learner per design column. |
| [`results.GamRefit`](classes/GamRefit.md) | A jointly penalized refit of a set of terms, with Bayesian intervals. |
| [`results.GamlssRefit`](classes/GamlssRefit.md) | A penalized refit of a distributional model's terms, all parameters |
| [`GammaLSS`](classes/GammaLSS.md) | Gamma location-shape family: ``mu`` (log link, mean), ``sigma`` (log link, |
| [`GammaReg`](classes/GammaReg.md) | Gamma log-likelihood with a log link, for a positive continuous response. |
| [`GaussReg`](classes/GaussReg.md) | Squared error loss with an identity link, without R's `mboost` equivalent. |
| [`Gaussian`](classes/Gaussian.md) | Squared error loss, ``0.5 * (y - f)**2``, with an identity link. |
| [`GaussianKnownVarLSS`](classes/GaussianKnownVarLSS.md) | Normal location-scale family for outcomes that carry a known sampling |
| [`GaussianLSS`](classes/GaussianLSS.md) | Normal location-scale family: ``mu`` (identity link), ``sigma`` (log link). |
| [`Gehan`](classes/Gehan.md) | Gehan rank loss for AFT survival models (mboost::Gehan()). |
| [`GeometricLSS`](classes/GeometricLSS.md) | :math:`\text{Geom}(\pi)` geometric location family: ``mu`` (log link, |
| [`GumbelLSS`](classes/GumbelLSS.md) | Gumbel location-scale family for maxima — the standard extreme-value |
| [`Hinge`](classes/Hinge.md) | Adaptive hinge base-learner that estimates a piecewise-linear effect. |
| [`HingeLoss`](classes/HingeLoss.md) | Hinge loss, ``max(0, 1 - y f)`` — the support vector loss. |
| [`Huber`](classes/Huber.md) | Huber's robust loss: quadratic near zero, linear in the tails. |
| [`Hurdle`](classes/Hurdle.md) | The count part of a hurdle model: a zero-truncated negative binomial. |
| [`causal.ITSResult`](classes/ITSResult.md) | Segmented regression of an interrupted series. |
| [`causal.IVResult`](classes/IVResult.md) | A cross-fitted instrumental-variable estimate, its interval and its first-stage diagnostics. |
| [`results.InfluenceFinding`](classes/InfluenceFinding.md) | The influence check, with the per-row measures and exact deletion refits. |
| [`InverseGaussianLSS`](classes/InverseGaussianLSS.md) | Inverse Gaussian family: ``mu`` (log link, mean), ``sigma`` (log link, |
| [`JSULSS`](classes/JSULSS.md) | Johnson's SU family: ``mu`` (identity link, location), ``sigma`` |
| [`agent.LLMJudge`](classes/LLMJudge.md) | A judge backed by any OpenAI-compatible chat endpoint. |
| [`LSSModel`](classes/LSSModel.md) | Fitted gamboostLSS/glmboostLSS model (one predictor per parameter). |
| [`results.LabelEvidence`](classes/LabelEvidence.md) | Whether a whole-number column's values act as labels or as a measurement. |
| [`Laplace`](classes/Laplace.md) | Absolute error loss, ``\|y - f\|``, with an identity link. |
| [`results.LearnerDesign`](classes/LearnerDesign.md) | A fitted design/penalty recipe for ``buser`` and inspection. |
| [`LogLogLSS`](classes/LogLogLSS.md) | Log-logistic AFT family. Takes a right-censored ``Surv(time, status)`` |
| [`LogNormalLSS`](classes/LogNormalLSS.md) | Log-normal distribution for a positive, right-skewed response. |
| [`LogisticLSS`](classes/LogisticLSS.md) | Logistic family: ``mu`` (identity link, location), ``sigma`` (log link, |
| [`Loglog`](classes/Loglog.md) | Log-logistic accelerated-failure-time model for right-censored data. |
| [`Lognormal`](classes/Lognormal.md) | Log-normal accelerated-failure-time model for right-censored data. |
| [`results.LssCvRiskResult`](classes/LssCvRiskResult.md) | Cross-validated LSS risk over a per-parameter mstop grid. |
| [`results.LssStabSelResult`](classes/LssStabSelResult.md) | Stability-selection result for combined LSS learner/parameter effects. |
| [`results.MarginalEffectResult`](classes/MarginalEffectResult.md) | Average and row-specific finite derivatives of the full prediction. |
| [`MboostrsError`](classes/MboostrsError.md) | Base class for every mboostrs error, carrying error attributes. |
| [`MboostrsKeyError`](classes/MboostrsKeyError.md) | A missing map key, such as a column the model needs but the data lacks. |
| [`MboostrsRuntimeError`](classes/MboostrsRuntimeError.md) | A numerical or solver failure in the Rust engine. |
| [`MboostrsValueError`](classes/MboostrsValueError.md) | A failed validation: a bad argument, shape, parameter, or response. |
| [`causal.MeasurementErrorResult`](classes/MeasurementErrorResult.md) | A slope corrected for measurement error in the exposure. |
| [`MissingnessWarning`](classes/MissingnessWarning.md) | Predicting rows whose missing values the fit never saw in training. |
| [`results.MstopTuning`](classes/MstopTuning.md) | A cross-validated step count, and whether the grid grew to find it. |
| [`MultiQuantileModel`](classes/MultiQuantileModel.md) | Simultaneously fitted conditional quantile models sharing one learner basis. |
| [`Multinomial`](classes/Multinomial.md) | Multinomial logistic likelihood for an unordered K-class response. |
| [`NBinomial`](classes/NBinomial.md) | Negative binomial log-likelihood with a log link, for overdispersed counts. |
| [`NBinomialLSS`](classes/NBinomialLSS.md) | Negative-binomial family: ``mu`` (log link, mean), ``sigma`` (log link, |
| [`NegativeBinomialLSS`](classes/NegativeBinomialLSS.md) | Negative-binomial location-scale family: ``mu`` (log link, mean), ``sigma`` |
| [`causal.NegativeControlResult`](classes/NegativeControlResult.md) | A prespecified negative-control estimate and its expected null value. |
| [`causal.OverlapRanking`](classes/OverlapRanking.md) | The top group of rows by estimated effect, ranked inside the overlap region. |
| [`causal.OverlapReport`](classes/OverlapReport.md) | Rows whose estimated propensity lies outside ``bounds``, where they |
| [`PIGLSS`](classes/PIGLSS.md) | Poisson-inverse-Gaussian family: ``mu`` (log link, mean), ``sigma`` |
| [`Pareto2LSS`](classes/Pareto2LSS.md) | Pareto type-2 (Lomax) family: ``mu`` (log link, scale), ``sigma`` (log |
| [`results.PathRow`](classes/PathRow.md) | One learner update in a fitted boosting path. |
| [`Poisson`](classes/Poisson.md) | Poisson log-likelihood with a log link, for counts. |
| [`PoissonLSS`](classes/PoissonLSS.md) | :math:`P(\mu)` Poisson location family: ``mu`` (log link, mean). |
| [`results.PredictionProfileResult`](classes/PredictionProfileResult.md) | A weighted partial-dependence curve with optional ICE predictions. |
| [`results.Probing`](classes/Probing.md) | Result of :func:`probe`: selected terms, the first shadow, and its entry iteration. |
| [`PropOdds`](classes/PropOdds.md) | Proportional-odds cumulative model for an ordered categorical response. |
| [`Quantile`](classes/Quantile.md) | Check (pinball) loss for quantile regression. |
| [`causal.RDResult`](classes/RDResult.md) | The jump at the cutoff, its intervals, and the design checks. |
| [`results.RearrangedQuantiles`](classes/RearrangedQuantiles.md) | Sorted predictions at several levels and the crossings found before sorting. |
| [`results.ReferenceGapResult`](classes/ReferenceGapResult.md) | Result of comparing a specification with a tree reference, including candidate revisions. |
| [`results.RevisionFinding`](classes/RevisionFinding.md) | One residual check: what it found, the evidence, and the revision. |
| [`results.RevisionReport`](classes/RevisionReport.md) | The three checks run together, in the order cluster, time, influence. |
| [`results.SameFamilyGap`](classes/SameFamilyGap.md) | Log-likelihood gap between a boost and the same-family GLM. |
| [`results.SampleSelectionResult`](classes/SampleSelectionResult.md) | Outcome and selection equations fitted jointly. |
| [`causal.SaturationEffects`](classes/SaturationEffects.md) | Direct, spillover and total effects by treated share. |
| [`results.ScaleAbsorption`](classes/ScaleAbsorption.md) | Result of :func:`scale_absorption`. |
| [`results.ScoreAudit`](classes/ScoreAudit.md) | Calibration, recalibration and cost-based thresholds of a given score. |
| [`results.ScreenedPair`](classes/ScreenedPair.md) | One candidate interaction and the mean squared error it removed. |
| [`results.SelectionReport`](classes/SelectionReport.md) | Equivalence sets, substitution sets, and the deselected learners they explain. |
| [`results.ShrunkEffects`](classes/ShrunkEffects.md) | Shrunk effects, the probability of each being real, and the count. |
| [`results.SpecificationCurve`](classes/SpecificationCurve.md) | The candidate specifications of a search, scored on one fold partition. |
| [`results.SplitRefitResult`](classes/SplitRefitResult.md) | The output of :func:`split_refit`: the aggregate, and the per-repeat records. |
| [`results.StabSelResult`](classes/StabSelResult.md) | Stability-selection frequencies, selected learners, and error bound. |
| [`StageSpec`](classes/StageSpec.md) | Declarative specification of one boosting stage. |
| [`StagedBoostModel`](classes/StagedBoostModel.md) | Immutable multi-stage boosted model with exact fold-local OOF CV. |
| [`results.StoppingBudget`](classes/StoppingBudget.md) | How far a fitted model was boosted, in the same shape for every model. |
| [`StudentTLSS`](classes/StudentTLSS.md) | Student's t family: ``mu`` (identity link), ``sigma`` (log link, scale), |
| [`causal.SubgroupEffects`](classes/SubgroupEffects.md) | Per-subgroup effects, a heterogeneity test, and shrunk estimates. |
| [`results.SubstitutionSets`](classes/SubstitutionSets.md) | Substitute pairs and the groups they form, from a stability selection run. |
| [`results.Suggestion`](classes/Suggestion.md) | One change worth trying, and the evidence for it. |
| [`results.Summary`](classes/Summary.md) | A model summary that prints as text and displays as HTML. |
| [`results.SummaryTable`](classes/SummaryTable.md) | A titled table of rows, rendered as text or HTML. |
| [`results.SurvivalEvaluationResult`](classes/SurvivalEvaluationResult.md) | Fixed-horizon Brier score and time-dependent AUC of a CoxPH model. |
| [`results.TermReport`](classes/TermReport.md) | Held-out contribution and alternative-shape scores for each term. |
| [`causal.TransportResult`](classes/TransportResult.md) | The average of a fitted effect over a target population. |
| [`causal.TrapFinding`](classes/TrapFinding.md) | One design problem a causal claim would rest on. |
| [`causal.TrapReport`](classes/TrapReport.md) | Findings from checking a declared causal design against the supplied data. |
| [`Weibull`](classes/Weibull.md) | Weibull accelerated-failure-time model for right-censored data. |
| [`WeibullLSS`](classes/WeibullLSS.md) | Weibull AFT family. Takes a right-censored ``Surv(time, status)`` |
| [`ZINBLSS`](classes/ZINBLSS.md) | Zero-inflated negative-binomial (type I) family: ``mu`` (log link, mean), |
| [`ZIPoLSS`](classes/ZIPoLSS.md) | Zero-inflated Poisson family: ``mu`` (log link, Poisson mean), ``sigma`` |
| [`ZeroAdjustedGammaLSS`](classes/ZeroAdjustedGammaLSS.md) | Zero-adjusted Gamma: ``mu`` (log, mean of the positive part), ``sigma`` |
| [`ZeroAdjustedPoissonLSS`](classes/ZeroAdjustedPoissonLSS.md) | Zero-adjusted Poisson family: ``mu`` (log link, Poisson mean), ``sigma`` |
