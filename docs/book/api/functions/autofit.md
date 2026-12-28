# `autofit`

Defined in `mboostrs.staged`; exported as `mboostrs.autofit`.


*Function*

```python
autofit(
    data: Any,
    target: str,
    family: str | typing.Any = 'auto',
    surrogate: str | typing.Any = 'auto',
    folds: int | mboostrs.folds.FoldScheme = 5,
    groups: str | collections.abc.Sequence[str] | None = None,
    time: str | None = None,
    seed: int = 0,
    radial_kernel: str = 'matern32',
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_pairs: int = 6,
    max_mstop: int = 4000,
    nu: float = 0.1,
    gate: str | float | None = 'cv',
    retain_fold_models: bool = False,
    copula: bool = False,
    weights: Any = None,
    joint_refit: Optional[Literal['none', 'reml', 'boosting']] = None,
    candidates=None,
    mandatory_terms=(),
    heredity='none',
    forbidden_pairs=(),
    budget_seconds: float | None = None,
    progress: collections.abc.Callable[[dict], None] | None = None
) -> mboostrs.staged.StagedBoostModel | mboostrs.double_model.DoubleModel
```

Discover and fit a CV-gated staged model or a distributional double model.

Integrates grouped cross-validation (`groups=` with `brandom` random
intercepts), rolling-origin temporal validation (`time=`), statistical
family selection (`family="auto"` choosing among `Binomial`, `Gaussian`,
`Poisson`, `NBinomial`, `GammaReg`, and `PropOdds` on held-out rows),
optional retained fold models (`retain_fold_models=True` for jackknife
epistemic uncertainty on full staged fits including residual trees), and
optional rank-Gaussian target warping (`copula=True`, deprecated in
favor of the distributional search below).

With `family="auto"`, a proportion in [0, 1] is offered a `Binomial`
mean model and non-negative amounts with exact zeros a `Poisson` one, so
predictions stay inside the bounds of the response; each is kept when its
held-out squared error is no worse than Gaussian's. For successes out of a
number of trials, pass the rate as `target` and the trials as `weights`.
`autofit` warns when counts look zero-inflated, and names the family that
models them.

A target of 3 to 10 consecutive whole numbers, such as a 1 to 5 rating, is
also offered `PropOdds`, which treats the values as ordered levels. It is
chosen when it lowers the held-out CRPS of the best other family by at least
2%. `predict` then still returns the mean rating, and
`predict(..., type="probability")` the probability of each level. For
ordered labels, pass `family=PropOdds(levels=[...])` with the lowest
first, or `family="propodds"` for an Enum column.

Supports both surrogate-guided specification discovery (e.g. `onceover_kumo`)
and a pure-`mboostrs` CPU fallback:

- `surrogate="auto"` *(default)*: uses `onceover_kumo` specification
  discovery when the add-on is installed, its model weights are already
  downloaded, and the table is eligible ($p \le 500$). Otherwise it
  falls back to the pure-`mboostrs` pipeline below, with a
  `RuntimeWarning` and the reason recorded in
  `model.surrogate_note`; `model.surrogate_used` states which route
  ran. `"auto"` never downloads weights and touches no network.
- `surrogate="none"`: pure-`mboostrs` 4-stage pipeline
  (auto-typed 1D main effects, empirical Stage-1 ARD weights,
  OOF-residual screened pairs, ARD Matérn-3/2 `brad`, and CV-gated
  residual `btree`). The same call gives the same model whatever else
  is installed, and touches no network.
- `surrogate="kumo"`: requires `onceover_kumo` and runs
  `discover_dgp_spec` to construct `main -> pairs -> surface -> tree`.
  This explicit request downloads the model weights on first use.
- `surrogate=<KumoModel or DgpSpec>`: reuses an already-loaded Kumo model
  or pre-computed DGP specification directly.

`family=GaussianLSS()` or `GammaLSS()` (or `"gaussianlss"`,
`"gammalss"`) fits the mean and the spread and returns a
`mboostrs.double_model.DoubleModel`. The mean is an `autofit`
with `Gaussian` or `GammaReg`. The spread is an `autofit` with
`GammaReg` on the mean's out-of-fold squared residuals (Gaussian) or
unit deviances (Gamma). Each weighted mean refit replays the stages
kept by the initial mean search. The spread search runs again until
both select the same terms twice in a row or three spread searches
have run. The spread search uses the same stage controls and learns
from rows with out-of-fold predictions. The surrogate guides the mean
search. A Kumo predictor can also supply the spread targets. It predicts
quantiles in five folds, with each assessment fold excluded from the
context. If the bands pass the coverage check, a Gamma regression fits
their squared widths on the relevant scale.

For positive responses, `family="lognormallss"` fits both models on
the log scale. `StudentTLSS()` profiles a constant degrees of freedom
and `NBinomialLSS()` models the spread of counts. `family="auto_lss"`
compares candidates by held-out log-likelihood on the original response
scale. When the shortlist mixes count and continuous distributions, it
compares them by CRPS. Heavy tails in calibrated Kumo quantiles or
standardized residuals add the Student-t candidate.

A distributional fit defaults to `joint_refit="reml"`. If a term
cannot be fitted by REML, the joint fit uses boosting. Select boosting
directly with `joint_refit="boosting"`. Cross-validation fits both
procedures within each training fold and keeps the joint fit only if
its held-out negative log-likelihood is lower. Set `joint_refit="none"`
to use the double model directly.

`weights=` takes one non-negative weight per row of `data`. Every fit
uses them: the family probes, every stage, and each fold's fit, as
`staged(weights=...)` does. Held-out scores (the family comparison and
the stage gates) are weighted means, and the residual screens that propose
pairs and the radial surface's ARD weights use weighted correlations. Two
steps cannot take weights and read only the rows with a positive weight:
the interaction radar and, on the Kumo route, `discover_dgp_spec`. A row
with weight zero takes no part in the fit. `refit` on new rows needs
weights for those rows (or `weights=None`). `copula=True` is refused
with weights, because its warp ranks the rows without them. Sampling
weights make the fit describe the population, but the fit's intervals
still treat rows as sampled one by one; for a survey with strata and
clusters, take design-based standard errors from `survey_mean`
and `survey_regression`.

`candidates` limits the predictor columns and `mandatory_terms` retains
specified main effects. `forbidden_pairs` excludes joint terms over named
pairs. `heredity="strong"` requires main effects for all columns in an
interaction, and `"weak"` requires one. Give each rule as a mapping
keyed by `"mu"` and `"sigma"` to constrain distributional searches.

Missing predictor values are imputed (`na_action="impute"` in the
stages): a column missing in training is filled at its training median
with a missing-value indicator term. A column that was complete in
training carries the median fill alone, so predicting rows in which it
is missing -- deployment missingness the fit never saw -- fills those
rows at the training median and emits a `MissingnessWarning` naming
the column and the missing fraction. That fill does not use a proxy
column for the missing values; fill them yourself before predicting, or
refit on data in which the column is sometimes missing.

The returned model's `cv_risk` is conditional on the specification the
search discovered using all labels, so it is optimistic as an estimate of
predictive performance; `autofit` warns about this on every call and
records the caveat in `model.cv_risk_note`. Do not compare `cv_risk`
against honest cross-validation or use it to weight an ensemble: use
nested cross-validation (rerun the whole `autofit` search inside each
outer fold) or an untouched holdout for an honest estimate.

`budget_seconds` bounds the optional stages, cooperatively: it is
checked between stages, never inside one, and the main stage and the
family-selection probes always run, as `discover` always fits its
final model. An optional stage (pairs, surface, tree) that would start
after the budget is spent is recorded in `model.stages` with status
`"skipped"` and the budget in its note, a `RuntimeWarning` names
what was skipped, `model.budget_note` records it, and the model fitted
so far is returned as the partial result. It is not a hard timeout: a
stage already running, the main stage, family selection and surrogate
specification discovery are not interrupted, so a wide table's main
stage can still take longer than the budget. `None` (the default)
runs every stage. `progress` is a callable receiving one dict per
event -- `{"stage", "status", "elapsed_seconds", "budget_seconds"}`,
with `n` and `p` on the setup event and `seconds`/`cv_risk` on a
finished stage -- so a long fit can log which stage is consuming the
time instead of running silent. With a distributional (LSS) family the
optional step is the comparison with a joint refit, which fits the whole
double model again in every outer fold. Under a budget, the double model for a
named family is fitted first; the budget is checked before each fold, and when
it is spent the double model is returned and `model.joint_refit["note"]`
says how many folds had run. `joint_refit="none"` skips the comparison
altogether. The family comparison of `family="auto_lss"` always runs.

Each stage picks its number of steps by predicting its held-out folds at a
grid of steps, all in one pass. Setting the environment variable
`MBOOSTRS_SLOW_STAGE_SCORING=1` predicts them one step at a time instead,
which is slower and gives the same result up to rounding; it is there to
check that.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`
- `ValueError`
- `ImportError`

Source: [`python/mboostrs/staged.py` lines 4943-5386](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L4943-L5386)
