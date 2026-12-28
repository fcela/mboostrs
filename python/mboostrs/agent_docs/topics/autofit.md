# Automatic model: autofit and the Kumo surrogate

`mb.autofit(data, "y")` builds an automatic baseline. It chooses a family
and a staged specification by cross-validation, fits the stages to the real
outcomes, and returns a model with `predict(newdata)`. Write and diagnose
your own specification first ("intelligent-use"), then use autofit to
challenge it, alongside other models such as CatBoost or Kumo itself: if autofit scores better on untouched rows, read its stages
to find the mechanism you missed, and test that in your own model.

Its search is limited. It considers smooth, monotone, linear and group-level
terms, pairs, one joint surface and a tree, with the families listed below.
It proposes no cycles and no slopes that vary across the `groups=` column,
and it cannot know that a response is censored, selected or mislabelled. Review every column's role
before the call: autofit uses the columns it is given, including leakage and
post-outcome columns, unless `candidates=` limits them.

## The surrogate argument decides who proposes the specification

- `surrogate="auto"` (the default): use Kumo specification discovery when
  the `onceover_kumo` add-on is installed, its model weights are already
  downloaded, and the table has at most 500 predictor columns; otherwise
  fit the pure-mboostrs route. `"auto"` never downloads weights and
  touches no network. A fallback emits a `RuntimeWarning` and records
  the reason in `model.surrogate_note`.
- `surrogate="kumo"`: require Kumo. It raises when `onceover_kumo` is not
  installed or the table has more than 500 predictors, and this explicit
  request downloads the model weights on first use. Use it when the
  Kumo route is the point of the run and a fallback would hide a setup
  failure.
- `surrogate="none"`: pure mboostrs, no network, the same model whatever
  else is installed. Pass it explicitly for a reproducible offline run.
- `surrogate=<KumoModel or DgpSpec>`: reuse an already-loaded Kumo model
  or a pre-computed specification.

Install the add-on with `pip install "onceover[kumo]"`; it is not a
dependency of mboostrs, and one `surrogate="kumo"` call fetches its
weights into the local cache for later `"auto"` calls. Because `"auto"`
falls back without raising,
always check what ran: `model.surrogate_used` is `"kumo"` or `"none"`,
and `model.summary()` prints the fallback reason when Kumo was not used.
Report `surrogate_used` with the result. A run that claims Kumo
distillation and shows `surrogate_used == "none"` did not use Kumo.

## What the stages are

Both routes build the same shape, `main -> pairs -> surface -> tree`, and
cross-validation gates each stage: a stage is kept only when it improves
held-out risk. On the Kumo route, the Kumo tabular model reads the table
and proposes the specification (which main effects, pairs and surface);
mboostrs then fits that short distributional model to the real outcomes.
That is the distillation: Kumo informs the specification, the reported
model is the mboostrs fit. On the `"none"` route, mboostrs proposes the
terms itself from screens and residual correlations. Either way,
`model.stage_names`, `model.active_stages`, `model.summary()` and
`model.summary_frame()` state which stages were kept, their stop counts
and their held-out risk. There is no coefficient table or closed-form
formula on the fitted object; read term contributions with `predict`
and the "reading-a-fit" topic, not from a coefficient list.

Pass `groups=` when evaluation must split by group and `time=` for
rolling-origin splits; check whether those columns also enter the
predictors. `family="auto"` chooses among Binomial, Gaussian, Poisson,
NBinomial, GammaReg and PropOdds on held-out rows, and warns when no
candidate fits the shape (excess zeros, heavy tails). PropOdds models a
rating of 3 to 10 whole numbers: `predict` returns the mean rating and
`predict(type="probability")` each level's probability. For successes out of
trials, pass the rate as the target and the trials as `weights`. Check the family it
chose against the response support. Distributional families
(`family="gaussianlss"`, `"lognormallss"`, and relatives) return a
double model for mean and spread; see "distributional-branch".
By default this route also fits the double model again in every outer fold, to
decide whether a joint refit predicts better. That comparison took most of the
6 to 9 minutes on tables of 3,300 to 6,000 rows. `joint_refit="none"` skips it;
`budget_seconds=` ends it when the time is spent and returns the double model;
`progress=print` reports each fold. `model.joint_refit["note"]` says what was
skipped.

## `cv_risk` is conditional, not an honest estimate

`model.cv_risk` is the cross-validated risk of the specification that
the search selected, and that specification was discovered using all
the labels. The number is therefore conditional on the discovered spec
and optimistic as an estimate of the search procedure: the rows behind
it also chose the stopping iterations, which stages to keep, and the
family and specification choices (`model.cv_risk_note` states exactly
what they chose, and `model.summary()` prints it). Treat `cv_risk` as
a selection diagnostic only. Never compare it against an honest CV
estimate or an untouched-holdout score, never use it to weight an
ensemble, and never report it as the headline generalization number.
An honest estimate of a searched spec requires nested CV, with the
whole search rerun inside each outer fold, or scoring on rows that
took no part in the search. The same caution applies to
`model.oof_predictions()` and `model.residuals(oof=True)`, which come from the
same selection rows. See "intelligent-use" for the candidate-set and
comparison discipline around this.

## When autofit is the wrong route

Autofit is predictive specification discovery. It states no estimand,
chooses no adjustment set, and instruments nothing. For a causal effect,
an instrument, a discontinuity, or any identification question, use the
causal routes ("causal", "causal-roles", "causal-instruments"): a
predictive specification that fits well can encode the exact identity or
feedback law that makes the causal quantity unidentified, and its
predictions do not answer the effect question. Autofit also does not
replace a supplied formula: when the analyst states the terms, fit them
with `gamboost`/`gam` and flag conflicts instead of searching past them.

## Example

```python
import numpy as np
import polars as pl
import mboostrs as mb

rng = np.random.default_rng(7)
x = rng.uniform(-2, 2, 400)
z = rng.normal(size=400)
data = pl.DataFrame({"x": x, "z": z,
                     "y": np.sin(x) + 0.5 * z + rng.normal(0, 0.3, 400)})
search, test = mb.holdout(data, fraction=0.2, seed=7)
# The default surrogate="auto" in real work; "none" here so the
# example runs offline with required dependencies.
model = mb.autofit(search, "y", surrogate="none", seed=7)
print(model.surrogate_used, model.stage_names)
print(model.summary())
prediction = model.predict(newdata=test)
assert prediction.shape == (test.height,)
assert np.isfinite(prediction).all()
```
