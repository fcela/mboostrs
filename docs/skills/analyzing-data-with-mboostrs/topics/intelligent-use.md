# The modelling loop: hypothesize, fit, diagnose, revise

Write down how you think the data arose, fit the simplest model that says so,
look at what it gets wrong, change one thing, and test the change. The specification is your argument
about the data; mboostrs fits it and measures it. `autofit` runs a fixed
search over a limited set of terms and families. It knows nothing about what
the columns mean, so use it as a comparison, never `autofit` alone.

Use anything at your disposal: CatBoost or another boosted tree model, Kumo,
Gaussian processes, scikit-learn, statsmodels, plots, or code you write
yourself. A flexible model can show how much there is to explain, and can
suggest what to put in your formula.

## 1. Declare the estimand

Start from the reader's question ("answering-a-question"). State the response and its support, the quantity to predict (mean, quantile,
probability, whole distribution), and the deployment unit: new rows, new
groups, or future times. Reserve test rows by that unit. A causal question starts at "causal" instead.

## 2. Explore before fitting, then hypothesize the data generating process

Plot the response against columns whose meaning suggests an effect. Then list
mechanisms, each with the term that expresses it.

| Mechanism you suspect | Term or family |
|---|---|
| Effect that bends or saturates | `bbs(x)`; `bmono(x, constraint='increasing')` when theory gives the direction |
| Effect of `x` depends on `z` | a product column, or `bbs(x) %X% bbs(z)` |
| Effect differs by category | `bbs(x) + bbs(x, by=g, df=6)` |
| Groups differ in level, or in slope | `brandom(g)`; add `brandom(g, by=x)` |
| Daily, weekly or yearly cycle | `bbs(hour, cyclic=True, boundary_knots=(0, 24))` when boosted; sine and cosine columns |
| Neighbouring regions are alike | `mb.Bmrf('region', K)`, boosted |
| Carry-over from earlier periods | lagged covariates known at prediction time |
| Threshold or regime | a step or hinge column; `btree(x)` |
| Counts, amounts, proportions, many zeros | a family with that support ("distributional-branch") |
| Spread changes with `x` | a formula for sigma in `gamlss` or `gamboostLSS` |

Censoring, selection and measurement error are part of the process too. If no
family represents yours, say so and write the likelihood yourself.

## 3. Fit the simplest version

Put the mechanisms you are confident in into version 1 and hold back the
rest. `mb.gam` fits a fixed formula by REML: about a second for a few thousand rows, longer with many groups or surfaces.
`mb.tune_mstop` tunes a boosted one. Also fit a plain baseline, such as the
mean or a linear model, so that each gain has a reference.

## 4. Diagnose

After each fit, scan its residuals. One call tests every column, every pair,
earlier values, slopes that differ by group and lasting shifts of single
groups on held-out rows, and gives a term for each finding
("specification-search"):
`mb.scan_residuals(fit, data, groups="shop", time="date", exclude=["refunds"])`.
List columns recorded after the outcome in `exclude=`. Without repeated groups
or an order in time, leave those arguments out.
Then look at what the scan does not cover:

| Look at | A pattern suggests |
|---|---|
| `mb.time_residual_check(model, time)` | a cycle, trend or dependence; read the lag |
| `mb.heteroscedasticity`, and interval coverage by subgroup | spread that needs its own formula |
| Predicted against observed, by band and by subgroup | the wrong family or link; poor calibration |

`mb.reference_gap` compares the formula with a boosted tree. A material gap
means structure is missing; a small one does not prove the formula complete.

## 5. Revise one thing and test it

Name the mechanism the pattern suggests, and predict what should improve.
Change that one thing, then score old and new on the same folds with
`mb.compare_specifications`. Split the folds by the deployment unit. Keep the
change if risk falls by more than two `change se` (change-SE, the paired
standard error across folds); otherwise keep the simpler version. Then return
to step 4 with the new residuals.

Keep a log: version, hypothesis, evidence, change in risk and its SE,
decision. Log rejected ideas too.

```python
import numpy as np
import polars as pl
import mboostrs as mb

rng = np.random.default_rng(3)
day = np.arange(420.0)
price = rng.uniform(1, 3, day.size)
sales = (20 + 0.01 * day - 2 * price + 1.5 * np.sin(2 * np.pi * day / 7)
         + rng.normal(0, 1, day.size))
data = pl.DataFrame({"day": day, "price": price, "sales": sales})
search, test = data[:336], data[336:]  # deployment is future days

# Version 1. Hypothesis: a trend and a price effect.
v1 = "bols(day) + bbs(price, df=4)"
fit = mb.tune_mstop(f"sales ~ {v1}", search, family=mb.Gaussian(), seed=1).model
check = mb.time_residual_check(fit, "day", permutations=199, draws=50, seed=1)
lag = int(np.argmax(check.evidence["autocorrelation"])) + 1
print(check.flagged, lag)  # flagged, strongest at lag 7
assert check.flagged and lag == 7

# Version 2. Lag 7 in daily data: customers follow a weekly cycle.
angle = 2 * np.pi * pl.col("day") / 7
search = search.with_columns(sin7=angle.sin(), cos7=angle.cos())
v2 = v1 + " + bols(sin7) + bols(cos7)"
rows = mb.compare_specifications(
    {"v1": v1, "v2": v2}, search, "sales", mstop=300,
    folds=mb.rolling_folds(search.height, B=5), extrapolation="allow")
change, se = rows[1]["change"], rows[1]["change se"]
print(round(change, 2), round(se, 2))
assert change < -2 * se  # keep version 2

fit = mb.tune_mstop(f"sales ~ {v2}", search, family=mb.Gaussian(), seed=1).model
check = mb.time_residual_check(fit, "day", permutations=199, draws=50, seed=1)
assert not check.flagged  # the pattern is gone; look for the next one
```

## 6. Learn from other models

Compare a candidate set on the same folds: your current version, the plain
baseline, and one or more flexible models.
`mb.compare_specifications` scores them all in one call. A candidate is a
formula (boosted, or fitted by `mb.gam` with `estimator="reml"`) or any
function of `(train, new)` that returns one prediction per row of `new`:

```python
import numpy as np
import polars as pl
import mboostrs as mb
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(5)
x = rng.uniform(-2, 2, (400, 2))
data = pl.DataFrame({"a": x[:, 0], "b": x[:, 1],
                     "y": np.sin(2 * x[:, 0]) + 0.5 * x[:, 1] + rng.normal(0, 0.5, 400)})

def trees(train, new):  # any library, or code of your own
    fit = GradientBoostingRegressor(random_state=0).fit(train[["a", "b"]].to_numpy(), train["y"])
    return fit.predict(new[["a", "b"]].to_numpy())

rows = mb.compare_specifications(
    {"mean": "1", "lines": "bols(a) + bols(b)", "smooth": "bbs(a) + bols(b)", "trees": trees},
    data, "y", folds=5, estimator="reml", extrapolation="allow")
print(rows)  # one line per candidate: risk, change from the first, its SE
assert min(rows, key=lambda r: r["out-of-fold risk"])["specification"] == "smooth"
```

| Model | What it can show you |
|---|---|
| CatBoost, LightGBM, XGBoost | the error a flexible model reaches; SHAP values, partial dependence and interaction strengths suggest shapes and pairs |
| Kumo, from `onceover[kumo]` | `KumoModel.predict` gives a benchmark with quantiles; `discover_dgp_spec` proposes a specification: a starting version to scan and test; `anomalies` ranks unusual rows |
| `mb.autofit(data, "y", surrogate="kumo")` | a staged mboostrs model fitted to Kumo's proposal; `surrogate="none"` uses mboostrs screens instead |

If another model scores better, find where: compare the two models' errors by
column, subgroup and time. Name a mechanism that explains the
difference and test it next. If the gap remains, report it.
When only prediction matters, the other model or an ensemble may be the answer.

Every search flatters its own score. `cv_risk` is conditional on a
specification discovered using all labels and is optimistic. Never compare
it with honest CV or use it to weight an ensemble. Score the search with
nested CV or on the reserved rows, once, at the end. Ensemble weights come
from out-of-fold predictions on shared folds.

## 7. Stop, check deployment, report

Stop when no diagnostic suggests a mechanism you can name and no revision
clears the two-SE rule, or when the time budget is spent. Then predict rows
like those in deployment, including missing values and unseen groups. Check
calibration by subgroup. Report the final formula, what each term says about
the process, the log, the held-out score, and the patterns left unexplained.
For a person's report, follow "writing-the-report".

## Anti-patterns

- Calling `autofit` once and reporting its output as the final model.
- Adding terms because a scan listed them, with no mechanism in mind.
- Changing several things at once, so no change can be credited.
- Reading "nothing flagged" as proof that the model is right.
- Returning to the test rows to choose between versions.
