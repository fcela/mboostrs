# Finding, ranking and scoring candidate specifications

## Find what is missing: `scan_residuals`

The scan takes a fitted `mb.gam`, `gamboost` or `glmboost` model, or the
residuals of any model as an array, and the rows it was fitted on. It tests:

- each column as a line, a step and a curve, with the weekday of a date;
- each pair of columns beyond their separate effects;
- slopes of a numeric column that depend on two factors at once, such as a
  temperature effect found only in parks at weekends;
- with `groups=` and `time=`: values 1 to `max_lag` (7) steps earlier, up to
  `max_event_lag` (30) for a column that marks rare events, and their mean or
  maximum over 3 and 7 steps; levels and slopes that differ between groups;
  shifts of single groups, lasting or temporary, with the dates;
- columns that the size of the residuals depends on.

The strongest finding is removed from the residuals before the next round.
A column that only stood in for it is then listed under it ("no longer needed
after this") and is not a finding of its own.

```python
import numpy as np
import polars as pl
import mboostrs as mb

rng = np.random.default_rng(1)
d = pl.DataFrame({"shop": np.repeat([f"s{k:02d}" for k in range(20)], 150),
                  "day": list(range(150)) * 20,
                  "staff": rng.normal(size=3000), "stock": rng.normal(size=3000),
                  "rain": rng.normal(size=3000)})
moved = (d["shop"] == "s07").to_numpy() & (d["day"] >= 90).to_numpy()
d = d.with_columns(sales=0.3 * d["rain"] + 0.3 * d["staff"] * d["stock"]
                   - 0.8 * moved + rng.normal(0, 0.4, 3000))

fit = mb.gam("sales ~ bols(rain)", d)
found = mb.scan_residuals(fit, d, groups="shop", time="day")
print(found)  # each finding in words, with its gain and its term
assert {row.kind for row in found} == {"pair", "group shift"}

data = found.add_columns(d)  # makes the columns that the terms name
print(mb.compare_specifications(found.specifications(cumulative=True), data, "sales",
                                folds=5, estimator="reml"))
```

A finding is a lead. Name the mechanism behind it, test it with
`compare_specifications`, and confirm it on reserved rows. A shift date or a
threshold was chosen on these rows, so its gain here is optimistic. For new
rows, call `add_columns` on the history and the new rows together: earlier
values are looked up in it. "No structure found" covers only the candidates
tested. The lines that begin "Not tested" name what was left out, such as
longer delays: raise `max_lag` where a mechanism could act later.

Pairs are tested on a grid of six by six bins. An effect confined to a small
corner, such as young drivers in powerful cars when they are 4% of the rows, is
usually too weak on held-out rows to be reported. Where the subject suggests
such a group, make a column for it and compare the specifications with and
without it.

`compare_specifications` costs one fit per candidate and fold. For many
candidates, compare boosted fits first and refit the few finalists by REML.

## Step 6 — Ranked changes: `suggest_specifications`

What it does: turns a `term_report` (plus the step 5 screen output via
`screend=`) into ranked candidate specifications. Removals are suggested for
terms that earn nothing or less than `noise` (default 2) SE above zero;
shape changes for gains beyond noise; interactions for screen-positive
pairs, typed by the columns (`pair_term_for`: a tensor surface for two
continuous columns, a smooth switched by a two-valued column, a random slope
for a group column — pass `data=` so a string column is typed as labels
rather than gridded as numbers).

What the output looks like: `Suggestion` rows — `action` (`drop`, `refit`,
`add`, `model`), the term, the `reason` in words, the ready-made
`specification` string, and `basis`: `"measured"` (refit evidence from step 5)
or `"detected"` (structure evidence — a screen hit, a spread pattern — that
no particular term has been measured to deliver). Measured sorts first, on
purpose: a detected signal is weaker evidence whatever its magnitude.

What you decide: which candidates are worth one comparison each. Two
warnings travel with the list and you must carry them forward: gains are
measured one change at a time and do not add up; and `detected` is a
hypothesis, not a result. Suggestions to remove several idle terms are
offered together as one candidate because correlated terms can each look
replaceable and still be needed jointly — score that as one change, never as
n separate drops. A group term that step 5 could not measure is never
suggested for removal here.

## Step 7 — Score the candidates: `compare_specifications`

What it does: the loop's closing step. Scores several right-hand sides on one
shared fold partition, so the numbers are comparable to each other and to
the specification they came from. `term_report` said what is worth changing;
`suggest_specifications` ordered the candidates; neither fitted the changed
model. This does.

What the output looks like: one row per specification — the `rhs` itself,
its out-of-fold `risk`, the `change` from the reference (the first entry)
with `change se`, the paired fold standard error of that change. With
`include_evaluations=True`, rows carry their fold evaluations and can be
passed back via `history=` so a later comparison reports the whole search
(`search optimism` — how much the winning score is flattered by being the
best of the compared set — and `search candidates` / `search fits` counts).

The adoption rule: a candidate that lowers risk by more than **two `change
se`** is better on these folds; inside two SE the candidates are tied and you
keep the simpler or more interpretable one — say "tied" in the report, do not
pick the numerically first. Know what the SE understates: fold training sets
overlap, so even one partition's `change se` runs small — calibration
measured by nested-CV simulation says read it as about 15% too small at
n≈200, with the two-SE rule flagging pure-noise candidates 6.3% of the time
(grouped and rolling schemes are not covered by that check). Two SE is a screen for
"worth believing", not a proof.

What it accepts: a candidate is a right-hand side or a function. Right-hand
sides are boosted by default; `estimator="reml"`, or a mapping such as
`{"name": "reml"}`, fits them with `mb.gam` or `mb.gamlss`. A function
of `(train, new)` fits any model on `train` and returns one response-scale
prediction per row of `new`: the mean, or a probability for a binomial family.
Under the family score a function works with Gaussian, Binomial and Poisson;
for other families use `score="mse"` or `score="pinball"`. `folds` may be a
count, an mboostrs scheme, or the list of `(train, test)` index
pairs a scikit-learn splitter yields.
`family` may be a name such as `"poisson"`. The result prints as a short table;
each row is a dict with the full record.

Branches: `mstop="cv"` tunes each candidate's step count inside every outer
fold — the right choice when candidates differ in how fast they learn, and
the cost is that rows then compare *tuning procedures*. A fixed `mstop`
compares specifications at one depth. `fit_budget=` refuses before any work
when the comparison would exceed a fit budget you name. For grouped data,
pass the grouped scheme and decide `unseen_levels=` (see the pitfalls topic). With a
distributional family, a candidate may be a mapping — `{"mu": "...",
"sigma": "..."}` — so constant-scale and varying-scale models compare
directly under the family's joint proper score.

Adopt at most a few changes per round (they interact), refit, and loop back
to step 5: re-screen the new residuals, re-report terms. Stop when no
screen-positive lead is left uncompared and no suggestion clears two SE —
not when the list happens to be empty once.
