# `scan_residuals`

Defined in `mboostrs.residual_scan`; exported as `mboostrs.scan_residuals`.


*Function*

```python
scan_residuals(
    model,
    data,
    response=None,
    groups=None,
    time=None,
    exclude=(),
    max_lag=7,
    threshold=3.5,
    max_findings=12,
    seed=0,
    max_event_lag=30
) -> ResidualScan
```

Scan the residuals of a fitted model for structure it leaves out.

The scan tests, on the residuals:

* every column, as a line, a single step and a curve, including columns
  the model does not use and, for a date, the weekday and the date itself;
* every pair of columns, against the additive model of the two, so a pair
  is found when neither column matters on its own;
* a numeric column's slope by the combinations of two factors, so a slope
  that applies only in one class on one kind of day is found;
* with `groups` and `time`, the values of each column 1 to `max_lag`
  steps earlier in the same group (1 to `max_event_lag` for a column that
  marks events), and their maximum or mean over 3 and 7 steps;
* with `groups`, levels and slopes that differ between groups;
* with `groups` and `time`, a shift in the level of single groups,
  lasting or for a limited time, with its dates and the groups that share
  it.

The printed result says which delays and combinations were not tested.

Each candidate is fitted on four fifths of the rows and scored on the rest.
Rows are held out in stretches of time when `time` is given, and whole
groups are held out for a column that is constant within groups. The
strongest candidate is then removed from the residuals and everything is
tested again, until no candidate reaches `threshold` standard errors.
Candidates that lose their gain when a finding is removed are listed with
it: they stood in for it.

The scan also reports columns that the size of the residuals depends on,
measured by their absolute value (of the deviance residuals for a gamma
model). The strongest is divided out before the
next is searched for, so a column that only follows another is not listed.
The last result is the correlation of what is left with the previous step of
its group.

**Parameters**

- `model` (fitted model or array): A model from `mb.gam`, `gamboost` or `glmboost`, or the residuals of
  any model, one per row of `data`. Residuals from held-out rows
  (out-of-fold predictions) suit a flexible model best.
- `data` (DataFrame): The rows the residuals belong to, including columns the model does not
  use.
- `response` (str, optional): The outcome column, left out of the scan. Read from a formula model.
- `groups` (str, optional): The column that names the unit observed repeatedly, such as a shop.
- `time` (str, optional): A date, datetime or numeric column that orders the rows. One step is
  its most common spacing.
- `exclude` (sequence of str): Columns to leave out, such as those recorded after the outcome.
- `max_lag` (int, default 7): Largest number of steps back; 0 tests no earlier values.
- `max_event_lag` (int, default 30): The same for a column that marks events: one that holds a single value
  in three quarters of the rows or more, such as a mailing that goes out
  now and then. Effects of events are often delayed by weeks.
- `threshold` (float, default 3.5): Standard errors a gain must reach.
  A group shift and a slope by two factors need one less, because their
  `z` already allows for everything that was tried.
- `max_findings` (int, default 12): Largest number of findings.
- `seed` (int, default 0): Seed of the held-out blocks of rows and groups.

**Returns**

ResidualScan
    A list of `ResidualFinding`. Printing it gives the report;
    `specifications()` and `add_columns(data)` prepare the findings
    for `compare_specifications`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

**Examples**

```python
>>> fit = mb.gam("sales ~ bbs(ads) + brandom(shop)", d)
>>> found = mb.scan_residuals(fit, d, groups="shop", time="date")
>>> print(found)
>>> mb.compare_specifications(found.specifications(), found.add_columns(d), "sales",
...                           estimator="reml", folds=folds)
```

Source: [`python/mboostrs/residual_scan.py` lines 305-442](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/residual_scan.py#L305-L442)
