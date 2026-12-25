# Compare factors on equal terms

Readers rank the numbers they are given. A list with "+6 for group A" above
"+2 for each extra unit of B" tells them that A matters three times as much,
although nobody compared the two on the same terms.

## A coefficient per unit is not the size of a factor

A yes/no factor has one step. A measured factor has as many steps as its
range, and its coefficient depends on the unit chosen: 2 per unit is 20
across a range of ten. Put factors side by side only as contrasts between
situations that people are really in:

- a yes/no factor: with against without;
- a measured factor: a low and a high value that both occur, such as the 10th
  and 90th percentile, or a band with a name ("none" and "15 or more a week").

State both ends of the contrast in the text and in the chart label. Show the
curve or the bands too: a straight line can hide that nothing happens until a
threshold and much happens after it.

```python
import numpy as np
import polars as pl
import mboostrs as mb

rng = np.random.default_rng(4)
n = 3000
data = pl.DataFrame({
    "age": rng.uniform(20, 80, n),
    "group": rng.choice(["a", "b"], n, p=[0.85, 0.15]),
    "units": rng.exponential(4.0, n).round()})
data = data.with_columns(
    y=100 + 0.3 * pl.col("age") + 6 * (pl.col("group") == "b")
    + 0.4 * pl.col("units") + pl.Series(rng.normal(0, 10, n)))
fit = mb.gam("y ~ bbs(age) + bols(group) + bbs(units)", data)

def average(**setting):
    """Mean prediction with the named columns set to one value for everyone."""
    rows = data.with_columns(**{k: pl.lit(v, dtype=data[k].dtype) for k, v in setting.items()})
    return float(np.mean(fit.predict(rows, type="response")))

low, high = 0.0, data["units"].quantile(0.95)
contrasts = {
    "group b against a": average(group="b") - average(group="a"),
    "one more unit": average(units=1.0) - average(units=0.0),
    f"{high:.0f} units against none": average(units=high) - average(units=low)}
for name, size in contrasts.items():
    print(f"{name}: {size:+.1f}")
# The group gap is many times "one more unit" and close to the heavy-use contrast.
assert contrasts["group b against a"] > 5 * contrasts["one more unit"]
assert contrasts[f"{high:.0f} units against none"] > 3
```

Ranges matter in the comparison. When two intervals overlap widely, say that
the data do not rank the two factors. To claim that one is larger, estimate the
difference between them with its own interval.

## Three meanings of "matters more"

| Question | Quantity |
|---|---|
| How different are two people who differ in this? | the contrast above |
| How much of the total problem goes with it? | the contrast together with how many people have it |
| What would change if someone acted? | an effect, which needs a causal design ("causal") |

A large contrast in a small group can account for few cases, and a small one
in a large group for many. Give the share of people beside each contrast.

## What a group label stands for

Race, sex, region, school or branch are labels. The gap between groups shows
where a difference is. The reasons lie in things the label goes with:
exposure, income, access, treatment, history. Such a gap and the effect of a
behaviour are different kinds of quantity, so report them in separate lists.

- Say who is compared with whom, and who made the classification.
- Show the raw gap, then the gap after each block of adjustments, and say what
  each block could explain. If it stays, say which likely reasons were not
  measured.
- Avoid "risk factor" for a label unless you explain the term. Readers take it
  to mean a cause located in the people themselves.
- Give the spread within each group. Groups with different averages usually
  overlap a great deal.

## Factors measured with error

A factor recalled or self-reported with random error usually shows a weaker
link than it has, and one that people under-report can shift in either
direction. A precisely recorded label beside a badly measured behaviour will
look more important for that reason alone. Give the measurement of each
factor in the comparison, and see "measurement-error" when repeated
measurements exist.

## Outcomes changed by treatment

When some rows are treated for the outcome itself (a drug that lowers it, a
price already discounted), the measured value mixes the factor and the
treatment. Report the comparison as measured, among the untreated, and with
the treatment allowed for, and tell the reader what each version assumes. If
the size changes, that is part of the finding.
