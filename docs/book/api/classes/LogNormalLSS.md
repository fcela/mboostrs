# `LogNormalLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.LogNormalLSS`.


*Class*

```python
LogNormalLSS(stabilization: str = 'L2')
```

Log-normal distribution for a positive, right-skewed response.

`log(y)` is normal with mean `mu` (identity link) and standard
deviation `sigma` (log link), each with its own additive model. Use it
when the spread of `y` grows with its level, or when the spread itself
depends on predictors. Quantiles follow from both parameters:
`model.centiles(probs=[0.9], newdata=rows)` gives the conditional 90th
percentile, `exp(mu + 1.2816 * sigma)`. The risk is the negative
log-likelihood of `y` on its own scale, comparable with the other
`realplus` families. `mb.autofit(data, "y", family="lognormallss")`
searches for both models (its `quantile(rows, 0.9)` gives the same
percentile). To fit stated models, pass this family to `gamboostLSS`:
`mb.gamboostLSS(formulas, data=train, families=mb.LogNormalLSS())`
with `formulas = {"mu": "y ~ bbs(x)", "sigma": "y ~ bbs(u)"}`.

The same family fits a right-censored `Surv(time, status)` response as
a log-normal accelerated-failure-time model, matching R
`gamboostLSS::LogNormalLSS()`. A plain positive response is the case
with every status 1.

Source: [`python/mboostrs/gamlss.py` lines 3068-3107](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L3068-L3107)

## Members

| Member | Kind | Summary |
|---|---|---|
| `mean` | Method | Mean of an uncensored response ``exp(mu + sigma**2 / 2)``. |

(lognormallss-mean)=
## `LogNormalLSS.mean`

*Method* of `LogNormalLSS`

```python
LogNormalLSS.mean(params) -> ndarray
```

Mean of an uncensored response `exp(mu + sigma**2 / 2)`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 3091-3097](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L3091-L3097)
