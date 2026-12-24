# `gam`

Defined in `mboostrs.direct_gam`; exported as `mboostrs.gam`.


*Function*

```python
gam(
    formula,
    data,
    family='gaussian',
    weights=None,
    offset=None,
    na_action='error',
    method='REML',
    factor_ridge=False,
    env=None
)
```

Fit a penalized GAM by REML from a formula, with no boosting.

Workflow, pitfalls and worked analyses: `mboostrs.agent.agent_guide()`, or
`python -m mboostrs guide index` from a shell. After a fit, run
`mboostrs.reference_gap` to measure what a flexible model still gains.

Every term of the formula is in the fit, and each term's smoothing
parameter is chosen by REML: the criterion of mgcv's
`gam(method="REML")` (Wood 2011), maximized by Newton's method in the
Rust core. The terms are built as `gam_refit` builds them, so the
fit uses the same designs and penalties as a refit of a boosted model whose
selected terms are the same.

**Parameters**

- `formula` (str): `"y ~ terms"` (or `"Surv(time, status) ~ terms"` for `CoxPH`).
  Supported terms: `bbs(x, ...)`, a P-spline smooth (a bare numeric name
  means `bbs(name)`, unless the column has at most two distinct values,
  such as a 0/1 indicator, which means `bols(name)`); `bols(x)`, a
  linear term (a bare categorical name means `bols(name)`, an
  unpenalized factor with one coefficient per level after the first); `brandom(g)`, a penalized random effect;
  `bspatial(x, y)`, a smooth surface; `brad(...)`, a low-rank radial
  GP basis; `bmrf(region, K=K)`, a Markov random field penalty resolved
  from `env`; and `a %X% b`, a tensor product of two smooths. A
  numeric `by=` column makes a varying coefficient. `log(x)`,
  `sqrt(x)` and arithmetic such as `I(x**2)` may be written inside
  `bols` and `bbs`, and `bols(a:b)` is the product of two numeric
  columns; new rows need only the original columns. `df=` and
  `lambda=` have no effect here, because REML estimates the smoothness,
  and a warning names the terms that carry them; `knots=` bounds it.
- `data` (polars DataFrame, pandas DataFrame or dict of columns)
- `family` ({"gaussian", "binomial", "poisson", "gamma", "nbinomial", "coxph"} or a family object): `mb.Gaussian()`, `mb.Binomial()`, `mb.Poisson()`,
  `mb.GammaReg()`, `mb.NBinomial()` (REML-estimated dispersion
  `theta`), or `mb.CoxPH()` (with `Surv(time, status)` response).
  The link is the canonical one: identity, logit, log, log, log, and log
  hazard ratio.
- `weights` (array, optional): Prior weights, one per row.
- `offset` (array or str, optional): A per-row offset on the link scale, such as log exposure, or the name
  of a numeric column that holds it. It is added to the linear predictor
  and not estimated.
- `na_action` ({"error", "omit", "impute"}): `"error"` refuses a formula column with a missing value. `"omit"`
  drops the rows that have one. `"impute"` fills a numeric column with
  its training median and adds an indicator term for the rows that were
  missing; the fill is replayed on new rows by `GamRefit.predict`.
- `method` ({"REML"}): Only REML is available.
- `factor_ridge` (bool, default False): Put a REML-estimated identity ridge penalty on categorical `bols`
  level indicators (shrinking level effects toward the reference level).
- `env` (dict, optional): Symbol mapping for formula learner arguments such as `K` in
  `bmrf(region, K=K_mat)`.

**Returns**

GamRefit
    With `predict` (`interval=True` and `extrapolation=`),
    `predict_uncertainty`, `predict_cov`, `effects`, `contrast`,
    `coef`, `vcov`, `summary`, and the per-term `edf` and
    `smoothing`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `NotImplementedError`

**Notes**

The intervals are Bayesian pointwise intervals conditional on the
smoothing parameters, as `GamRefit.effects` describes. The
smoothing parameters are estimated from the same rows the intervals use.

Source: [`python/mboostrs/direct_gam.py` lines 262-434](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/direct_gam.py#L262-L434)
