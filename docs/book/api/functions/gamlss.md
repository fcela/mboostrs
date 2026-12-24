# `gamlss`

Defined in `mboostrs.direct_gam`; exported as `mboostrs.gamlss`.


*Function*

```python
gamlss(
    formulas,
    data,
    family=None,
    weights=None,
    na_action='error',
    method='REML',
    factor_ridge=False,
    env=None
)
```

Fit a distributional regression by REML from one formula per parameter.

Workflow, pitfalls and worked analyses: `mboostrs.agent.agent_guide()`, or
`python -m mboostrs guide index` from a shell. After a fit, run
`mboostrs.reference_gap` to measure what a flexible model still gains.

Each distribution parameter (`mu` and `sigma` of `GaussianLSS`, for
example) takes its own formula. All coefficients are estimated jointly by
penalized maximum likelihood, and each smooth has its own smoothing
parameter chosen by REML, as `gamlss_refit` does for a boosted model.

**Parameters**

- `formulas` (dict): `{parameter: "y ~ terms"}`, with the parameter names of the family. A
  parameter left out has an intercept only. The response is named
  once or repeated: `{"mu": "y ~ bbs(x)", "sigma": "~ bols(x)"}`. Terms are those of `gam`.
- `data` (polars DataFrame, pandas DataFrame or dict of columns)
- `family` (LSS family object, default ``mb.GaussianLSS()``)
- `weights` (array, optional): Prior weights, one per row.
- `na_action` ({"error", "omit", "impute"}): As in `gam`. The imputation is shared by all parameters.
- `method` ({"REML"}): Only REML is available.
- `factor_ridge` (bool, default False): Put a REML-estimated identity ridge penalty on categorical `bols`
  level indicators.
- `env` (dict, optional): Symbol mapping for formula learner arguments such as `K` in
  `bmrf(region, K=K_mat)`.

**Returns**

GamlssRefit
    With `predict(parameter=..., interval=True)`, `predict_uncertainty`,
    `effects`, `contrast`, `draws`, `coef` and `vcov`, per parameter. Each
    parameter is on its own link scale, identity for `mu` and log for
    `sigma`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `TypeError`

Source: [`python/mboostrs/direct_gam.py` lines 443-573](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/direct_gam.py#L443-L573)
