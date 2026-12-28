# `GamlssRefit`

Defined in `mboostrs.selection`; exported as `mboostrs.results.GamlssRefit`.


*Class*

```python
GamlssRefit(
    family: str,
    terms: dict,
    edf: dict,
    smoothing: dict,
    reml_score: float,
    convergence: dict,
    conditional_on_selection: bool,
    _blocks: dict = <factory>,
    _core: object = None,
    _replay: object = None,
    _training_data: object = None,
    _family: object = None,
    _ranges: dict = <factory>,
    intercepts: dict = <factory>,
    intercept_only: tuple = (),
    _response: object = None,
    _link_sd_cache: object = None
) -> None
```

A penalized refit of a distributional model's terms, all parameters
estimated jointly, with REML smoothing parameters.
Usage:

```python
import mboostrs as mb
refit = mb.gamlss_refit(model)  # model: a gamboostLSS/glmboostLSS fit
refit.effects(newdata, parameter="mu")
refit.predict(newdata)
```

Produced by `gamlss_refit`. `edf` and `smoothing` map each
distribution parameter to `{term: value}`. `effects` returns each
term's centred effect with a pointwise interval; `predict` returns
each parameter on the link or the natural scale.

Source: [`python/mboostrs/selection.py` lines 2990-3494](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L2990-L3494)

## Members

| Member | Kind | Summary |
|---|---|---|
| `parameters` | Property | The distribution parameters, in family order. |
| `unidentified_terms` | Property | ``{parameter: terms}``: for each parameter, the ``bols`` and |
| `vcov` | Method | Covariance of the joint coefficients (each parameter's intercept, |
| `effects` | Method | ``{parameter: {term: (estimate, lower, upper)}}`` at the rows of |
| `coef` | Method | The joint coefficients as a table, with pointwise intervals. |
| `predict` | Method | Each parameter's linear predictor (``type="link"``, the default) or |
| `predict_parameters` | Method | Response-scale predictions as ``{parameter: array}``. |
| `contrast` | Method | The average change in each parameter's linear predictor when covariates move. |
| `draws` | Method | Draws of every distribution parameter, on its natural scale, at the |
| `predict_uncertainty` | Method | Separate epistemic (parameter) and aleatoric (distributional) uncertainty. |
| `summary` | Method | Each distribution parameter's terms, with their effective degrees of freedom. |
| `digest` | Method | Return a concise, deterministic summary card of this refit: the |
| `to_dict` | Method | A JSON-safe record of the terms, edf and smoothing parameters per |

(gamlssrefit-parameters)=
## `GamlssRefit.parameters`

*Property* of `GamlssRefit`

```python
GamlssRefit.parameters
```

The distribution parameters, in family order.

Source: [`python/mboostrs/selection.py` lines 3082-3085](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3082-L3085)

(gamlssrefit-unidentified_terms)=
## `GamlssRefit.unidentified_terms`

*Property* of `GamlssRefit`

```python
GamlssRefit.unidentified_terms
```

`{parameter: terms}`: for each parameter, the `bols` and
`bbs` terms whose linear parts are exactly linearly dependent on the
fitting rows, such as age, period and cohort with ``cohort = period -
age``. Their sum is estimated and the split between them is the
joint refit's choice, not an estimate. Parameters with none are left
out, so an empty dict means every term is identified.

Source: [`python/mboostrs/selection.py` lines 3087-3101](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3087-L3101)

(gamlssrefit-vcov)=
## `GamlssRefit.vcov`

*Method* of `GamlssRefit`

```python
GamlssRefit.vcov(type='bayesian')
```

Covariance of the joint coefficients (each parameter's intercept,
then its terms, parameter by parameter); `type="corrected"` adds the
first-order uncertainty of the smoothing parameters.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/selection.py` lines 3108-3116](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3108-L3116)

(gamlssrefit-effects)=
## `GamlssRefit.effects`

*Method* of `GamlssRefit`

```python
GamlssRefit.effects(
    newdata,
    parameter=None,
    level=0.9,
    unseen_levels='error',
    corrected=False
)
```

`{parameter: {term: (estimate, lower, upper)}}` at the rows of
`newdata`, on each parameter's link scale; with `parameter`, only that
parameter's `{term: ...}`. Each effect is centred over the fitting
rows. `unseen_levels` and `corrected` are as in
`GamRefit.effects`. A term in `unidentified_terms` gets
NaN, with a warning, as in `GamRefit.effects`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/selection.py` lines 3118-3144](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3118-L3144)

(gamlssrefit-coef)=
## `GamlssRefit.coef`

*Method* of `GamlssRefit`

```python
GamlssRefit.coef(level=0.95, *, parameter=None, type='bayesian')
```

The joint coefficients as a table, with pointwise intervals.

One row per coefficient, in the order of `vcov`: each
parameter's intercept, then its terms, parameter by parameter. The
columns are `parameter`, `term`, `coefficient`, `estimate`,
`se`, `lower` and `upper`, as in `GamRefit.coef`; with
`parameter`, only that parameter's rows. Coefficients are on the
parameter's link scale (the log scale for `sigma` of
`GaussianLSS`), and a term's coefficients are weights on its
constrained basis, not level differences or slopes: read an effect
with `effects`. `identified` is False, with NaN in the
estimate, standard error and interval, for the coefficients of a term
in `unidentified_terms`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/selection.py` lines 3169-3219](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3169-L3219)

(gamlssrefit-predict)=
## `GamlssRefit.predict`

*Method* of `GamlssRefit`

```python
GamlssRefit.predict(
    newdata,
    parameter=None,
    type=<object object>,
    unseen_levels='error',
    interval=False,
    level=0.9,
    corrected=False,
    output='auto',
    extrapolation='warn'
)
```

Each parameter's linear predictor (`type="link"`, the default) or
its value on the natural scale through the family's inverse link
(`type="response"`), as `{parameter: array}`; with `parameter`,
that parameter's array. Leaving `type` unset predicts on the link
scale and emits a one-time `UserWarning` per refit naming that
scale, as `LSSModel.predict` does; pass `type="link"` explicitly
for the link scale without the warning.

`interval=True` returns, for each parameter, a frame with
`estimate`, `se`, `lower` and `upper` per row (a frame for
`parameter` alone, else a dict of frames). The estimate is the
parameter's intercept plus its terms, and `se` is
`sqrt(x' V x)` over that parameter's own coefficients (its
intercept and terms), with the covariance between them. `se` is on
the link scale; with `type="response"` the bounds are mapped through
the inverse link. `outside_range` is true for a row where a spline
covariate of that parameter's terms lies outside its training range.
`level`, `corrected`, `output` and `extrapolation` are as in
`GamRefit.predict`; the policy is applied to each covariate
once, across all parameters that read it.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/selection.py` lines 3221-3275](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3221-L3275)

(gamlssrefit-predict_parameters)=
## `GamlssRefit.predict_parameters`

*Method* of `GamlssRefit`

```python
GamlssRefit.predict_parameters(
    newdata,
    type='response',
    extrapolation='warn',
    unseen_levels='error'
) -> dict
```

Response-scale predictions as `{parameter: array}`.

The same method as on a `gamboostLSS` fit: the default is the natural
scale of each parameter, and `type="link"` gives the linear
predictors. `extrapolation` and `unseen_levels` are as in
`predict`.

Source: [`python/mboostrs/selection.py` lines 3277-3287](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3277-L3287)

(gamlssrefit-contrast)=
## `GamlssRefit.contrast`

*Method* of `GamlssRefit`

```python
GamlssRefit.contrast(variable, from_value, to_value, *, data, parameter=None, level=0.9)
```

The average change in each parameter's linear predictor when covariates move.

Each row of `data` is taken with the covariates at `from_value` in one
copy and at `to_value` in another, every other column at the row's own
value, and the mean of the difference of each parameter's link-scale
predictor is returned with its standard error and `level` interval.
Arguments are as for `GamRefit.contrast`. The result is a dict
`{parameter: EffectContrast}`, or one `EffectContrast` when
`parameter` is given. Each parameter's change is on its own link scale:
the identity for `mu` and the log for a scale parameter. A move
against an exact dependency among the columns of a parameter's
`unidentified_terms` is refused, as in `GamRefit.contrast`.

Source: [`python/mboostrs/selection.py` lines 3289-3321](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3289-L3321)

(gamlssrefit-draws)=
## `GamlssRefit.draws`

*Method* of `GamlssRefit`

```python
GamlssRefit.draws(
    newdata,
    n_draws=1000,
    seed=0,
    corrected=False,
    unseen_levels='error'
)
```

Draws of every distribution parameter, on its natural scale, at the
rows of `newdata`, from the approximate posterior of the joint
coefficients: `{parameter: array of shape (n_draws, n_rows)}`.

A quantity that combines parameters, such as a centile of the
response distribution, is computed draw by draw from these arrays,
and its interval taken from the quantiles over the draws; the draws
keep the correlation between the parameters' estimates.
`corrected=True` draws from the covariance corrected for
smoothing-parameter uncertainty.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/selection.py` lines 3323-3341](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3323-L3341)

(gamlssrefit-predict_uncertainty)=
## `GamlssRefit.predict_uncertainty`

*Method* of `GamlssRefit`

```python
GamlssRefit.predict_uncertainty(
    newdata,
    level=0.9,
    corrected=True,
    n_draws=500,
    seed=0,
    unseen_levels='error',
    extrapolation='warn',
    output='auto'
)
```

Separate epistemic (parameter) and aleatoric (distributional) uncertainty.

Uses joint Laplace posterior draws across all distribution parameters
(`mu`, `sigma`, and `nu` where applicable) so both location
uncertainty and heteroscedastic scale uncertainty propagate via the
exact law of total variance (`std**2 == epistemic**2 + aleatoric**2`).
Supported for `GaussianLSS`, `StudentTLSS`, `GammaLSS`, and
`LogNormalLSS`. A row whose `brandom` group the fit never saw also
has the estimated variance of the group effects in `epistemic`.

Source: [`python/mboostrs/selection.py` lines 3343-3377](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3343-L3377)

(gamlssrefit-summary)=
## `GamlssRefit.summary`

*Method* of `GamlssRefit`

```python
GamlssRefit.summary()
```

Each distribution parameter's terms, with their effective degrees of freedom.

One row per parameter and term: `edf` is the effective degrees of
freedom the penalized refit gives the term and `smoothing` its REML
smoothing parameter. The refit carries no term tests, so the table
reports the fitted quantities only. `effects` gives a term's
shape with a pointwise interval.

Source: [`python/mboostrs/selection.py` lines 3441-3472](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3441-L3472)

(gamlssrefit-digest)=
## `GamlssRefit.digest`

*Method* of `GamlssRefit`

```python
GamlssRefit.digest() -> str
```

Return a concise, deterministic summary card of this refit: the
family and, for each distribution parameter, its terms with their
effective degrees of freedom.

Source: [`python/mboostrs/selection.py` lines 3474-3486](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3474-L3486)

(gamlssrefit-to_dict)=
## `GamlssRefit.to_dict`

*Method* of `GamlssRefit`

```python
GamlssRefit.to_dict(*, include_arrays=False)
```

A JSON-safe record of the terms, edf and smoothing parameters per
distribution parameter; `include_arrays=True` adds the coefficients.

Source: [`python/mboostrs/selection.py` lines 3488-3494](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/selection.py#L3488-L3494)
