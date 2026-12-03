# `ZeroAdjustedGammaLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.ZeroAdjustedGammaLSS`.


*Class*

```python
ZeroAdjustedGammaLSS(stabilization: str = 'none')
```

Zero-adjusted Gamma: `mu` (log, mean of the positive part), `sigma`
(log, Gamma dispersion), `nu` (logit, probability of an exact zero).
Requires `y >= 0`. Matches `gamlss.dist::ZAGA()`.

The semicontinuous case: insurance claims, daily rainfall, household spend
— positive and right-skewed *when it happens*, exactly zero otherwise.
Because `nu` is a fitted parameter you can put learners on, "what drives
whether it happens" and "what drives how large it is" become two separate
predictors rather than one blended variance assumption.

An all-zero response is refused: the Gamma part would have no data to
identify `mu` and `sigma` from.

Source: [`python/mboostrs/gamlss.py` lines 2016-2106](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2016-L2106)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Unconditional response mean, ``(1 - nu) * mu``. |
| `pdf` | Method | Mixture density: ``nu`` at zero, ``(1-nu) * Gamma`` above it. |
| `cdf` | Method | Zero-adjusted gamma CDF: ``nu`` at zero, then ``nu + (1 - nu) * F_gamma``. |
| `cdf_left` | Method | Left CDF limit: zero at the atom, ordinary CDF above zero. |
| `quantile` | Method | Zero-adjusted gamma quantile; zero for ``p <= nu``. |

(zeroadjustedgammalss-response)=
## `ZeroAdjustedGammaLSS.response`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2036-2042](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2036-L2042)

(zeroadjustedgammalss-mean)=
## `ZeroAdjustedGammaLSS.mean`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.mean(params) -> ndarray
```

Unconditional response mean, `(1 - nu) * mu`.

Source: [`python/mboostrs/gamlss.py` lines 2044-2046](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2044-L2046)

(zeroadjustedgammalss-pdf)=
## `ZeroAdjustedGammaLSS.pdf`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.pdf(y, params)
```

Mixture density: `nu` at zero, `(1-nu) * Gamma` above it.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2048-2069](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2048-L2069)

(zeroadjustedgammalss-cdf)=
## `ZeroAdjustedGammaLSS.cdf`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.cdf(y, params) -> ndarray
```

Zero-adjusted gamma CDF: `nu` at zero, then `nu + (1 - nu) * F_gamma`.

Note the parameterization: here `sigma` is the gamma coefficient of
variation, as in `gamlss.dist::ZAGA`, so the shape is `1 / sigma^2`
and the scale `mu * sigma^2`. This differs from `GammaLSS`,
whose `sigma` is the shape itself.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2071-2097](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2071-L2097)

(zeroadjustedgammalss-cdf_left)=
## `ZeroAdjustedGammaLSS.cdf_left`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.cdf_left(y, params) -> ndarray
```

Left CDF limit: zero at the atom, ordinary CDF above zero.

Source: [`python/mboostrs/gamlss.py` lines 2099-2102](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2099-L2102)

(zeroadjustedgammalss-quantile)=
## `ZeroAdjustedGammaLSS.quantile`

*Method* of `ZeroAdjustedGammaLSS`

```python
ZeroAdjustedGammaLSS.quantile(p, params) -> ndarray
```

Zero-adjusted gamma quantile; zero for `p <= nu`.

Source: [`python/mboostrs/gamlss.py` lines 2104-2106](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2104-L2106)
