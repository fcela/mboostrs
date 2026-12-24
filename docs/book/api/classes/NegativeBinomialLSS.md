# `NegativeBinomialLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.NegativeBinomialLSS`.


*Class*

```python
NegativeBinomialLSS(stabilization: str = 'L2')
```

Negative-binomial location-scale family: `mu` (log link, mean), `sigma`
(log link, dispersion), variance `mu + sigma * mu**2`. This is
gamlss.dist `NBI`: `pdf` equals `dNBI(y, mu, sigma)`. gamboostLSS
has no family of this name; its `NBinomialLSS` (`NBinomialLSS`
here) is the same distribution with `sigma` naming the size
`1/sigma`. Requires non-negative integer counts.

Source: [`python/mboostrs/gamlss.py` lines 1990-2076](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1990-L2076)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional count mean ``mu``. |
| `pmf` | Method | NBI probability mass with mean ``mu`` and variance ``mu + sigma * mu**2``. |
| `cdf` | Method | NBI CDF with mean ``mu`` and dispersion ``sigma`` (size ``1/sigma``). |
| `quantile` | Method | NBI quantile for probabilities ``p`` (size ``1/sigma``). |
| `simulate` | Method | Draw NBI samples with mean ``mu`` and dispersion ``sigma`` (size ``1/sigma``). |
| `deviance_increment` | Method |  |
| `pdf` | Method | NBI probability mass, variance ``mu + sigma * mu**2``. |

(negativebinomiallss-response)=
## `NegativeBinomialLSS.response`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2006-2010](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2006-L2010)

(negativebinomiallss-mean)=
## `NegativeBinomialLSS.mean`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.mean(params) -> ndarray
```

Conditional count mean `mu`.

Source: [`python/mboostrs/gamlss.py` lines 2012-2014](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2012-L2014)

(negativebinomiallss-pmf)=
## `NegativeBinomialLSS.pmf`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.pmf(y, params) -> ndarray
```

NBI probability mass with mean `mu` and variance `mu + sigma * mu**2`.

The same function as `pdf`, which documents the
parameterization. It used the size `sigma` instead of `1/sigma`,
the NBinomialLSS parameterization, so mass, CDF, quantiles and draws
described a different distribution from the one the fit estimates.

Source: [`python/mboostrs/gamlss.py` lines 2016-2024](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2016-L2024)

(negativebinomiallss-cdf)=
## `NegativeBinomialLSS.cdf`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.cdf(y, params) -> ndarray
```

NBI CDF with mean `mu` and dispersion `sigma` (size `1/sigma`).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2026-2033](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2026-L2033)

(negativebinomiallss-quantile)=
## `NegativeBinomialLSS.quantile`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.quantile(p, params) -> ndarray
```

NBI quantile for probabilities `p` (size `1/sigma`).

Source: [`python/mboostrs/gamlss.py` lines 2035-2037](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2035-L2037)

(negativebinomiallss-simulate)=
## `NegativeBinomialLSS.simulate`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw NBI samples with mean `mu` and dispersion `sigma` (size `1/sigma`).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2039-2047](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2039-L2047)

(negativebinomiallss-deviance_increment)=
## `NegativeBinomialLSS.deviance_increment`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2049-2051](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2049-L2051)

(negativebinomiallss-pdf)=
## `NegativeBinomialLSS.pdf`

*Method* of `NegativeBinomialLSS`

```python
NegativeBinomialLSS.pdf(y, params) -> ndarray
```

NBI probability mass, variance `mu + sigma * mu**2`.

Matches `gamlss.dist::dNBI(y, mu, sigma)` with `sigma` passed
straight through: here `sigma` is gamlss' dispersion, so the size is
its reciprocal. `NBinomialLSS` is the same distribution with
`sigma` naming the size instead — the two are separate families for
that reason, not aliases.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2053-2076](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2053-L2076)
