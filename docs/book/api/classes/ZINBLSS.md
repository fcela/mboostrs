# `ZINBLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.ZINBLSS`.


*Class*

```python
ZINBLSS(stabilization: str = 'none')
```

Zero-inflated negative-binomial (type I) family: `mu` (log link, mean),
`sigma` (log link, dispersion), `nu` (logit link, zero-inflation
probability). Matches R `gamboostLSS::ZINBLSS()` (wrapping gamlss.dist
`ZINBI`). Requires non-negative integer counts.

Source: [`python/mboostrs/gamlss.py` lines 1574-1668](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1574-L1668)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Mixture mean ``(1 - nu) * mu``. |
| `pmf` | Method | Return the ZINBI probability mass using the family parameterization. |
| `cdf` | Method | ZINB CDF. |
| `quantile` | Method | ZINBI quantile: smallest k with nu + (1 - nu) * NBI_CDF(k) >= p (size 1/sigma). |
| `simulate` | Method | Draw ZINBI samples: with probability nu, y=0; else NBI with dispersion sigma. |
| `deviance_increment` | Method |  |
| `pdf` | Method | Zero-inflated negative-binomial mass. |

(zinblss-response)=
## `ZINBLSS.response`

*Method* of `ZINBLSS`

```python
ZINBLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1589-1596](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1589-L1596)

(zinblss-mean)=
## `ZINBLSS.mean`

*Method* of `ZINBLSS`

```python
ZINBLSS.mean(params) -> ndarray
```

Mixture mean `(1 - nu) * mu`.

Source: [`python/mboostrs/gamlss.py` lines 1598-1600](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1598-L1600)

(zinblss-pmf)=
## `ZINBLSS.pmf`

*Method* of `ZINBLSS`

```python
ZINBLSS.pmf(y, params) -> ndarray
```

Return the ZINBI probability mass using the family parameterization.

This is the same response-scale distribution used by `pdf`.

Source: [`python/mboostrs/gamlss.py` lines 1602-1607](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1602-L1607)

(zinblss-cdf)=
## `ZINBLSS.cdf`

*Method* of `ZINBLSS`

```python
ZINBLSS.cdf(y, params) -> ndarray
```

ZINB CDF.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1609-1619](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1609-L1619)

(zinblss-quantile)=
## `ZINBLSS.quantile`

*Method* of `ZINBLSS`

```python
ZINBLSS.quantile(p, params) -> ndarray
```

ZINBI quantile: smallest k with nu + (1 - nu) * NBI_CDF(k) >= p (size 1/sigma).

Source: [`python/mboostrs/gamlss.py` lines 1621-1623](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1621-L1623)

(zinblss-simulate)=
## `ZINBLSS.simulate`

*Method* of `ZINBLSS`

```python
ZINBLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw ZINBI samples: with probability nu, y=0; else NBI with dispersion sigma.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1625-1636](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1625-L1636)

(zinblss-deviance_increment)=
## `ZINBLSS.deviance_increment`

*Method* of `ZINBLSS`

```python
ZINBLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1638-1640](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1638-L1640)

(zinblss-pdf)=
## `ZINBLSS.pdf`

*Method* of `ZINBLSS`

```python
ZINBLSS.pdf(y, params) -> ndarray
```

Zero-inflated negative-binomial mass.

`nu` is the extra-zero probability, so `P(0)` mixes it with the
negative binomial's own zero. `sigma` is gamlss' dispersion, as in
`NegativeBinomialLSS`, so the size is its reciprocal.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1642-1668](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1642-L1668)
