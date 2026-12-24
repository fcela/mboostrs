# `BCPELSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.BCPELSS`.


*Class*

```python
BCPELSS(stabilization: str = 'L2', mu_link: str = 'log')
```

Box-Cox power-exponential family with four fitted parameters.

Links and response support match `BCTLSS`. `tau` controls the
power-exponential kernel rather than Student-t tails. The truncated
positive-response density, CDF, quantile, and inverse-CDF simulation match
`gamlss.dist::BCPE`. `mu` is a location parameter; no general response
mean is declared.

Source: [`python/mboostrs/gamlss.py` lines 2808-2901](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2808-L2901)

## Members

| Member | Kind | Summary |
|---|---|---|
| `mean` | Method |  |
| `pdf` | Method |  |
| `cdf` | Method |  |
| `quantile` | Method |  |
| `simulate` | Method | Draw responses with the response-scale parameters ``params``: the |

(bcpelss-mean)=
## `BCPELSS.mean`

*Method* of `BCPELSS`

```python
BCPELSS.mean(params) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `NotImplementedError`

Source: [`python/mboostrs/gamlss.py` lines 2822-2826](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2822-L2826)

(bcpelss-pdf)=
## `BCPELSS.pdf`

*Method* of `BCPELSS`

```python
BCPELSS.pdf(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2840-2867](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2840-L2867)

(bcpelss-cdf)=
## `BCPELSS.cdf`

*Method* of `BCPELSS`

```python
BCPELSS.cdf(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2869-2892](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2869-L2892)

(bcpelss-quantile)=
## `BCPELSS.quantile`

*Method* of `BCPELSS`

```python
BCPELSS.quantile(p, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2894-2895](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2894-L2895)

(bcpelss-simulate)=
## `BCPELSS.simulate`

*Method* of `BCPELSS`

```python
BCPELSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw responses with the response-scale parameters `params`: the
family's quantile function at uniform probabilities. `size` is the
shape of the result, by default that of the broadcast parameters.

Source: [`python/mboostrs/gamlss.py` lines 2897-2901](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2897-L2901)
