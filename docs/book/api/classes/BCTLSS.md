# `BCTLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.BCTLSS`.


*Class*

```python
BCTLSS(stabilization: str = 'L2', mu_link: str = 'log')
```

Box-Cox t family with `mu`, `sigma`, `nu`, and `tau`.

`mu`, `sigma` and the Student-t degrees of freedom `tau` use log
links and `nu` an identity link. The response must be positive, as must
the response-scale `mu`, `sigma`, and `tau`; the log link keeps a
predicted `mu` positive at every row. `mu_link="identity"` models
`mu` on the response scale, the setting of `gamlss.dist::BCT`, and can
predict a `mu` at or below zero, where the density is undefined. The
Box-Cox transform is
truncated at the positive-response boundary and the density is normalized
by the corresponding Student-t probability, matching
`gamlss.dist::BCT`.

`mu` is a location parameter, not generally the response mean. Use
quantiles and centile curves for interpretation; `mean` refuses.

Source: [`python/mboostrs/gamlss.py` lines 2642-2735](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2642-L2735)

## Members

| Member | Kind | Summary |
|---|---|---|
| `mean` | Method |  |
| `pdf` | Method |  |
| `cdf` | Method |  |
| `quantile` | Method |  |
| `simulate` | Method |  |

(bctlss-mean)=
## `BCTLSS.mean`

*Method* of `BCTLSS`

```python
BCTLSS.mean(params) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `NotImplementedError`

Source: [`python/mboostrs/gamlss.py` lines 2664-2668](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2664-L2668)

(bctlss-pdf)=
## `BCTLSS.pdf`

*Method* of `BCTLSS`

```python
BCTLSS.pdf(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2682-2706](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2682-L2706)

(bctlss-cdf)=
## `BCTLSS.cdf`

*Method* of `BCTLSS`

```python
BCTLSS.cdf(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2708-2726](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2708-L2726)

(bctlss-quantile)=
## `BCTLSS.quantile`

*Method* of `BCTLSS`

```python
BCTLSS.quantile(p, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2728-2729](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2728-L2729)

(bctlss-simulate)=
## `BCTLSS.simulate`

*Method* of `BCTLSS`

```python
BCTLSS.simulate(params, rng=None, size=None) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2731-2735](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2731-L2735)
