# `StudentTLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.StudentTLSS`.


*Class*

```python
StudentTLSS(stabilization: str = 'L2')
```

Student's t family: `mu` (identity link), `sigma` (log link, scale),
`df` (log link, degrees of freedom). Matches R `gamboostLSS::StudentTLSS()`.

Source: [`python/mboostrs/gamlss.py` lines 1315-1377](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1315-L1377)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional response mean, defined only for df > 1. |
| `pdf` | Method | Student-t density: location ``mu``, scale ``sigma``, df ``df``. |
| `cdf` | Method | Student-t CDF for location ``mu``, scale ``sigma``, and ``df``. |
| `quantile` | Method | Student-t quantile, obtained by inverting the standardized CDF. |
| `simulate` | Method | Draw Student-t samples: mu + sigma * standard_t(df). |
| `deviance_increment` | Method |  |

(studenttlss-response)=
## `StudentTLSS.response`

*Method* of `StudentTLSS`

```python
StudentTLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1324-1330](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1324-L1330)

(studenttlss-mean)=
## `StudentTLSS.mean`

*Method* of `StudentTLSS`

```python
StudentTLSS.mean(params) -> ndarray
```

Conditional response mean, defined only for df > 1.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1332-1337](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1332-L1337)

(studenttlss-pdf)=
## `StudentTLSS.pdf`

*Method* of `StudentTLSS`

```python
StudentTLSS.pdf(y, params) -> ndarray
```

Student-t density: location `mu`, scale `sigma`, df `df`.

Source: [`python/mboostrs/gamlss.py` lines 1339-1349](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1339-L1349)

(studenttlss-cdf)=
## `StudentTLSS.cdf`

*Method* of `StudentTLSS`

```python
StudentTLSS.cdf(y, params) -> ndarray
```

Student-t CDF for location `mu`, scale `sigma`, and `df`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1351-1359](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1351-L1359)

(studenttlss-quantile)=
## `StudentTLSS.quantile`

*Method* of `StudentTLSS`

```python
StudentTLSS.quantile(p, params) -> ndarray
```

Student-t quantile, obtained by inverting the standardized CDF.

Source: [`python/mboostrs/gamlss.py` lines 1361-1363](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1361-L1363)

(studenttlss-simulate)=
## `StudentTLSS.simulate`

*Method* of `StudentTLSS`

```python
StudentTLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw Student-t samples: mu + sigma * standard_t(df).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1365-1373](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1365-L1373)

(studenttlss-deviance_increment)=
## `StudentTLSS.deviance_increment`

*Method* of `StudentTLSS`

```python
StudentTLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1375-1377](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1375-L1377)
