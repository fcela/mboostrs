# `BetaLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.BetaLSS`.


*Class*

```python
BetaLSS(stabilization: str = 'L2')
```

Beta location-precision family: `mu` (logit link, mean in (0,1)),
`phi` (log link, precision). Matches R `gamboostLSS::BetaLSS()`. Requires
`0 < y < 1`.

Source: [`python/mboostrs/gamlss.py` lines 1380-1444](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1380-L1444)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional response mean. |
| `pdf` | Method | Beta density with response-scale ``mu`` and precision ``phi``. |
| `cdf` | Method | Beta CDF with shapes ``mu * phi`` and ``(1 - mu) * phi``. |
| `quantile` | Method | Beta quantile, obtained by inverting :meth:`cdf` on (0, 1). |
| `simulate` | Method | Draw Beta samples with response-scale ``mu`` and precision ``phi``. |
| `deviance_increment` | Method |  |

(betalss-response)=
## `BetaLSS.response`

*Method* of `BetaLSS`

```python
BetaLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 1390-1396](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1390-L1396)

(betalss-mean)=
## `BetaLSS.mean`

*Method* of `BetaLSS`

```python
BetaLSS.mean(params) -> ndarray
```

Conditional response mean.

Source: [`python/mboostrs/gamlss.py` lines 1398-1400](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1398-L1400)

(betalss-pdf)=
## `BetaLSS.pdf`

*Method* of `BetaLSS`

```python
BetaLSS.pdf(y, params) -> ndarray
```

Beta density with response-scale `mu` and precision `phi`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1402-1418](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1402-L1418)

(betalss-cdf)=
## `BetaLSS.cdf`

*Method* of `BetaLSS`

```python
BetaLSS.cdf(y, params) -> ndarray
```

Beta CDF with shapes `mu * phi` and `(1 - mu) * phi`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1420-1427](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1420-L1427)

(betalss-quantile)=
## `BetaLSS.quantile`

*Method* of `BetaLSS`

```python
BetaLSS.quantile(p, params) -> ndarray
```

Beta quantile, obtained by inverting `cdf` on (0, 1).

Source: [`python/mboostrs/gamlss.py` lines 1429-1431](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1429-L1431)

(betalss-simulate)=
## `BetaLSS.simulate`

*Method* of `BetaLSS`

```python
BetaLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw Beta samples with response-scale `mu` and precision `phi`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 1433-1440](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1433-L1440)

(betalss-deviance_increment)=
## `BetaLSS.deviance_increment`

*Method* of `BetaLSS`

```python
BetaLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 1442-1444](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L1442-L1444)
