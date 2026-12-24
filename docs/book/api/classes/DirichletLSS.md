# `DirichletLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.DirichletLSS`.


*Class*

```python
DirichletLSS(K: int, stabilization: str = 'L2')
```

Dirichlet family for compositional responses: `K` concentration
parameters `alpha_k = exp(eta_k)` (log links). The response is a `K`-column
composition specified as `cbind(y1, ..., yK) ~ ...` (each row sums to 1).
Matches R `gamboostLSS::DirichletLSS(K)`. Requires `0 < y < 1`.

Source: [`python/mboostrs/gamlss.py` lines 2834-2899](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2834-L2899)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `pdf` | Method | Dirichlet density for a K-column compositional response. |
| `simulate` | Method | Draw one composition for each row of ``params``. |
| `deviance_increment` | Method |  |

(dirichletlss-response)=
## `DirichletLSS.response`

*Method* of `DirichletLSS`

```python
DirichletLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2852-2855](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2852-L2855)

(dirichletlss-pdf)=
## `DirichletLSS.pdf`

*Method* of `DirichletLSS`

```python
DirichletLSS.pdf(y, params) -> ndarray
```

Dirichlet density for a K-column compositional response.

Source: [`python/mboostrs/gamlss.py` lines 2857-2868](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2857-L2868)

(dirichletlss-simulate)=
## `DirichletLSS.simulate`

*Method* of `DirichletLSS`

```python
DirichletLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw one composition for each row of `params`.

With `n` parameter rows the result has shape `(n, K)`, and
`size=(m, n)` draws `m` compositions for every row, with shape
`(m, n, K)`. A single parameter row takes any `size`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2870-2895](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2870-L2895)

(dirichletlss-deviance_increment)=
## `DirichletLSS.deviance_increment`

*Method* of `DirichletLSS`

```python
DirichletLSS.deviance_increment(y, params) -> ndarray
```

*No description in the docstring.*

Source: [`python/mboostrs/gamlss.py` lines 2897-2899](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2897-L2899)
