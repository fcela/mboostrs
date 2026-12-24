# `PIGLSS`

Defined in `mboostrs.gamlss`; exported as `mboostrs.PIGLSS`.


*Class*

```python
PIGLSS(stabilization: str = 'L2')
```

Poisson-inverse-Gaussian family: `mu` (log link, mean), `sigma`
(log link, dispersion), variance `mu + sigma * mu**2`. A count is
Poisson with a rate drawn from the inverse Gaussian distribution of mean
`mu` and shape `mu / sigma`, whose upper tail is heavier than that of
the gamma rates behind the negative binomial. Matches R `gamboostLSS::PIGLSS()` (wrapping
gamlss.dist `PIG`). Requires non-negative integer counts.

Source: [`python/mboostrs/gamlss.py` lines 2465-2519](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2465-L2519)

## Members

| Member | Kind | Summary |
|---|---|---|
| `response` | Method |  |
| `mean` | Method | Conditional count mean ``mu``. |
| `pmf` | Method | Poisson-inverse-Gaussian mass; refuses a ``y`` that is not a |
| `pdf` | Method | Poisson-inverse-Gaussian mass, zero where ``y`` is not a |
| `cdf` | Method | Poisson-inverse-Gaussian CDF. Matches ``gamlss.dist::pPIG``. |
| `quantile` | Method | Smallest count whose CDF reaches ``p``. |
| `simulate` | Method | Draw counts: a rate from the inverse Gaussian distribution of mean |

(piglss-response)=
## `PIGLSS.response`

*Method* of `PIGLSS`

```python
PIGLSS.response(k: int, eta: numpy.ndarray) -> ndarray
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `IndexError`

Source: [`python/mboostrs/gamlss.py` lines 2481-2485](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2481-L2485)

(piglss-mean)=
## `PIGLSS.mean`

*Method* of `PIGLSS`

```python
PIGLSS.mean(params) -> ndarray
```

Conditional count mean `mu`.

Source: [`python/mboostrs/gamlss.py` lines 2487-2489](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2487-L2489)

(piglss-pmf)=
## `PIGLSS.pmf`

*Method* of `PIGLSS`

```python
PIGLSS.pmf(y, params) -> ndarray
```

Poisson-inverse-Gaussian mass; refuses a `y` that is not a
non-negative integer.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2491-2496](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2491-L2496)

(piglss-pdf)=
## `PIGLSS.pdf`

*Method* of `PIGLSS`

```python
PIGLSS.pdf(y, params) -> ndarray
```

Poisson-inverse-Gaussian mass, zero where `y` is not a
non-negative integer. Matches `gamlss.dist::dPIG`.

Source: [`python/mboostrs/gamlss.py` lines 2498-2501](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2498-L2501)

(piglss-cdf)=
## `PIGLSS.cdf`

*Method* of `PIGLSS`

```python
PIGLSS.cdf(y, params) -> ndarray
```

Poisson-inverse-Gaussian CDF. Matches `gamlss.dist::pPIG`.

Source: [`python/mboostrs/gamlss.py` lines 2503-2505](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2503-L2505)

(piglss-quantile)=
## `PIGLSS.quantile`

*Method* of `PIGLSS`

```python
PIGLSS.quantile(p, params) -> ndarray
```

Smallest count whose CDF reaches `p`.

Source: [`python/mboostrs/gamlss.py` lines 2507-2509](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2507-L2509)

(piglss-simulate)=
## `PIGLSS.simulate`

*Method* of `PIGLSS`

```python
PIGLSS.simulate(params, rng=None, size=None) -> ndarray
```

Draw counts: a rate from the inverse Gaussian distribution of mean
`mu` and shape `mu / sigma`, then a Poisson count.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/gamlss.py` lines 2511-2519](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/gamlss.py#L2511-L2519)
