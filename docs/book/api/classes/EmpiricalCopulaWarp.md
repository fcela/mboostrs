# `EmpiricalCopulaWarp`

Defined in `mboostrs.uncertainty`; exported as `mboostrs.EmpiricalCopulaWarp`.


*Class*

```python
EmpiricalCopulaWarp(
    y_sorted: numpy.ndarray,
    z_knots: numpy.ndarray,
    tail_slope_low: float,
    tail_slope_high: float,
    lower_bound: float | None = None,
    upper_bound: float | None = None
) -> None
```

Invertible empirical rank-Gaussian target warp (`y <-> z`).

Maps skewed or bounded continuous outcomes `y` into standard-normal
space `z = Phi^{-1}(F_hat(y))` via Blom plotting positions with smooth
linear tail continuation, then maps predictive distributions and quantiles
back to the original `y` scale while preserving the exact law-of-total-
variance decomposition `std**2 == epistemic**2 + aleatoric**2`.

Source: [`python/mboostrs/uncertainty.py` lines 178-332](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/uncertainty.py#L178-L332)

## Members

| Member | Kind | Summary |
|---|---|---|
| `fit` | Method |  |
| `forward` | Method | Map original target values ``y`` to standard-normal latent ``z``. |
| `inverse` | Method | Map latent normal values ``z`` back to the original ``y`` scale. |
| `predictive_decomposition` | Method | Propagate latent-space ``(mu_z, epi_z, ale_z)`` to original ``y`` scale. |

(empiricalcopulawarp-fit)=
## `EmpiricalCopulaWarp.fit`

*Method* of `EmpiricalCopulaWarp`

```python
EmpiricalCopulaWarp.fit(
    y: numpy.ndarray,
    lower_bound: float | None = None,
    upper_bound: float | None = None
) -> EmpiricalCopulaWarp
```

*No description in the docstring.*

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/uncertainty.py` lines 196-232](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/uncertainty.py#L196-L232)

(empiricalcopulawarp-forward)=
## `EmpiricalCopulaWarp.forward`

*Method* of `EmpiricalCopulaWarp`

```python
EmpiricalCopulaWarp.forward(y: numpy.ndarray) -> ndarray
```

Map original target values `y` to standard-normal latent `z`.

Source: [`python/mboostrs/uncertainty.py` lines 234-244](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/uncertainty.py#L234-L244)

(empiricalcopulawarp-inverse)=
## `EmpiricalCopulaWarp.inverse`

*Method* of `EmpiricalCopulaWarp`

```python
EmpiricalCopulaWarp.inverse(z: numpy.ndarray) -> ndarray
```

Map latent normal values `z` back to the original `y` scale.

Source: [`python/mboostrs/uncertainty.py` lines 246-260](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/uncertainty.py#L246-L260)

(empiricalcopulawarp-predictive_decomposition)=
## `EmpiricalCopulaWarp.predictive_decomposition`

*Method* of `EmpiricalCopulaWarp`

```python
EmpiricalCopulaWarp.predictive_decomposition(
    mu_z: numpy.ndarray,
    epi_z: numpy.ndarray,
    ale_z: numpy.ndarray,
    level: float = 0.9,
    df: float | None = None
) -> dict[str, numpy.ndarray]
```

Propagate latent-space `(mu_z, epi_z, ale_z)` to original `y` scale.

Uses deterministic 2D Gauss-Hermite quadrature over `(mu_z, eps_z)` so
the law of total variance `std**2 == epistemic**2 + aleatoric**2`
holds on the response scale to machine precision.

Source: [`python/mboostrs/uncertainty.py` lines 262-332](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/uncertainty.py#L262-L332)
