# `Brad`

Defined in `mboostrs.learners`; exported as `mboostrs.Brad`.


*Class*

```python
Brad(
    names,
    data=None,
    knots=100,
    df=4,
    lambda_value=None,
    theta=None,
    center=False,
    by=None,
    scale=False,
    weights=None,
    kernel='matern32',
    centre_method='farthest',
    theta_scale=1.0,
    seed=0
)
```

Radial-basis base-learner (R `brad`, extended with ARD scaling and kernels).

Places `knots` centres over the predictor space, evaluates a radial
covariance from every observation to every centre, and whitens the result
by the centres' own covariance so a plain ridge penalty applies:

    X = C(x, knots) @ C(knots, knots)^(-1/2),    K = I

Being a penalized linear smoother, it lowers to `Buser` — no new
engine variant — so it works everywhere `buser` does, including
cross-validation, stability selection, `gamboostLSS`, and JSON
serialization. The centres, range, whitening matrix, and any scaling/ARD
weights are retained for `design(newdata)` and automatic prediction at
new locations.

Use it for smooth surfaces over two or more coordinates where a
tensor-product spline (`bspatial`) is awkward: scattered spatial data,
or three-plus dimensional smooths where the tensor grid would explode.

Args:
    names: predictor column name, or a list of them for a multi-dimensional
        smooth.
    data: mapping or frame the columns are read from. `brad` has to build
        its design from the fitting data. Omit data for a deferred formula learner.
    knots: number of basis centres (default 100, capped at the number of
        distinct rows).
    df: degrees of freedom (default 4).
    lambda_value: penalty weight, used instead of calibrating from `df`.
    theta: kernel lengthscale. When `scale=False` and using the default
        `matern32` + `farthest` construction, defaults to the range making
        correlation at the training diameter equal to 1e-3 (R parity). When
        `scale=True`, `weights` is given, `kernel != 'matern32'`, or
        `centre_method='density'`, defaults to `theta_scale * median_distance`
        among the centres.
    center: centre the design (default False).
    by: optional varying-coefficient variable name.
    scale: standardize each coordinate to zero mean and unit training SD
        before computing distances (default False for R parity; recommended
        `True` whenever predictors have different units).
    weights: optional per-coordinate ARD relevance weights, either a dict
        mapping column name -> non-negative weight, or a sequence of
        length `len(names)`. A dict must contain every coordinate name
        (a missing name raises `MboostrsValueError`); extra keys are
        ignored. Weights are divided by their RMS so `theta` stays
        scale-invariant.
    kernel: radial covariance kernel: `'matern12'` (exponential/Laplace),
        `'matern32'` (default), `'matern52'`, or `'rbf'`.
    centre_method: how to pick centres: `'farthest'` (default greedy
        farthest-point, matching R) or `'density'` (deterministic random
        subsample matching the data density, recommended for p >= 4).
    theta_scale: positive multiplier on the automatic median-distance
        bandwidth (default 1.0). Useful for multi-scale radial boosting.
    seed: random seed for `centre_method='density'` (default 0).

Source: [`python/mboostrs/learners.py` lines 1322-1534](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L1322-L1534)

## Members

| Member | Kind | Summary |
|---|---|---|
| `design` | Method | Whitened design at new locations, using the retained training recipe. |
| `name` | Property |  |
| `as_buser` | Method | Equivalent user design with a retained radial prediction recipe. |

(brad-design)=
## `Brad.design`

*Method* of `Brad`

```python
Brad.design(newdata)
```

Whitened design at new locations, using the retained training recipe.

Returns an `(n_new, n_basis)` NumPy matrix. Fitting applies `by`
and weighted centering after this construction, as for a user design.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/learners.py` lines 1511-1519](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L1511-L1519)

(brad-name)=
## `Brad.name`

*Property* of `Brad`

```python
Brad.name
```

*No description in the docstring.*

Source: [`python/mboostrs/learners.py` lines 1521-1523](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L1521-L1523)

(brad-as_buser)=
## `Brad.as_buser`

*Method* of `Brad`

```python
Brad.as_buser(data=None)
```

Equivalent user design with a retained radial prediction recipe.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/learners.py` lines 1525-1534](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L1525-L1534)
