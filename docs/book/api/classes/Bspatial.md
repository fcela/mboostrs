# `Bspatial`

Defined in `mboostrs.learners`; exported as `mboostrs.Bspatial`.


*Class*

```python
Bspatial(
    name1,
    name2,
    knots=20,
    degree=3,
    differences=2,
    df=6,
    lambda_value=None,
    center=False,
    by=None,
    bins=None,
    knot_placement='equidistant'
)
```

Tensor-product P-spline base-learner (R `bspatial`).

Fits a smooth 2-D surface via the Kronecker product of two marginal
B-spline bases. The penalty is the additive Kronecker penalty
K1 ⊗ I2 + I1 ⊗ K2.

In R, `bspatial(x1, x2, ...)` is a thin wrapper around `bbs` that
detects two positional arguments and switches to tensor-product mode.
Here we make the two-coordinate interface explicit.

Args:
    name1: name of the first coordinate column in the data frame.
    name2: name of the second coordinate column in the data frame.
    knots: number of inner knots for each marginal (default 20), or the
        inner knot positions of each marginal: a pair
        `([positions on axis 1], [positions on axis 2])`, or a dict keyed
        by the two column names. Each entry of a pair or dict is either a
        count or a vector of positions; the counts of the two axes must
        agree, and an axis left out of a dict uses the shared count.
        Positions are placed as given, must be distinct and lie strictly
        inside that axis's data range, and take the difference penalty
        (equidistant placement) or the integrated curvature penalty
        (quantile placement) of that axis.
    degree: B-spline degree for each marginal (default 3).
    differences: order of the difference penalty for each marginal
                 (default 2). Must be 2 under `knot_placement="quantile"`.
    df: degrees of freedom (default 6, matching R `bspatial`).
    lambda_value: optional smoothing parameter lambda. Takes precedence
                  over df when supplied.
    center: remove the unpenalized part of the Kronecker penalty from the
        design by spectral projection (default False). That part is the
        span of the products of the two margins' polynomials below the
        penalty order: the constant, both linear functions and their
        product for second differences. The surface that remains has none
        of them in its coefficients, so they can be fitted by separate
        terms; smooth non-linear functions of one coordinate alone stay
        in the surface.
    by: optional varying-coefficient variable name.
    bins: enable exact compact factor storage. Must be at least the number
        of observed levels; factor levels are never merged.
    knot_placement: `"equidistant"` (default) places each axis's inner
        knots equally spaced and penalizes coefficient differences, as R
        `bspatial` does. `"quantile"` puts them at empirical quantiles of
        that coordinate and penalizes the integrated squared second
        derivative of each axis (an O-spline margin, as in `Bbs`).

Source: [`python/mboostrs/learners.py` lines 636-744](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L636-L744)

## Members

| Member | Kind | Summary |
|---|---|---|
| `name` | Property |  |

(bspatial-name)=
## `Bspatial.name`

*Property* of `Bspatial`

```python
Bspatial.name
```

*No description in the docstring.*

Source: [`python/mboostrs/learners.py` lines 742-744](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/learners.py#L742-L744)
