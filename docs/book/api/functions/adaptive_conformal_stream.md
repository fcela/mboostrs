# `adaptive_conformal_stream`

Defined in `mboostrs.conformal`; exported as `mboostrs.adaptive_conformal_stream`.


*Function*

```python
adaptive_conformal_stream(
    predicted,
    observed,
    half_width,
    level: float = 0.9,
    lr: float = 0.02
) -> AdaptiveConformalStream
```

Online Adaptive Conformal Inference (Gibbs & Candès, 2021).

Sequentially updates the effective miscoverage target `alpha_t` after each
observation `y_t` arrives and scales the next step's baseline `half_width`
by the Gaussian tail ratio `z(alpha_t) / z(1 - level)` *before* observing
`y_t`.

The update `alpha_{t+1} = alpha_t + lr * ((1 - level) - err_t)` is not
clamped, as in Gibbs & Candès: when `alpha_t <= 0` the interval is the
whole real line (`lower = -inf`, `upper = inf`), and when `alpha_t >= 1`
it has zero width. Their bound on the long-run miscoverage,
`|mean(err) - (1 - level)| <= (max(alpha_1, 1 - alpha_1) + lr) / (lr * T)`,
holds only without a clamp; a floor on `alpha_t` held coverage about ten
points below nominal when the baseline width was far too narrow.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/conformal.py` lines 1832-1919](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/conformal.py#L1832-L1919)
