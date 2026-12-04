# `Fit`

Defined in `mboostrs._procedure._fit`; exported as `mboostrs.Fit`.


*Class*

```python
Fit(
    model: Any,
    trail: mboostrs._procedure._trail.DecisionTrail,
    stability: Any = None,
    bootstrap: Any = None,
    conformal: Any = None,
    quantile_model: Any = None,
    time: str | None = None
)
```

A fitted model wrapped with the trail that produced it.

`model` is the underlying fitted model (a `GAMBoostModel` or
`LSSModel`), `trail` is the `mboostrs._procedure._trail.DecisionTrail`
explaining how it was chosen, and optional uncertainty summaries are
attached to `stability`, `bootstrap`, or `conformal` depending on
`uncertainty=`. `predict` delegates to the model and `predict_interval`
computes conformal prediction intervals (defaulting to `"adaptive"` when
fitted with `time=`).

Source: [`python/mboostrs/_procedure/_fit.py` lines 48-224](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L48-L224)

## Members

| Member | Kind | Summary |
|---|---|---|
| `predict` | Method | Predict with the wrapped model. See ``model.predict``. |
| `predict_interval` | Method | Compute conformal prediction intervals on ``newdata``. |
| `to_dict` | Method | The wrapping record: the decision trail as a JSON-safe dict. |
| `reproduce` | Method | Replay this fit's decision trail on ``data`` and verify agreement. |
| `digest` | Method | Return a concise, deterministic summary card of this Fit. |

(fit-predict)=
## `Fit.predict`

*Method* of `Fit`

```python
Fit.predict(newdata: Any, **kwargs: Any) -> Any
```

Predict with the wrapped model. See `model.predict`.

Defaults `extrapolation="clip"` so spline terms are held flat outside
their training boundary knots on automated fits (linear `bols` terms
still extrapolate linearly). Predictions are on the response scale
whatever family `fit` chose: `type="response"` for a single-
parameter model (a Gamma or Poisson fit returns the mean, not its log;
a binomial fit returns the probability), and `type="mean"` for a
distributional (`LSSModel`) fit whose family has a mean. Pass an
explicit `type=`, `parameter=`, or `extrapolation=` to override;
`type="link"` gives the linear predictor.

Source: [`python/mboostrs/_procedure/_fit.py` lines 79-99](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L79-L99)

(fit-predict_interval)=
## `Fit.predict_interval`

*Method* of `Fit`

```python
Fit.predict_interval(
    newdata: Any = None,
    level: float = 0.9,
    method: str | None = None,
    **kwargs: Any
) -> Any
```

Compute conformal prediction intervals on `newdata`.

Defaults `method="adaptive"` when `fit(..., time=...)` was used
and `method="split"` otherwise.

Source: [`python/mboostrs/_procedure/_fit.py` lines 101-134](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L101-L134)

(fit-to_dict)=
## `Fit.to_dict`

*Method* of `Fit`

```python
Fit.to_dict(*, include_arrays: bool = False) -> dict[str, Any]
```

The wrapping record: the decision trail as a JSON-safe dict.

Source: [`python/mboostrs/_procedure/_fit.py` lines 136-139](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L136-L139)

(fit-reproduce)=
## `Fit.reproduce`

*Method* of `Fit`

```python
Fit.reproduce(data: Any, **kwargs: Any) -> Any
```

Replay this fit's decision trail on `data` and verify agreement.

Source: [`python/mboostrs/_procedure/_fit.py` lines 141-145](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L141-L145)

(fit-digest)=
## `Fit.digest`

*Method* of `Fit`

```python
Fit.digest() -> str
```

Return a concise, deterministic summary card of this Fit.

Source: [`python/mboostrs/_procedure/_fit.py` lines 153-224](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_procedure/_fit.py#L153-L224)
