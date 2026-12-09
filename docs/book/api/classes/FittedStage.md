# `FittedStage`

Defined in `mboostrs.staged`; exported as `mboostrs.FittedStage`.


*Class*

```python
FittedStage(
    spec: mboostrs.staged.StageSpec,
    status: str,
    mstop: int,
    cv_risk: float,
    prev_cv_risk: float,
    delta_cv_pct: float,
    seconds: float,
    model: typing.Any | None = None,
    equidistant_fallback: bool = False,
    note: str = '',
    fold_models: tuple[typing.Any, ...] = ()
) -> None
```

Immutable record of one completed (kept or skipped) boosting stage.

Source: [`python/mboostrs/staged.py` lines 705-719](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L705-L719)
