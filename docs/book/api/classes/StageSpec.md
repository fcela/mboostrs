# `StageSpec`

Defined in `mboostrs.staged`; exported as `mboostrs.StageSpec`.


*Class*

```python
StageSpec(
    name: str,
    rhs: str,
    mstop: int | None = None,
    start_mstop: int = 200,
    max_mstop: int = 2000,
    nu: float = 0.1,
    gate: str | float | None = 'cv',
    env: dict[str, typing.Any] | None = None,
    optional: bool = False
) -> None
```

Declarative specification of one boosting stage.

Source: [`python/mboostrs/staged.py` lines 1112-1126](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1112-L1126)
