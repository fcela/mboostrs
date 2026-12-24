# `TermReport`

Defined in `mboostrs.explore`; exported as `mboostrs.results.TermReport`.


*Class*

```python
TermReport(
    formula: str,
    response: str,
    baseline: float,
    score: str = 'family',
    fits: int = 0,
    contributions: list = <factory>,
    shapes: list = <factory>,
    levels: dict = <factory>,
    groups: tuple = (),
    candidates: int = 0
) -> None
```

Held-out contribution and alternative-shape scores for each term.

Source: [`python/mboostrs/explore.py` lines 2127-2174](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/explore.py#L2127-L2174)

## Members

| Member | Kind | Summary |
|---|---|---|
| `to_dict` | Method | A JSON-safe record of what each term is worth, and in what shape. |

(termreport-to_dict)=
## `TermReport.to_dict`

*Method* of `TermReport`

```python
TermReport.to_dict(*, include_arrays=False)
```

A JSON-safe record of what each term is worth, and in what shape.

Source: [`python/mboostrs/explore.py` lines 2172-2174](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/explore.py#L2172-L2174)
