# `ModelerResult`

Defined in `mboostrs.modeler`; exported as `mboostrs.ModelerResult`.


*Class*

```python
ModelerResult(
    spec: str,
    family: object,
    mstop: int,
    groups: tuple,
    transcript: mboostrs.modeler.Transcript,
    ledger: mboostrs.modeler.AssumptionLedger,
    refusals: list,
    fits: int,
    causal_result: object = None,
    trap_report: object = None,
    judgment_calls: int = 0,
    model: object = None,
    stop_reason: str = 'round_limit',
    locked_columns: tuple = (),
    budget_report: dict | None = None,
    action_evidence: tuple = (),
    parameters: dict | None = None,
    response: str | None = None
) -> None
```

Model and specification selected by the loop, with the decision record.

Source: [`python/mboostrs/modeler.py` lines 694-755](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/modeler.py#L694-L755)

## Members

| Member | Kind | Summary |
|---|---|---|
| `formula` | Property | The selected formula: one string, or with a distributional family |
| `to_dict` | Method | Editable specification and audit trail, excluding model internals. |

(modelerresult-formula)=
## `ModelerResult.formula`

*Property* of `ModelerResult`

```python
ModelerResult.formula
```

The selected formula: one string, or with a distributional family
the mapping of parameter to formula that `gamboostLSS` takes.

Source: [`python/mboostrs/modeler.py` lines 721-730](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/modeler.py#L721-L730)

(modelerresult-to_dict)=
## `ModelerResult.to_dict`

*Method* of `ModelerResult`

```python
ModelerResult.to_dict(*, include_arrays=False)
```

Editable specification and audit trail, excluding model internals.

Source: [`python/mboostrs/modeler.py` lines 732-750](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/modeler.py#L732-L750)
