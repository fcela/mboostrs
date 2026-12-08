# `StagedBoostModel`

Defined in `mboostrs.staged`; exported as `mboostrs.StagedBoostModel`.


*Class*

```python
StagedBoostModel(
    target: str,
    family: Any,
    folds: int,
    seed: int,
    na_action: str,
    extrapolation: str,
    unseen_levels: str,
    null_offset: float,
    null_cv_risk: float,
    stages: tuple[mboostrs.staged.FittedStage, ...],
    transform: collections.abc.Callable[[polars.dataframe.frame.DataFrame], polars.dataframe.frame.DataFrame] | None = None,
    positive_label: str | None = None,
    surrogate_used: str | None = None,
    surrogate_spec: Any = None,
    groups: tuple[str, ...] = (),
    time: str | None = None,
    fold_scheme: mboostrs.folds.FoldScheme | None = None,
    fold_label: str | None = None,
    family_evidence: mboostrs.staged.FamilySelectionEvidence | None = None,
    _raw_data: polars.dataframe.frame.DataFrame | None = None,
    _data: polars.dataframe.frame.DataFrame | None = None,
    _y: numpy.ndarray | None = None,
    _weights: numpy.ndarray | None = None,
    _fold_splits: tuple[tuple[numpy.ndarray, numpy.ndarray], ...] | None = None,
    _eta_full: numpy.ndarray | None = None,
    _fold_eta: numpy.ndarray | None = None,
    _frozen: bool = False
) -> None
```

Immutable multi-stage boosted model with exact fold-local OOF CV.

Every `boost` call returns a new `StagedBoostModel` leaving the
receiver unchanged, so branching and notebook re-runs are safe.

Source: [`python/mboostrs/staged.py` lines 721-1478](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L721-L1478)

## Members

| Member | Kind | Summary |
|---|---|---|
| `stage_names` | Property |  |
| `active_stages` | Property |  |
| `cv_risk` | Property |  |
| `recipe` | Property | Pure declarative stage specs reusable across datasets or CV splits. |
| `drop` | Method | Return a model with the named stage removed. |
| `freeze` | Method | Drop training data and fold offset caches for lightweight inference/storage. |
| `refit` | Method | Replay this model's stage recipe cleanly on a new training dataset. |
| `boost` | Method | Add one boosting stage on top of the current model's fold-local OOF offsets. |
| `decompose` | Method | Per-row link contribution of intercept and each stage, plus total eta & response. |
| `predict` | Method | Predict on ``newdata`` (automatically replaying ``transform=`` if attached). |
| `oof_predictions` | Method | Out-of-fold training predictions from the active stage chain. |
| `residuals` | Method | Residuals ``y - pred`` on training data (in-sample or OOF) or ``newdata``. |
| `stage_shares` | Method | Fraction of total link-predictor variance contributed by each stage. |
| `summary_frame` | Method |  |
| `summary` | Method |  |
| `digest` | Method |  |

(stagedboostmodel-stage_names)=
## `StagedBoostModel.stage_names`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.stage_names  # -> list[str]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 788-790](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L788-L790)

(stagedboostmodel-active_stages)=
## `StagedBoostModel.active_stages`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.active_stages  # -> list[FittedStage]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 792-794](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L792-L794)

(stagedboostmodel-cv_risk)=
## `StagedBoostModel.cv_risk`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.cv_risk  # -> float
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 796-801](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L796-L801)

(stagedboostmodel-recipe)=
## `StagedBoostModel.recipe`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.recipe  # -> list[StageSpec]
```

Pure declarative stage specs reusable across datasets or CV splits.

Source: [`python/mboostrs/staged.py` lines 803-806](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L803-L806)

(stagedboostmodel-drop)=
## `StagedBoostModel.drop`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.drop(name: str) -> StagedBoostModel
```

Return a model with the named stage removed.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 827-870](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L827-L870)

(stagedboostmodel-freeze)=
## `StagedBoostModel.freeze`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.freeze() -> StagedBoostModel
```

Drop training data and fold offset caches for lightweight inference/storage.

Source: [`python/mboostrs/staged.py` lines 918-941](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L918-L941)

(stagedboostmodel-refit)=
## `StagedBoostModel.refit`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.refit(
    new_data: Any,
    weights: numpy.ndarray | None = None
) -> StagedBoostModel
```

Replay this model's stage recipe cleanly on a new training dataset.

Source: [`python/mboostrs/staged.py` lines 943-980](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L943-L980)

(stagedboostmodel-boost)=
## `StagedBoostModel.boost`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.boost(
    formula: str,
    name: str | None = None,
    mstop: int | None = None,
    start_mstop: int = 200,
    max_mstop: int = 2000,
    nu: float = 0.1,
    gate: str | float | None = 'cv',
    env: dict[str, typing.Any] | None = None
) -> StagedBoostModel
```

Add one boosting stage on top of the current model's fold-local OOF offsets.

Returns a new `StagedBoostModel`; the receiver is not mutated.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `RuntimeError`
- `ValueError`

Source: [`python/mboostrs/staged.py` lines 982-1276](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L982-L1276)

(stagedboostmodel-decompose)=
## `StagedBoostModel.decompose`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.decompose(newdata: Any) -> DataFrame
```

Per-row link contribution of intercept and each stage, plus total eta & response.

Source: [`python/mboostrs/staged.py` lines 1322-1351](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1322-L1351)

(stagedboostmodel-predict)=
## `StagedBoostModel.predict`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict(newdata: Any, *, type: str = 'response') -> ndarray
```

Predict on `newdata` (automatically replaying `transform=` if attached).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/staged.py` lines 1353-1358](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1353-L1358)

(stagedboostmodel-oof_predictions)=
## `StagedBoostModel.oof_predictions`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.oof_predictions(*, type: str = 'response') -> ndarray
```

Out-of-fold training predictions from the active stage chain.

For rolling-origin folds (`time=`), rows in the initial training
window that were never held out carry `NaN`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1360-1377](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1360-L1377)

(stagedboostmodel-residuals)=
## `StagedBoostModel.residuals`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.residuals(
    newdata: typing.Any | None = None,
    type: str = 'response',
    oof: bool = False
) -> ndarray
```

Residuals `y - pred` on training data (in-sample or OOF) or `newdata`.

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`
- `RuntimeError`

Source: [`python/mboostrs/staged.py` lines 1379-1406](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1379-L1406)

(stagedboostmodel-stage_shares)=
## `StagedBoostModel.stage_shares`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.stage_shares(newdata: typing.Any | None = None) -> dict[str, float]
```

Fraction of total link-predictor variance contributed by each stage.

Source: [`python/mboostrs/staged.py` lines 1408-1418](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1408-L1418)

(stagedboostmodel-summary_frame)=
## `StagedBoostModel.summary_frame`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary_frame() -> DataFrame
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1420-1438](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1420-L1438)

(stagedboostmodel-summary)=
## `StagedBoostModel.summary`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1440-1472](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1440-L1472)

(stagedboostmodel-digest)=
## `StagedBoostModel.digest`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1474-1475](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1474-L1475)
