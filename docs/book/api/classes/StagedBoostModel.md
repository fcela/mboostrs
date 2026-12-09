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
    retain_fold_models: bool = False,
    copula_warp: typing.Any | None = None,
    _raw_data: polars.dataframe.frame.DataFrame | None = None,
    _data: polars.dataframe.frame.DataFrame | None = None,
    _y: numpy.ndarray | None = None,
    _weights: numpy.ndarray | None = None,
    _fold_splits: tuple[tuple[numpy.ndarray, numpy.ndarray], ...] | None = None,
    _eta_full: numpy.ndarray | None = None,
    _fold_eta: numpy.ndarray | None = None,
    _fold_null_offsets: numpy.ndarray | None = None,
    _frozen: bool = False
) -> None
```

Immutable multi-stage boosted model with exact fold-local OOF CV.

Every `boost` call returns a new `StagedBoostModel` leaving the
receiver unchanged, so branching and notebook re-runs are safe.

Source: [`python/mboostrs/staged.py` lines 734-1604](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L734-L1604)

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
| `predict_uncertainty` | Method | Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty. |
| `predict_cov` | Method | Joint ``(n_new, n_new)`` link/latent predictive covariance matrix. |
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

Source: [`python/mboostrs/staged.py` lines 807-809](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L807-L809)

(stagedboostmodel-active_stages)=
## `StagedBoostModel.active_stages`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.active_stages  # -> list[FittedStage]
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 811-813](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L811-L813)

(stagedboostmodel-cv_risk)=
## `StagedBoostModel.cv_risk`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.cv_risk  # -> float
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 815-820](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L815-L820)

(stagedboostmodel-recipe)=
## `StagedBoostModel.recipe`

*Property* of `StagedBoostModel`

```python
StagedBoostModel.recipe  # -> list[StageSpec]
```

Pure declarative stage specs reusable across datasets or CV splits.

Source: [`python/mboostrs/staged.py` lines 822-825](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L822-L825)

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

Source: [`python/mboostrs/staged.py` lines 846-891](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L846-L891)

(stagedboostmodel-freeze)=
## `StagedBoostModel.freeze`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.freeze() -> StagedBoostModel
```

Drop training data and fold offset caches for lightweight inference/storage.

Source: [`python/mboostrs/staged.py` lines 942-983](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L942-L983)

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

Source: [`python/mboostrs/staged.py` lines 985-1024](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L985-L1024)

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

Source: [`python/mboostrs/staged.py` lines 1026-1322](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1026-L1322)

(stagedboostmodel-decompose)=
## `StagedBoostModel.decompose`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.decompose(newdata: Any) -> DataFrame
```

Per-row link contribution of intercept and each stage, plus total eta & response.

Source: [`python/mboostrs/staged.py` lines 1371-1403](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1371-L1403)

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

Source: [`python/mboostrs/staged.py` lines 1405-1410](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1405-L1410)

(stagedboostmodel-predict_uncertainty)=
## `StagedBoostModel.predict_uncertainty`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict_uncertainty(
    newdata: Any,
    level: float = 0.9,
    method: str = 'auto',
    aleatoric: str = 'homoscedastic',
    corrected: bool = True,
    distribution: str = 't',
    conformal: bool = True,
    decompose_epistemic: bool = False,
    check_misspecification: bool = False,
    output: str = 'auto'
) -> Any
```

Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty.

Returns a frame with `mean`, `std`, `epistemic`, `aleatoric`,
`epistemic_share`, `mean_lower`, `mean_upper`, `pred_lower`,
`pred_upper`, and `outside_range`, satisfying the exact variance
identity `std**2 == epistemic**2 + aleatoric**2`.

- `method="reml"` computes the Bayesian penalized-spline / `brad`
  GP posterior covariance over active smooth stages.
- `method="fold_ensemble"` (requires `retain_fold_models=True`)
  computes the jackknife-corrected epistemic variance across the `K`
  retained fold models, capturing variable-selection and tree-split
  uncertainty when Stage-4 `btree` is active.
- `method="auto"` picks `"fold_ensemble"` when fold models are
  retained and a tree stage is active, and `"reml"` otherwise.
- `conformal=True` (default) applies locally weighted (studentized)
  OOF conformal calibration to `pred_lower` / `pred_upper`.
- `decompose_epistemic=True` appends per-stage epistemic variance
  columns (`epi_var::stage_<name>`).

Source: [`python/mboostrs/staged.py` lines 1412-1460](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1412-L1460)

(stagedboostmodel-predict_cov)=
## `StagedBoostModel.predict_cov`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.predict_cov(
    newdata: Any,
    method: str = 'auto',
    corrected: bool = True,
    include_aleatoric: bool = False,
    aleatoric: str = 'homoscedastic'
) -> ndarray
```

Joint `(n_new, n_new)` link/latent predictive covariance matrix.

Source: [`python/mboostrs/staged.py` lines 1462-1481](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1462-L1481)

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

Source: [`python/mboostrs/staged.py` lines 1483-1503](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1483-L1503)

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

Source: [`python/mboostrs/staged.py` lines 1505-1532](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1505-L1532)

(stagedboostmodel-stage_shares)=
## `StagedBoostModel.stage_shares`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.stage_shares(newdata: typing.Any | None = None) -> dict[str, float]
```

Fraction of total link-predictor variance contributed by each stage.

Source: [`python/mboostrs/staged.py` lines 1534-1544](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1534-L1544)

(stagedboostmodel-summary_frame)=
## `StagedBoostModel.summary_frame`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary_frame() -> DataFrame
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1546-1564](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1546-L1564)

(stagedboostmodel-summary)=
## `StagedBoostModel.summary`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.summary() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1566-1598](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1566-L1598)

(stagedboostmodel-digest)=
## `StagedBoostModel.digest`

*Method* of `StagedBoostModel`

```python
StagedBoostModel.digest() -> str
```

*No description in the docstring.*

Source: [`python/mboostrs/staged.py` lines 1600-1601](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1600-L1601)
