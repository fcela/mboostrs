# `ExecutionReport`

Defined in `mboostrs.report`; exported as `mboostrs.ExecutionReport`.


*Class*

```python
ExecutionReport(
    schema_version: int,
    instrumentation: str,
    route: str,
    n_observations: int,
    n_learners: int,
    total_basis_columns: int,
    requested_mstop: int,
    completed_mstop: int,
    effective_threads: int,
    gram_eligible: bool,
    fallback_reasons: tuple[str, ...] = (),
    scalar_learner_count: int = 0,
    block_learner_count: int = 0,
    tree_learner_count: int = 0,
    cholesky_solver_count: int = 0,
    lu_solver_count: int = 0,
    regularized_solver_count: int = 0,
    max_solver_jitter: float | None = None,
    factor_cache_bytes: int = 0,
    retained_learner_bytes: int = 0,
    gram_cache_bytes: int = 0,
    calibration_count: int = 0,
    tie_selection_count: int = 0,
    component_subsample_iterations: int = 0,
    calibration_converged_count: int = 0,
    calibration_limit_count: int = 0,
    calibration_failure_count: int = 0,
    nonfinite_candidate_fallbacks: int = 0,
    selection_fold: tuple[int | None, ...] = (),
    selection_criterion: tuple[float, ...] = (),
    setup_ns: int | None = None,
    basis_ns: int | None = None,
    factorization_ns: int | None = None,
    cross_gram_ns: int | None = None,
    iteration_ns: int | None = None,
    reconstruction_ns: int | None = None,
    binding_ns: int | None = None,
    total_ns: int | None = None
) -> None
```

Versioned summary of the numerical route used by a fitted model.

Timing fields are deliberately excluded from equality comparisons so two
otherwise identical fits compare equal across machines and repeated runs.
`total_ns` measures the Rust core fit. `basis_ns` and
`factorization_ns` split learner preparation, while `binding_ns`
measures the remaining frontend conversion; these intervals are exclusive.
Route-specific phases that do not run are `None`.

Under an out-of-fold selection rule (`boost_control(selection="oob")`
or `"cv"`), `selection_fold` holds the fold each iteration scored its
candidate learners on (`None` under `"cv"`, which scores every fold)
and `selection_criterion` the selected learner's out-of-fold
criterion: the weighted squared error of its held-out prediction of the
negative gradient, or, for a non-cyclic distributional fit, the
held-out risk its update reaches. One entry per iteration (per parameter
update for a distributional fit); both are empty under `"inbag"`.

Source: [`python/mboostrs/report.py` lines 180-330](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/report.py#L180-L330)

## Members

| Member | Kind | Summary |
|---|---|---|
| `from_mapping` | Method |  |
| `to_dict` | Method | Return a JSON-serializable dictionary. |
| `for_mstop` | Method | Return report metadata adjusted for a sliced model. |
| `format_text` | Method | Render a compact, human-readable view of the stable report fields. |

(executionreport-from_mapping)=
## `ExecutionReport.from_mapping`

*Method* of `ExecutionReport`

```python
ExecutionReport.from_mapping(
    value: collections.abc.Mapping[str, typing.Any]
) -> ExecutionReport
```

*No description in the docstring.*

Source: [`python/mboostrs/report.py` lines 240-249](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/report.py#L240-L249)

(executionreport-to_dict)=
## `ExecutionReport.to_dict`

*Method* of `ExecutionReport`

```python
ExecutionReport.to_dict(*, include_arrays: bool = False) -> dict[str, Any]
```

Return a JSON-serializable dictionary.

`include_arrays` is accepted for the uniform export signature; the
per-iteration selection record is always included.

Source: [`python/mboostrs/report.py` lines 251-261](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/report.py#L251-L261)

(executionreport-for_mstop)=
## `ExecutionReport.for_mstop`

*Method* of `ExecutionReport`

```python
ExecutionReport.for_mstop(completed_mstop: int) -> ExecutionReport
```

Return report metadata adjusted for a sliced model.

Source: [`python/mboostrs/report.py` lines 263-270](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/report.py#L263-L270)

(executionreport-format_text)=
## `ExecutionReport.format_text`

*Method* of `ExecutionReport`

```python
ExecutionReport.format_text() -> str
```

Render a compact, human-readable view of the stable report fields.

Source: [`python/mboostrs/report.py` lines 272-320](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/report.py#L272-L320)
