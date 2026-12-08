# `autofit`

Defined in `mboostrs.staged`; exported as `mboostrs.autofit`.


*Function*

```python
autofit(
    data: Any,
    target: str,
    family: str | typing.Any = 'auto',
    surrogate: str | typing.Any = 'auto',
    folds: int | mboostrs.folds.FoldScheme = 5,
    groups: str | collections.abc.Sequence[str] | None = None,
    time: str | None = None,
    seed: int = 0,
    radial_kernel: str = 'matern32',
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_pairs: int = 6,
    max_mstop: int = 4000,
    nu: float = 0.1,
    gate: str | float | None = 'cv'
) -> StagedBoostModel
```

Automatically discover structure, select family, and fit a CV-gated `StagedBoostModel`.

Integrates grouped cross-validation (`groups=` with `brandom` random
intercepts), rolling-origin temporal validation (`time=`), and statistical
family selection (`family="auto"` choosing among `Binomial`, `Gaussian`,
`Poisson`, `NBinomial`, and `GammaReg` on held-out OOF log-likelihood).

Supports both surrogate-guided specification discovery (e.g. `onceover_kumo`)
and a pure-`mboostrs` CPU fallback:

- `surrogate="auto"` *(default)*: uses `onceover_kumo` when installed and
  eligible ($p \le 500$), otherwise falls back cleanly to `surrogate="none"`.
- `surrogate="kumo"`: requires `onceover_kumo` and runs
  `discover_dgp_spec` to construct `main -> pairs -> surface -> tree`.
- `surrogate=<KumoModel or DgpSpec>`: reuses an already-loaded Kumo model
  or pre-computed DGP specification directly.
- `surrogate="none"`: pure-`mboostrs` 4-stage pipeline (auto-typed 1D
  main effects, empirical Stage-1 ARD weights, OOF-residual screened pairs,
  ARD Matérn-3/2 `brad`, and CV-gated residual `btree`).

**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `KeyError`
- `ValueError`
- `ImportError`

Source: [`python/mboostrs/staged.py` lines 2673-2904](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L2673-L2904)
