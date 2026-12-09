# `stages_from_spec`

Defined in `mboostrs.staged`; exported as `mboostrs.stages_from_spec`.


*Function*

```python
stages_from_spec(
    spec: Any,
    radial_kernel: str = 'matern32',
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_tree_features: int = 24,
    is_binary: bool = False,
    seed: int = 0
) -> tuple[list[tuple[str, str, dict[str, Any] | None]], dict[str, float]]
```

Decompose a DGP specification (e.g. `onceover_kumo.DgpSpec`) into stages.

Source: [`python/mboostrs/staged.py` lines 1599-1707](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/staged.py#L1599-L1707)
