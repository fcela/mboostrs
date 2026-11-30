# `family_capabilities`

Defined in `mboostrs.capabilities`; exported as `mboostrs.family_capabilities`.


*Function*

```python
family_capabilities(*, as_frame: bool = True, output: str | None = None) -> Any
```

Return family support and evidence rows for both frontends.

The legacy yes/no columns remain for compatibility. The
`python_*_status` and `r_*_status` columns are derived from the
validation records: `verified` (compared with an outside reference at
the mboostrs defaults), `verified-reference-settings` (compared at the R
values of the settings in `mboostrs._reference_settings`),
`intentional-deviation`, `smoke` (tested without an outside
reference), `unsupported` or `unverified` (no record).

Source: [`python/mboostrs/capabilities.py` lines 99-111](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/capabilities.py#L99-L111)
