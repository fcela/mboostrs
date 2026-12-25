# `predict_all`

Defined in `mboostrs.diagnostics`; exported as `mboostrs.predict_all`.


*Function*

```python
predict_all(
    model,
    newdata=None,
    type='link',
    mstop=None,
    include_response=True,
    output='auto',
    extrapolation='warn'
)
```

Return a table of fitted values (and response for in-sample).

For LSS models and `gamlss` fits, one column per parameter plus `y`.
For standard models, `gam` fits and `autofit` models, `fitted` plus
`y`. `mstop` applies to boosted models only. `extrapolation` is as in
the model's `predict`; a linear model has no range to check and ignores it.

Source: [`python/mboostrs/diagnostics.py` lines 118-157](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/diagnostics.py#L118-L157)
