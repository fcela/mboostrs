# `BoostControl`

Defined in `mboostrs._control`; exported as `mboostrs.BoostControl`.


*Class*

```python
BoostControl(
    mstop: ForwardRef('int'),
    nu: ForwardRef('float'),
    risk: ForwardRef('str'),
    trace: ForwardRef('bool'),
    step: ForwardRef('str') = 'fixed',
    step_iterations: ForwardRef('int') = 4,
    selection: ForwardRef('str') = 'inbag',
    selection_folds: ForwardRef('int') = 5,
    selection_seed: ForwardRef('int | None') = None
)
```

How long to boost, and how far each step goes.

**Attributes**

- `mstop` (int): Iterations to run. Each one selects a single base-learner and adds
  `nu` times its fit. Small values may leave the path underfit, while
  large values may continue fitting noise. Choose it with `cvrisk`.
- `nu` (float): The step length, between 0 and 1. Smaller steps make each update
  smaller and usually require more iterations; they do not guarantee a
  better fit. The default is 0.1.
- `risk` ({"inbag", "oobag", "none"}): Which risk the path records. `"inbag"` is the fitted sample's own
  risk, which is what `mboost` stores and what the reported path means.
- `trace` (bool): Print the risk at each iteration to stderr while fitting.
- `step` ({"auto", "fixed", "line_search"}): How the step length is chosen after the winning learner is selected.
  `boost_control` sets `"auto"`: the constant step of `"fixed"`, except
  in a Poisson fit where that step would raise the training loss; there
  the line search sets it. A Poisson gradient is on the count scale, so
  with large counts the constant step overshoots and the path diverges.
  `"fixed"` takes the classic constant step `nu * h` that `mboost` uses.
  `"line_search"` first finds the multiple `rho` of the winner's
  direction that minimizes the training loss, then takes `nu * rho * h`:
  `nu` becomes a fraction of the loss-optimal step, so its meaning no
  longer depends on the response scale. This removes the divergence a
  fixed step suffers on large-count Poisson responses and the crawl it
  suffers at rare binary events. Selection is unchanged, and the
  squared-error families are bit-identical either way (their
  least-squares step is already optimal, `rho = 1`).
- `step_iterations` (int, default 4): Golden-section refinement steps per boosting iteration under
  `step="line_search"`. The grid has already bracketed the minimum, so
  small values suffice.
- `selection` ({"inbag", "oob", "cv"}, default "inbag"): How each iteration chooses its base learner; see
  `boost_control`.
- `selection_folds` (int, default 5): Number of folds the out-of-fold selection rules use.
- `selection_seed` (int or None): Seed of the fold partition and of the per-iteration fold draw. A
  control built with `selection_seed=None` under `"oob"` or
  `"cv"` holds the seed drawn for it, so the fitted model records the
  seed that reproduces it.

Source: [`python/mboostrs/_control.py` lines 30-105](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_control.py#L30-L105)

## Members

| Member | Kind | Summary |
|---|---|---|
| `describe` | Method | One-line text description of the control. |

(boostcontrol-describe)=
## `BoostControl.describe`

*Method* of `BoostControl`

```python
BoostControl.describe() -> str
```

One-line text description of the control.

**Returns**

str
    For example `"100 iterations at nu=0.1, risk='inbag'"`; the step
    rule is appended when it is not `"auto"`.

Source: [`python/mboostrs/_control.py` lines 89-105](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_control.py#L89-L105)
