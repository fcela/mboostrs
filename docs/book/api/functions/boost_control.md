# `boost_control`

Defined in `mboostrs._control`; exported as `mboostrs.boost_control`.


*Function*

```python
boost_control(
    mstop: int = 100,
    nu: float = 0.1,
    risk: str = 'inbag',
    trace: bool = False,
    step: str = 'auto',
    step_iterations: int = 4,
    selection: str = 'inbag',
    selection_folds: int = 5,
    selection_seed: int | None = None
) -> BoostControl
```

The control record a fitting function takes.

`boost_control(100, 0.1)` is the default: a hundred iterations at a
step length of a tenth. See `BoostControl` for what each field
means and how to choose it.

`mstop` must be at least 1, `nu` in `(0, 1]`, and `risk` one of
`"inbag"`, `"oobag"`, `"none"`. `step` must be `"auto"`,
`"fixed"` or `"line_search"`, and `step_iterations` at least 1. `selection` must be
`"inbag"`, `"oob"` or `"cv"`, `selection_folds` at least 2, and
`selection_seed` `None` or a non-negative integer below `2**64`.

**Base-learner selection.** At every iteration each candidate base
learner is fitted to the current negative gradient, and the learner whose
fit leaves the smallest weighted squared error is selected; the model then
moves by `nu` times that learner's fit. `selection` sets which rows the
squared error is measured on.

- `"inbag"` (default, R `mboost`'s rule) measures it on the rows the
  candidate was fitted to.
- `"oob"` splits the rows with positive weight into `selection_folds`
  folds once. At each iteration it draws one fold at random, fits every
  candidate on the other folds, and measures the error of its prediction
  on the drawn fold.
- `"cv"` does the same for every fold at every iteration and sums the
  errors: `selection_folds` times the cost of `"oob"`, with no
  iteration-to-iteration randomness in the choice.

The gradient a fold is scored against comes from a copy of the model
that never saw that fold: it starts at the same offset and, at every
iteration, moves by the selected learner's fit on the other folds. The
full model cannot be used for this, because it has already fitted part
of the held-out rows' noise along every learner it selected, which makes
those learners look worse out of fold than an unused learner of pure
noise. Under every rule the update applied to the model is the selected
learner fitted on all rows, so only the choice of learner is made out of
sample.

The out-of-fold rules remove a bias of the in-sample rule. A learner with
more effective degrees of freedom -- a tensor-product surface, a
factor with many levels, a spline with a large `df` -- fits part of the
gradient's noise, so its in-sample error is smaller even when it captures
no more signal. The in-sample rule therefore selects flexible learners
too often and lets terms with no effect enter the model (Hofner, Mayr,
Robinzonov and Schmid 2011, "A framework for unbiased model selection
based on boosting", *Journal of Computational and Graphical Statistics*
20(4)). Measured on rows a candidate did not see, fitted noise raises the
error instead of lowering it, so learners compete on the signal they
predict. Drawing one fold per iteration under `"oob"` is the selection
counterpart of stochastic gradient boosting, which fits each iteration on
a random subsample of the rows (Friedman 2002, "Stochastic gradient
boosting", *Computational Statistics & Data Analysis* 38(4)).

One fold is a noisy score. While the gradient still holds signal the
learner that carries it wins; once the signal is fitted, `"oob"`
chooses among learners that carry none nearly at random, so a noise
term can still collect a sizeable share of the late iterations. On
`y = sin(2 pi x1) + noise` (600 rows, 200 iterations) with
`bbs(x1, df=4)`, a centered `bbs(x1) %X% bbs(x2)` tensor and
`bbs(x3, df=4)`, the tensor was selected in 80% of the iterations
under `"inbag"`, 24% under `"oob"` and 2% under `"cv"`, and
`bbs(x3)` in 6%, 26% and 2%. Use `"cv"` when the selection
frequencies themselves are of interest.

Each learner factorizes its penalized normal equations once per fold
complement before the first iteration, so an `"oob"` iteration costs
about one extra solve and one prediction per candidate. These rules run
on the general fitting route; the Gaussian covariance shortcut, which
selects by in-sample identities, is not used. For distributional models
(`gamboostLSS`) the rule chooses the learner within each parameter;
with `method="noncyclic"` the parameter to update is also chosen by
the out-of-fold risk its update reaches on the held-out rows. Trees are
fitted on the fold complement like every other learner. A fitted
model's `execution_report()` lists, per iteration, the fold that was
scored (`selection_fold`; `None` under `"cv"`) and the selected
learner's out-of-fold criterion (`selection_criterion`). Growing such
a model past its `mstop` refits it from the start.

**Parameters**

- `mstop` (int, default 100): Number of boosting iterations; at least 1.
- `nu` (float, default 0.1): Step length in `(0, 1]`.
- `risk` ({"inbag", "oobag", "none"}, default "inbag"): Which risk the recorded path holds.
- `trace` (bool, default False): Print the risk at each iteration to stderr.
- `step` ({"auto", "fixed", "line_search"}, default "auto"): Step-length rule; see `BoostControl`.
- `step_iterations` (int, default 4): Golden-section steps per iteration under `step="line_search"`;
  at least 1.
- `selection` ({"inbag", "oob", "cv"}, default "inbag"): Which rows a candidate learner's error is measured on when choosing
  the learner of each iteration (described above).
- `selection_folds` (int, default 5): Number of folds for `"oob"` and `"cv"`; at least 2 and at most
  the number of rows with positive weight.
- `selection_seed` (int or None, default None): Seed of the fold partition and of the per-iteration fold draw. With
  `None` a seed is drawn and stored in the returned control, so a fit
  is reproducible from its control. Ignored under `"inbag"`.

**Returns**

BoostControl
    Named tuple with the fields above.

**Raises**

- `ValueError`: If any argument is outside the ranges above (`mstop`, `nu` and
`risk` are checked by the Rust constructor).

Source: [`python/mboostrs/_control.py` lines 108-256](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/_control.py#L108-L256)
