"""`boost_control`, as a named record rather than an anonymous 4-tuple.

The Rust binding returns `(mstop, nu, risk, trace)` and nothing says so:
``help(mb.boost_control)`` was empty, ``type(c)`` was `tuple`, and reading a
field meant knowing that `nu` is index 1. Passing it around, storing it on a
fitted model and comparing two of them all worked; understanding one did not.

:class:`BoostControl` is a `NamedTuple` over exactly those four values, so it
**is** a tuple: the bindings, the artifact format and every `control[0]` in
the codebase keep working unchanged, and `c.nu` now reads as what it is.
`boost_control()` validates through the Rust constructor first -- that is
where `mstop >= 1` and `0 < nu <= 1` are enforced, and duplicating the rules
here would be a second place for them to drift.
"""

from __future__ import annotations

import secrets
from typing import Any, NamedTuple

from mboostrs._rust import boost_control as _rust_boost_control

#: The base-learner selection rules `boost_control(selection=...)` accepts.
SELECTION_RULES = ("inbag", "oob", "cv")

__all__ = ["SELECTION_RULES", "BoostControl", "as_control", "boost_control",
           "step_kwargs"]


class BoostControl(NamedTuple):
    """How long to boost, and how far each step goes.

    Attributes
    ----------
    mstop : int
        Iterations to run. Each one selects a single base-learner and adds
        `nu` times its fit. Small values may leave the path underfit, while
        large values may continue fitting noise. Choose it with `cvrisk`.
    nu : float
        The step length, between 0 and 1. Smaller steps make each update
        smaller and usually require more iterations; they do not guarantee a
        better fit. The default is 0.1.
    risk : {"inbag", "oobag", "none"}
        Which risk the path records. `"inbag"` is the fitted sample's own
        risk, which is what `mboost` stores and what the reported path means.
    trace : bool
        Print the risk at each iteration to stderr while fitting.
    step : {"auto", "fixed", "line_search"}
        How the step length is chosen after the winning learner is selected.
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
    step_iterations : int, default 4
        Golden-section refinement steps per boosting iteration under
        `step="line_search"`. The grid has already bracketed the minimum, so
        small values suffice.
    selection : {"inbag", "oob", "cv"}, default "inbag"
        How each iteration chooses its base learner; see
        :func:`boost_control`.
    selection_folds : int, default 5
        Number of folds the out-of-fold selection rules use.
    selection_seed : int or None
        Seed of the fold partition and of the per-iteration fold draw. A
        control built with ``selection_seed=None`` under ``"oob"`` or
        ``"cv"`` holds the seed drawn for it, so the fitted model records the
        seed that reproduces it.
    """

    mstop: int
    nu: float
    risk: str
    trace: bool
    step: str = "fixed"
    step_iterations: int = 4
    selection: str = "inbag"
    selection_folds: int = 5
    selection_seed: int | None = None

    def describe(self) -> str:
        """One-line text description of the control.

        Returns
        -------
        str
            For example ``"100 iterations at nu=0.1, risk='inbag'"``; the step
            rule is appended when it is not ``"auto"``.
        """
        step = "" if self.step == "auto" else f", step={self.step!r}"
        selection = getattr(self, "selection", "inbag")
        chosen = ("" if selection == "inbag" else
                  f", selection={selection!r} with {self.selection_folds} folds "
                  f"(seed {self.selection_seed})")
        return (f"{self.mstop} iterations at nu={self.nu:g}, "
                f"risk={self.risk!r}" + (", tracing" if self.trace else "")
                + step + chosen)


def boost_control(mstop: int = 100, nu: float = 0.1, risk: str = "inbag",
                  trace: bool = False, step: str = "auto",
                  step_iterations: int = 4, selection: str = "inbag",
                  selection_folds: int = 5,
                  selection_seed: int | None = None) -> BoostControl:
    """The control record a fitting function takes.

    ``boost_control(100, 0.1)`` is the default: a hundred iterations at a
    step length of a tenth. See :class:`BoostControl` for what each field
    means and how to choose it.

    `mstop` must be at least 1, `nu` in `(0, 1]`, and `risk` one of
    `"inbag"`, `"oobag"`, `"none"`. `step` must be `"auto"`,
    `"fixed"` or `"line_search"`, and `step_iterations` at least 1. `selection` must be
    `"inbag"`, `"oob"` or `"cv"`, `selection_folds` at least 2, and
    `selection_seed` `None` or a non-negative integer below ``2**64``.

    **Base-learner selection.** At every iteration each candidate base
    learner is fitted to the current negative gradient, and the learner whose
    fit leaves the smallest weighted squared error is selected; the model then
    moves by `nu` times that learner's fit. `selection` sets which rows the
    squared error is measured on.

    - ``"inbag"`` (default, R ``mboost``'s rule) measures it on the rows the
      candidate was fitted to.
    - ``"oob"`` splits the rows with positive weight into `selection_folds`
      folds once. At each iteration it draws one fold at random, fits every
      candidate on the other folds, and measures the error of its prediction
      on the drawn fold.
    - ``"cv"`` does the same for every fold at every iteration and sums the
      errors: `selection_folds` times the cost of ``"oob"``, with no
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
    predict. Drawing one fold per iteration under ``"oob"`` is the selection
    counterpart of stochastic gradient boosting, which fits each iteration on
    a random subsample of the rows (Friedman 2002, "Stochastic gradient
    boosting", *Computational Statistics & Data Analysis* 38(4)).

    One fold is a noisy score. While the gradient still holds signal the
    learner that carries it wins; once the signal is fitted, ``"oob"``
    chooses among learners that carry none nearly at random, so a noise
    term can still collect a sizeable share of the late iterations. On
    ``y = sin(2 pi x1) + noise`` (600 rows, 200 iterations) with
    ``bbs(x1, df=4)``, a centered ``bbs(x1) %X% bbs(x2)`` tensor and
    ``bbs(x3, df=4)``, the tensor was selected in 80% of the iterations
    under ``"inbag"``, 24% under ``"oob"`` and 2% under ``"cv"``, and
    ``bbs(x3)`` in 6%, 26% and 2%. Use ``"cv"`` when the selection
    frequencies themselves are of interest.

    Each learner factorizes its penalized normal equations once per fold
    complement before the first iteration, so an ``"oob"`` iteration costs
    about one extra solve and one prediction per candidate. These rules run
    on the general fitting route; the Gaussian covariance shortcut, which
    selects by in-sample identities, is not used. For distributional models
    (``gamboostLSS``) the rule chooses the learner within each parameter;
    with ``method="noncyclic"`` the parameter to update is also chosen by
    the out-of-fold risk its update reaches on the held-out rows. Trees are
    fitted on the fold complement like every other learner. A fitted
    model's ``execution_report()`` lists, per iteration, the fold that was
    scored (``selection_fold``; ``None`` under ``"cv"``) and the selected
    learner's out-of-fold criterion (``selection_criterion``). Growing such
    a model past its `mstop` refits it from the start.

    Parameters
    ----------
    mstop : int, default 100
        Number of boosting iterations; at least 1.
    nu : float, default 0.1
        Step length in ``(0, 1]``.
    risk : {"inbag", "oobag", "none"}, default "inbag"
        Which risk the recorded path holds.
    trace : bool, default False
        Print the risk at each iteration to stderr.
    step : {"auto", "fixed", "line_search"}, default "auto"
        Step-length rule; see :class:`BoostControl`.
    step_iterations : int, default 4
        Golden-section steps per iteration under ``step="line_search"``;
        at least 1.
    selection : {"inbag", "oob", "cv"}, default "inbag"
        Which rows a candidate learner's error is measured on when choosing
        the learner of each iteration (described above).
    selection_folds : int, default 5
        Number of folds for ``"oob"`` and ``"cv"``; at least 2 and at most
        the number of rows with positive weight.
    selection_seed : int or None, default None
        Seed of the fold partition and of the per-iteration fold draw. With
        ``None`` a seed is drawn and stored in the returned control, so a fit
        is reproducible from its control. Ignored under ``"inbag"``.

    Returns
    -------
    BoostControl
        Named tuple with the fields above.

    Raises
    ------
    ValueError
        If any argument is outside the ranges above (``mstop``, ``nu`` and
        ``risk`` are checked by the Rust constructor).
    """
    control = BoostControl(*_rust_boost_control(mstop, nu, risk, trace))
    if step not in ("auto", "fixed", "line_search"):
        raise ValueError(
            f"step must be 'auto', 'fixed' or 'line_search', got {step!r}")
    if not isinstance(step_iterations, int) or isinstance(step_iterations, bool):
        raise ValueError(
            f"step_iterations must be an integer, got {step_iterations!r}")
    if step_iterations < 1:
        raise ValueError(
            f"step_iterations must be at least 1, got {step_iterations}")
    if selection not in SELECTION_RULES:
        raise ValueError(
            f"selection must be 'inbag', 'oob' or 'cv', got {selection!r}")
    if (not isinstance(selection_folds, int) or isinstance(selection_folds, bool)
            or selection_folds < 2):
        raise ValueError(
            f"selection_folds must be an integer of at least 2, got "
            f"{selection_folds!r}")
    if selection_seed is not None and (
            not isinstance(selection_seed, int) or isinstance(selection_seed, bool)
            or not 0 <= selection_seed < 2**64):
        raise ValueError(
            f"selection_seed must be None or an integer in [0, 2**64), got "
            f"{selection_seed!r}")
    if selection_seed is None and selection != "inbag":
        selection_seed = secrets.randbits(63)
    return control._replace(step=step, step_iterations=step_iterations,
                            selection=selection, selection_folds=selection_folds,
                            selection_seed=selection_seed)


def as_control(control: BoostControl | tuple[Any, ...]) -> BoostControl:
    """A control record, accepting the bare tuple forms callers may pass.

    A 4-tuple (or the 2-tuple a fitting function has already normalized)
    becomes a record with the step rule at its default; a record passes
    through unchanged, so its rule survives every rebuild.
    """
    if isinstance(control, BoostControl):
        return control
    return BoostControl(*control)


def step_kwargs(control: BoostControl | tuple[Any, ...]) -> dict[str, Any]:
    """Keyword arguments carrying a control's step and selection rules to a
    binding call.

    `getattr` defaults keep controls written before these rules existed --
    shorter tuples from hand-built code, records saved by older versions --
    reading as the classic fixed step and in-sample selection.
    """
    return {
        "step": getattr(control, "step", "fixed"),
        "step_iterations": getattr(control, "step_iterations", 4),
        "selection": getattr(control, "selection", "inbag"),
        "selection_folds": getattr(control, "selection_folds", 5),
        "selection_seed": getattr(control, "selection_seed", None),
    }
