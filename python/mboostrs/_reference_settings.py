"""Settings whose mboostrs default is chosen for accuracy rather than for R parity.

mboostrs takes its defaults from R ``mboost`` and ``gamboostLSS``, so a model
written for R gives the same fit here. It departs from them only where a
different default measured clearly better across many data sets:
distributional fits run on a rescaled response, so they no longer depend on
the units of the response; ``Quantile`` starts from the ``tau`` quantile with
a longer step; and ``btree`` grows a randomised symmetric tree. The R value of
each setting remains available, and passing it reproduces the R fit. A
comparison with R made at the R value is evidence for that value, not for the
mboostrs default.

`REFERENCE_SETTINGS` lists these settings. The capability page prints it, and
the test suite uses `note` and `recording` to check that every validation test
declares the settings it actually ran with: library code calls `note` where a
listed setting is resolved, and an evidence test records the calls and compares
them with its declaration. Outside a recording, `note` does nothing.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSetting:
    """One setting whose mboostrs default was chosen for accuracy, with the R value beside it."""

    #: The key a validation record uses in its ``settings``.
    name: str
    #: The objects the setting belongs to.
    applies_to: str
    #: The mboostrs default, as code.
    default: str
    #: The value that reproduces the R reference, as code.
    reference_value: str
    #: The R package and function it reproduces.
    reference: str


REFERENCE_SETTINGS: tuple[ReferenceSetting, ...] = (
    ReferenceSetting(
        name="response_scale",
        applies_to="distributional (LSS) families, Quantile, Laplace",
        default='response_scale="auto" (the fit runs on the response divided by a robust scale)',
        reference_value='response_scale="none" for LSS families; response_scale=None for Quantile and Laplace',
        reference="gamboostLSS and mboost, which boost on the response as given",
    ),
    ReferenceSetting(
        name="qoffset",
        applies_to="Quantile",
        default="qoffset=tau (the offset is the tau quantile)",
        reference_value="qoffset=0.5",
        reference="mboost QuantReg, whose offset is the median",
    ),
    ReferenceSetting(
        name="nu",
        applies_to="families with their own default step length (Quantile)",
        default="nu=0.3",
        reference_value="nu=0.1",
        reference="mboost boost_control()",
    ),
    ReferenceSetting(
        name="btree",
        applies_to="btree / Btree",
        default='preset="default": depth 6, symmetric growth, subsample 0.8, random_strength 0.5, lambda_leaf 3',
        reference_value='preset="mboost" (a ctree stump); preset="classic" is the earlier mboostrs stump',
        reference="mboost btree",
    ),
)

_lock = threading.Lock()
_active: dict[str, set[str]] | None = None


def note(name: str, value: object) -> None:
    """Record that a listed setting was resolved to a non-default value."""
    if _active is None:
        return
    with _lock:
        if _active is not None:
            _active.setdefault(name, set()).add(str(value))


@contextmanager
def recording():
    """Collect the `note` calls made inside the block, as name -> values."""
    global _active
    with _lock:
        previous, _active = _active, {}
        current = _active
    try:
        yield current
    finally:
        with _lock:
            _active = previous
