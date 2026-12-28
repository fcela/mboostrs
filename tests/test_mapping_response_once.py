"""A mapping may name the response once in every function that takes one."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

ONCE = {"mu": "y ~ bbs(x)", "sigma": "~ bbs(z)"}
FULL = {"mu": "y ~ bbs(x)", "sigma": "y ~ bbs(z)"}
RHS = {"mu": "bbs(x)", "sigma": "bbs(z)"}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 300))
    return pl.DataFrame({"x": x, "z": z, "y": x + rng.normal(size=300) * np.exp(0.5 * z)})


def test_tune_mstop(data):
    once, full = (mb.tune_mstop(f, data, mb.GaussianLSS(), max_mstop=200) for f in (ONCE, FULL))
    assert once.mstop == full.mstop
    assert once.risk == full.risk


def test_compare_specifications(data):
    rows = mb.compare_specifications({"once": ONCE, "rhs": RHS}, data, "y",
                                     family=mb.GaussianLSS(), mstop=50, folds=3)
    assert rows[0]["out-of-fold risk"] == rows[1]["out-of-fold risk"]


@pytest.mark.parametrize("formula", [ONCE, FULL])
def test_term_report(data, formula):
    options = dict(family=mb.GaussianLSS(), folds=3, mstop=50, shapes=False)
    whole = mb.term_report(formula, data, **options)
    assert whole.response == "y"
    assert whole.baseline == mb.term_report(RHS, data, response="y", **options).baseline


def test_term_report_refuses_another_response(data):
    with pytest.raises(ValueError, match="response"):
        mb.term_report(ONCE, data, response="x", family=mb.GaussianLSS())
