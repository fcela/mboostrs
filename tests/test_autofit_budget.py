"""``autofit(budget_seconds=..., progress=...)`` (#218).

A wide table could spend many minutes in the optional pairs/surface/tree
stages with no progress, no partial result and no disclosure of which stage
was consuming the time. The budget is cooperative: checked between stages,
the main stage always runs, an optional stage that would start after the
budget is spent is recorded as skipped and named in a warning and in
``model.budget_note``, and the partial model is returned. ``progress``
receives one event dict per stage transition.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb

FAST = {"surrogate": "none", "folds": 3, "seed": 0, "max_mstop": 300}


def _frame(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = np.sin(x) + z + 0.8 * x * z + rng.normal(0, 0.3, n)
    return pl.DataFrame({"x": x, "z": z, "y": y})


def test_zero_budget_skips_optional_stages_and_returns_partial_model():
    events = []
    with pytest.warns(RuntimeWarning, match="optional stage\\(s\\) skipped"):
        model = mb.autofit(_frame(), "y", budget_seconds=0,
                           progress=events.append, **FAST)
    stages = {s.spec.name: s for s in model.stages}
    assert stages["main"].status == "kept"
    for name in ("pairs", "surface", "tree"):
        assert stages[name].status == "skipped"
        assert "budget_seconds=0" in stages[name].note
        assert stages[name].model is None
    assert model.budget_note is not None
    assert "pairs, surface, tree" in model.budget_note
    assert "Budget:" in model.summary()
    pred = model.predict(_frame(20, seed=1).drop("y"))
    assert np.all(np.isfinite(pred))
    # The skipped stages' formulas were not fitted, so they are not listed
    # among the choices the CV rows made.
    assert not any("pairs" in choice for choice in model.selection_choices)


def test_progress_events_name_each_stage():
    events = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb.autofit(_frame(), "y", budget_seconds=0,
                   progress=events.append, **FAST)
    assert events[0]["stage"] == "setup"
    assert events[0]["n"] == 300
    assert events[0]["p"] == 2
    by_stage = [(e["stage"], e["status"]) for e in events]
    assert ("main", "started") in by_stage
    assert ("main", "kept") in by_stage
    assert ("pairs", "skipped") in by_stage
    assert by_stage[-1] == ("autofit", "finished")
    assert events[-1]["skipped_stages"] == ["pairs", "surface", "tree"]
    main_done = next(e for e in events
                     if e["stage"] == "main" and e["status"] == "kept")
    assert main_done["seconds"] >= 0
    assert np.isfinite(main_done["cv_risk"])


def test_generous_budget_runs_every_stage_without_a_note():
    events = []
    model = mb.autofit(_frame(), "y", budget_seconds=3600,
                       progress=events.append, **FAST)
    assert model.budget_note is None
    assert not any(s.note.startswith("skipped: budget")
                   for s in model.stages)
    assert events[-1]["skipped_stages"] == []


def test_budget_and_progress_are_validated():
    with pytest.raises(ValueError, match="budget_seconds"):
        mb.autofit(_frame(), "y", budget_seconds=-1, **FAST)
    with pytest.raises(ValueError, match="progress"):
        mb.autofit(_frame(), "y", progress=True, **FAST)


def test_zero_budget_returns_the_double_model_without_the_joint_comparison():
    events = []
    with pytest.warns(RuntimeWarning, match="joint_refit"):
        model = mb.autofit(_frame(), "y", family="gaussianlss",
                           budget_seconds=0, progress=events.append, **FAST)
    assert model.joint_refit["selected"] == "none"
    assert "0 of 3 comparison folds" in model.joint_refit["note"]
    assert "joint_refit" in model.budget_note
    assert [e["status"] for e in events if e["stage"] == "double_model"] == ["started", "finished"]
    assert not any(e["stage"] == "joint_refit" for e in events)
    assert model.surrogate_used == "none"
    params = model.params(_frame(20, seed=1).drop("y"))
    assert np.all(params["sigma"] > 0)
    plain = mb.autofit(_frame(), "y", family="gaussianlss", joint_refit="none", **FAST)
    np.testing.assert_allclose(params["mu"], plain.params(_frame(20, seed=1).drop("y"))["mu"])


def test_unspent_budget_does_not_change_the_distributional_fit():
    events = []
    new = _frame(20, seed=1).drop("y")
    timed = mb.autofit(_frame(), "y", family="gaussianlss", budget_seconds=3600,
                       progress=events.append, **FAST)
    plain = mb.autofit(_frame(), "y", family="gaussianlss", **FAST)
    assert timed.budget_note is None
    assert timed.joint_refit == plain.joint_refit
    np.testing.assert_allclose(timed.params(new)["sigma"], plain.params(new)["sigma"])
    assert sum(e["stage"] == "joint_refit" for e in events) == 3


def test_phase_seconds_account_for_the_whole_call():
    import time

    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = mb.autofit(_frame(), "y", budget_seconds=0, **FAST)
    wall = time.perf_counter() - start
    phases = model.phase_seconds
    assert phases["total"] <= wall
    accounted = sum(v for k, v in phases.items() if k != "total")
    assert accounted == pytest.approx(phases["total"], abs=0.01)
    assert phases["main"] > 0
    assert "Phase seconds:" in model.summary()
    assert "total" in model.summary()
