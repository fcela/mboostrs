"""The step count of `mb.fit`'s final model is cross-validated on all rows.

The search can end without measuring it: its time limit can expire before the
first model fit, leaving autospec's default of 100 steps, or it can run on a
subsample. `fit` then tunes the step count of the chosen specification on all
rows, growing the path while the held-out risk still falls, and records the
decision in the trail.
"""

from __future__ import annotations

import numpy as np
import pytest

import mboostrs as mb
from mboostrs._procedure import _fit


def _smooth_data(n: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    """Three smooth effects and little noise: the held-out risk keeps falling
    for several hundred steps at the step length 0.3."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 4))
    y = (2.0 * np.sin(2.0 * np.pi * x[:, 0]) + 12.0 * (x[:, 1] - 0.5) ** 2
         + 1.5 * np.cos(3.0 * x[:, 2]) + 0.1 * rng.normal(size=n))
    data = {f"x{i + 1}": x[:, i] for i in range(4)}
    data["y"] = y
    return data


def _final_step(fitted: mb.Fit) -> dict:
    step = fitted.trail.to_dict()["steps"][-1]
    assert step["decision"] == "final_mstop"
    return step


def test_unmeasured_search_default_is_replaced_by_a_cross_validated_step_count(monkeypatch):
    # A time limit that refuses the first fit leaves autospec's budget-0
    # specification, whose 100 steps nothing measured.
    monkeypatch.setitem(_fit._BUDGET_SECONDS, "standard", 1e-9)
    fitted = mb.fit(_smooth_data(), "y", seed=0)
    step = _final_step(fitted)
    assert step["search_mstop"] == 100
    assert step["mstop"] == fitted.model.mstop == fitted.trail.final["mstop"]
    assert fitted.model.mstop > 200
    assert step["at_cap"] is False
    assert step["path_end"] > step["mstop"]
    assert step["grid_ends"][0] == 100 and step["grid_ends"][-1] == step["path_end"]
    assert step["fits"] == 5 + 2  # one fit per fold, the one-step skeleton, all rows
    assert fitted.trail.budget["spent"] == step["fits"]
    assert "5 random row folds" in step["folds"]
    assert fitted.trail.validate()


def test_tuned_step_count_predicts_better_than_the_search_default(monkeypatch):
    monkeypatch.setitem(_fit._BUDGET_SECONDS, "standard", 1e-9)
    train, test = _smooth_data(400, seed=0), _smooth_data(400, seed=1)
    fitted = mb.fit(train, "y", seed=0)
    default = mb.autospec(train, "y", seed=0, budget=0).fit(train)
    assert default.mstop == 100

    def mse(model):
        pred = np.asarray(model.predict(test), dtype=float).ravel()
        return float(np.mean((pred - test["y"]) ** 2))

    assert mse(fitted.model) < mse(default)


def test_step_count_cap_is_recorded_when_the_risk_is_still_falling(monkeypatch):
    monkeypatch.setitem(_fit._BUDGET_SECONDS, "standard", 1e-9)
    monkeypatch.setattr(_fit, "_FINAL_MSTOP_CAP", 150)
    fitted = mb.fit(_smooth_data(), "y", seed=0)
    step = _final_step(fitted)
    assert step["at_cap"] is True and step["cap"] == 150
    assert step["path_end"] == 150 and step["mstop"] > 140
    assert "cap of 150 steps" in step["reason"]
    assert any("cap of 150 steps" in d for d in fitted.trail.budget["degradations"])


def test_unmeasured_log_link_family_compares_the_fixed_step_with_the_line_search(monkeypatch):
    monkeypatch.setitem(_fit._BUDGET_SECONDS, "standard", 1e-9)
    rng = np.random.default_rng(3)
    n = 300
    x = rng.uniform(size=(n, 2))
    mean = np.exp(1.0 + np.sin(2.0 * np.pi * x[:, 0]) + x[:, 1])
    data = {"x1": x[:, 0], "x2": x[:, 1], "y": rng.gamma(4.0, mean / 4.0)}
    fitted = mb.fit(data, "y", seed=0)
    assert fitted.trail.final["family"] == "GammaReg"
    step = _final_step(fitted)
    risks = step["step_risks"]
    assert set(risks) == {"fixed", "line_search"}
    assert step["step_rule"] == min(risks, key=risks.get)
    assert fitted.model._control.step == step["step_rule"]
    assert step["cv_risk"] == pytest.approx(risks[step["step_rule"]])
    # Both tunings are paid for.
    assert step["fits"] == 2 * (5 + 2)


def test_final_tuning_holds_out_the_groups_the_search_held_out():
    rng = np.random.default_rng(5)
    data = _smooth_data(300, seed=5)
    data["g"] = rng.integers(0, 12, size=300)
    fitted = mb.fit(data, "y", groups="g", seed=0)
    step = _final_step(fitted)
    assert "grouped folds holding whole groups of g out" in step["folds"]


def test_autospec_records_the_fold_rule_it_judged_by():
    data = _smooth_data(200)
    assert mb.autospec(data, "y", seed=0, budget=0).fold_rule == {"kind": "kfold", "B": 5}
    data["g"] = np.repeat(np.arange(10), 20)
    rec = mb.autospec(data, "y", seed=0, budget=0, groups="g")
    assert rec.fold_rule == {"kind": "grouped", "columns": ("g",)}


def test_fast_search_paths_grow_until_the_risk_turns():
    from mboostrs._fast_autospec import _plateau_probe_mstop
    from mboostrs.cvrisk import cv_weights

    data = _smooth_data()
    folds = cv_weights(400, type="kfold", B=5, seed=0)
    formula = "y ~ bbs(x1, df=4) + bbs(x2, df=4) + bbs(x3, df=4) + bbs(x4, df=4)"
    row = _plateau_probe_mstop(data, "y", formula, mb.Gaussian(), folds=folds, nu=0.3,
                               env=None, start=100, max_mstop=2400)
    assert row.chosen > 200 and not row.at_boundary
    # Resumed paths: one fit per fold however far they grew.
    assert row.fits == 5
    capped = _plateau_probe_mstop(data, "y", formula, mb.Gaussian(), folds=folds, nu=0.3,
                                  env=None, start=100, max_mstop=150)
    assert capped.at_boundary and len(capped.risk) == 151


def test_screen_runs_scikit_learn_on_one_openmp_thread():
    """The limit holds in a fresh interpreter, where the screen's own import of
    scikit-learn is what loads the OpenMP runtime."""
    import subprocess
    import sys

    pytest.importorskip("sklearn")
    pytest.importorskip("threadpoolctl")
    script = (
        "import threadpoolctl\n"
        "from mboostrs import _fast_screen\n"
        "seen = []\n"
        "def record(*args, **kwargs):\n"
        "    import sklearn.ensemble\n"
        "    seen.extend(i['num_threads'] for i in threadpoolctl.threadpool_info()\n"
        "                if i['user_api'] == 'openmp')\n"
        "_fast_screen._fast_radar = record\n"
        "_fast_screen.fast_radar({}, 'y', [])\n"
        "print(sorted(set(seen)))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "[1]"
