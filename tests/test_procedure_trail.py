"""PR 1 scaffolding for the unified modelling procedure (issue #474).

Covers the decision-trail schema, the ``DecisionTrail`` builder, the seeding
streams, the ``fit``/``Fit``/``report`` skeleton, and the export wiring
(shadowing ``mboostrs.report``). Pure Python; nothing here touches the Rust
extension beyond what ``autospec``/``gamboost`` do already.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import mboostrs as mb


def _gaussian_data(n: int = 200, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + rng.normal(scale=0.5, size=n)
    return {"y": y, "x1": x1, "x2": x2, "x3": x3}


def _section5_trail() -> dict:
    """The abridged example trail from section 5 of the design note."""
    return {
        "schema_version": "1.0",
        "provenance": {"mboostrs": "0.x", "git_sha": "660f1ce", "seed": 1, "blas_threads": 1},
        "data": {"n": 1254, "response": "y", "columns": {"x1": "numeric", "school": "group"}},
        "folds": {"scheme": "grouped", "K": 5, "R": 1, "hash": "9f2c..."},
        "criterion": "oof_log_score",
        "steps": [
            {
                "step": 2,
                "decision": "family",
                "incumbent": "Gaussian",
                "candidates": [
                    {"spec": "Gaussian", "score": 1.412, "status": "ok"},
                    {"spec": "StudentT", "score": 1.371, "d": -0.041, "se": 0.012, "status": "ok"},
                    {"spec": "GammaLSS", "score": None, "status": "failed",
                     "reason": "PanicException: digamma(0)"},
                ],
                "threshold": 1.38,
                "adopted": "StudentT",
                "rule": "d < -c_m*SE, m=2",
            },
            {
                "step": 5,
                "decision": "scale_equation",
                "incumbent": "sigma ~ 1",
                "candidates": [{"spec": "sigma ~ bbs(x1)", "d": -0.006, "se": 0.009}],
                "adopted": None,
                "reason": "tie: |d| <= SE, kept simpler",
            },
            {
                "step": "7b",
                "decision": "reference_gap",
                "reference": "btree(all, depth=4)",
                "d": 0.003,
                "se": 0.010,
                "verdict": "no_gap",
            },
        ],
        "final": {
            "formula": "y ~ bbs(x1) + bols(school)",
            "family": "StudentT",
            "mstop": 412,
        },
        "uncertainty": {
            "method": "stability",
            "B": 100,
            "pi_thr": 0.75,
            "terms": [{"term": "bbs(x1)", "pi": 0.98}, {"term": "bols(x2)", "pi": 0.41}],
            "expected_false_selections_bound": 0.8,
        },
        "budget": {"setting": "standard", "spent": 1.9e7, "degradations": []},
    }


# -- exports ---------------------------------------------------------------


def test_new_names_are_exported_and_typed():
    assert "fit" in mb.__all__
    assert "report" in mb.__all__
    assert "Fit" in mb.__all__
    assert "DecisionTrail" in mb.__all__
    assert callable(mb.fit)
    assert callable(mb.report)
    assert isinstance(mb.Fit, type)
    assert isinstance(mb.DecisionTrail, type)


def test_report_function_shadows_the_submodule():
    import inspect
    import sys

    assert inspect.isfunction(mb.report)  # the entry point, not the submodule
    assert "mboostrs.report" in sys.modules  # submodule still importable
    from mboostrs.report import ExecutionReport, PathRow  # noqa: PLC0415

    assert PathRow.__name__ == "PathRow"
    assert ExecutionReport.__name__ == "ExecutionReport"


# -- schema ----------------------------------------------------------------


def test_section5_example_validates_against_the_schema():
    try:
        import jsonschema
    except ImportError:
        pytest.skip("jsonschema not installed")
    import pathlib

    schema = json.loads(
        pathlib.Path("docs/schemas/decision_trail.schema.json").read_text()
    )
    jsonschema.validate(_section5_trail(), schema)


def test_schema_pins_the_required_top_level_keys():
    schema = json.load(open("docs/schemas/decision_trail.schema.json"))
    required = set(schema["required"])
    assert {
        "schema_version",
        "provenance",
        "data",
        "folds",
        "criterion",
        "steps",
        "final",
        "uncertainty",
        "budget",
    } <= required


# -- DecisionTrail builder -------------------------------------------------


def test_to_json_from_dict_round_trip():
    data = _gaussian_data()
    trail = mb.DecisionTrail()
    trail.start(data, "y", seed=0)
    trail.add_step(0, "autospec_delegate", adopted="y ~ bbs(x1)", reason="scaffold")
    trail.set_final("y ~ bbs(x1)", "Gaussian", 100)
    trail.set_uncertainty("none")
    trail.set_budget("standard", 0.0, [])
    restored = mb.DecisionTrail.from_dict(trail.to_json())
    assert restored.to_dict() == trail.to_dict()


def test_to_dict_is_json_safe_with_numpy_scalars_and_nan():
    data = {
        "y": np.array([1.5, np.nan, 3.0]),
        "x": np.array([np.int64(7), np.float32(8.5), np.float64(np.inf)]),
    }
    trail = mb.DecisionTrail()
    trail.start(data, "y", seed=0)
    trail.set_final("y ~ bbs(x)", "Gaussian", np.int64(50))
    trail.set_budget("standard", np.float64(np.nan), ["nope"])
    record = trail.to_dict()
    assert record["final"]["mstop"] == 50
    assert isinstance(record["final"]["mstop"], int)
    assert record["budget"]["spent"] is None  # NaN -> null
    dumped = json.dumps(record, allow_nan=False)  # would fail on NaN/Infinity
    rebuilt = json.loads(dumped)
    assert rebuilt == record


# -- seeding ---------------------------------------------------------------


def test_streams_are_deterministic():
    from mboostrs._procedure._seeding import STREAMS, streams

    assert tuple(streams(1).keys()) == STREAMS
    one = {name: rng.random(20) for name, rng in streams(42).items()}
    two = {name: rng.random(20) for name, rng in streams(42).items()}
    for name in STREAMS:
        assert np.array_equal(one[name], two[name])


def test_streams_are_pairwise_independent():
    from mboostrs._procedure._seeding import STREAMS, streams

    rngs = streams(7)
    for left in STREAMS:
        for right in STREAMS:
            if left == right:
                continue
            a = rngs[left].random(64)
            b = rngs[right].random(64)
            assert not np.array_equal(a, b)


def test_blas_threads_reports_a_positive_integer_or_none():
    from mboostrs._procedure._seeding import blas_threads

    value = blas_threads()
    assert value is None or (isinstance(value, int) and value >= 1)


# -- fit / Fit / report ----------------------------------------------------


def test_fit_returns_a_valid_trail_and_predict_matches_the_model():
    data = _gaussian_data()
    fitted = mb.fit(data, "y", seed=0)
    assert isinstance(fitted, mb.Fit)
    assert fitted.trail.validate()
    record = fitted.trail.to_dict()
    assert [s["decision"] for s in record["steps"]] == [
        "inputs", "autospec_delegate", "final_mstop"]
    assert record["final"]["family"] == "Gaussian"
    new = {"x1": data["x1"][:5], "x2": data["x2"][:5], "x3": data["x3"][:5]}
    assert np.allclose(fitted.predict(new), fitted.model.predict(new))
    assert fitted.to_dict() == record


def test_two_fits_with_the_same_seed_give_identical_trail_dicts():
    data = _gaussian_data()
    first = mb.fit(data, "y", seed=11)
    second = mb.fit(data, "y", seed=11)
    assert first.trail.to_dict() == second.trail.to_dict()


def test_uncertainty_modes_and_time_validate_against_schema():
    data = _gaussian_data(n=240, seed=3)
    for mode, attr in (
        ("stability", "stability"),
        ("bootstrap", "bootstrap"),
        ("conformal", "conformal"),
    ):
        fitted = mb.fit(data, "y", seed=0, uncertainty=mode)
        assert fitted.trail.validate()
        record = fitted.trail.to_dict()
        assert record["uncertainty"]["method"] == mode
        assert getattr(fitted, attr) is not None

    # Invalid uncertainty mode still raises ValueError
    with pytest.raises(ValueError, match="uncertainty must be one of"):
        mb.fit(data, "y", seed=0, uncertainty="bogus")

    # time= builds rolling folds and validates against schema
    timed_data = dict(data)
    timed_data["t"] = np.arange(len(data["y"]), dtype=float)
    fitted_time = mb.fit(timed_data, "y", time="t", seed=0, uncertainty="conformal")
    assert fitted_time.trail.validate()
    assert "rolling" in fitted_time.trail.to_dict()["folds"]["scheme"].lower()
    ci = fitted_time.predict_interval({"x1": data["x1"][:10], "x2": data["x2"][:10], "x3": data["x3"][:10], "t": np.arange(240, 250, dtype=float)}, level=0.8)
    assert ci.method == "adaptive"
    assert ci.level == 0.8


def test_invalid_budget_setting_raises_value_error():
    data = _gaussian_data()
    with pytest.raises(ValueError, match="budget"):
        mb.fit(data, "y", seed=0, budget="exhaustive")


def test_budget_setting_sets_the_autospec_fit_limit_and_is_recorded():
    data = _gaussian_data()
    quick = mb.fit(data, "y", seed=0, budget="quick").trail.to_dict()
    standard = mb.fit(data, "y", seed=0, budget="standard").trail.to_dict()
    thorough = mb.fit(data, "y", seed=0, budget="thorough").trail.to_dict()
    assert quick["budget"]["limit"] == 16
    assert standard["budget"]["limit"] == 64
    assert thorough["budget"]["limit"] == 512
    for record in (quick, standard, thorough):
        spent = record["budget"]["spent"]
        assert spent > 0
        search_fits = record["steps"][1]["fits"]
        # The final step count's tuning is counted in `spent`, outside the
        # search's fit limit.
        assert search_fits + record["steps"][2]["fits"] == spent
        stopped = search_fits >= record["budget"]["limit"]
        assert bool(record["budget"]["degradations"]) == stopped
    assert thorough["budget"]["spent"] > quick["budget"]["spent"]


def test_time_limit_falls_back_to_the_budget_zero_specification(monkeypatch):
    from mboostrs._procedure import _fit

    monkeypatch.setitem(_fit._BUDGET_SECONDS, "standard", 1e-9)
    data = _gaussian_data()
    record = mb.fit(data, "y", seed=0).trail.to_dict()
    assert record["budget"]["seconds_limit"] == 1e-9
    reasons = " ".join(record["budget"]["degradations"])
    # The first fit is refused before any probe can keep a result, so the
    # search falls back to autospec's budget-0 specification.
    assert "could not keep a partial result" in reasons
    baseline = mb.autospec(data, "y", seed=0, budget=0)
    assert record["final"]["formula"] == str(baseline.formula)
    # Nothing in the search was measured; the final step count was
    # cross-validated after it, and those fits are what was spent.
    final = record["steps"][-1]
    assert final["decision"] == "final_mstop" and final["search_mstop"] == 100
    assert record["budget"]["spent"] == final["fits"] > 0


def test_time_limit_defers_to_an_outer_workflow():
    from mboostrs._workflow import Workflow

    with Workflow(mb.CostBudget(fits=10_000)):
        record = mb.fit(_gaussian_data(), "y", seed=0).trail.to_dict()
    assert not any("s limit" in d for d in record["budget"]["degradations"])


def test_integer_budget_points_to_autospec():
    with pytest.raises(ValueError, match="autospec"):
        mb.fit(_gaussian_data(), "y", seed=0, budget=8)

    data = _gaussian_data()
    fitted = mb.fit(data, "y", seed=0)

    text = mb.report(fitted, format="text")
    assert isinstance(text, str)
    assert "mboostrs fit:" in text and "mstop:" in text and "autospec_delegate" in text
    assert "not computed" in text  # uncertainty is none

    markdown = mb.report(fitted, format="markdown")
    assert isinstance(markdown, str)
    assert markdown.startswith("#")
    assert "autospec_delegate" in markdown

    as_json = mb.report(fitted, format="json")
    assert isinstance(as_json, dict)
    assert as_json == fitted.trail.to_dict()

    # a bare DecisionTrail renders too, and nothing fits along the way
    assert mb.report(fitted.trail) == mb.report(fitted, format="text")

    with pytest.raises(ValueError, match="format"):
        mb.report(fitted, format="xml")


def test_reports_default_is_text():
    data = _gaussian_data()
    fitted = mb.fit(data, "y", seed=0)
    assert mb.report(fitted) == mb.report(fitted, format="text")

# -- stage 0: inputs (docs/design/procedure-stages.md, first PR) ----------


def test_inputs_stage_records_response_hygiene_and_missing_rows():
    data = _gaussian_data()
    data["const"] = np.ones_like(data["y"])
    data["x1"] = data["x1"].copy()
    data["x1"][:3] = np.nan
    fitted = mb.fit(data, "y", seed=0)
    assert fitted.trail.validate()
    step = fitted.trail.to_dict()["steps"][0]
    assert (step["step"], step["stage"], step["fits"]) == (0, "inputs", 0)
    assert step["adopted"] == "Gaussian" and step["rule"] == "inferred"
    evidence = step["evidence"]
    assert evidence["response"]["kind"] == "continuous"
    assert evidence["incomplete_rows"] == 3
    assert any(f["column"] == "const" and f["kind"] == "constant"
               for f in evidence["hygiene"])


def test_inputs_stage_records_a_declared_family_and_groups():
    data = _gaussian_data()
    data["g"] = np.repeat(np.arange(10), 20)
    fitted = mb.fit(data, "y", family=mb.Gaussian(), groups="g", seed=0)
    step = fitted.trail.to_dict()["steps"][0]
    assert step["rule"] == "declared"
    assert step["evidence"]["groups"] == ["g"]
    assert json.loads(fitted.trail.to_json())["steps"][0] == step


# -- D10 Anchor 5: data/schema/environment lock & C12-Py submodules --------


def test_trail_records_deterministic_data_lock_and_environment():
    data = _gaussian_data()
    fitted1 = mb.fit(data, "y", seed=5)
    fitted2 = mb.fit(data, "y", seed=5)
    record = fitted1.trail.to_dict()
    assert record == fitted2.trail.to_dict()
    assert fitted1.trail.validate()

    assert isinstance(record["data"]["sha256"], str)
    assert len(record["data"]["sha256"]) == 64
    assert record["data"]["schema"] == {
        "y": "float64",
        "x1": "float64",
        "x2": "float64",
        "x3": "float64",
    }

    env = record["provenance"]["environment"]
    assert isinstance(env["python"], str)
    assert isinstance(env["platform"], str)
    assert isinstance(env["rust"], dict)
    assert "numpy" in env["packages"]
    assert "polars" in env["packages"]


def test_reproduce_verifies_data_lock_and_detects_cell_and_schema_mutation():
    data = _gaussian_data()
    fitted = mb.fit(data, "y", seed=7)

    ok = mb.reproduce(fitted.trail.to_dict(), data)
    assert ok.matched is True
    assert ok.data_verified is True
    assert ok.environment_matches is True
    assert ok.environment_differences == {}
    ok_dict = ok.to_dict()
    assert ok_dict["data_verified"] is True
    assert ok_dict["environment_matches"] is True
    assert ok_dict["environment_differences"] == {}

    # Mutate a single cell -> data.sha256 mismatch causes matched=False, data_verified=False
    mutated = {k: v.copy() for k, v in data.items()}
    mutated["x1"][0] += 1e-3
    bad_cell = mb.reproduce(fitted.trail.to_dict(), mutated)
    assert bad_cell.matched is False
    assert bad_cell.data_verified is False
    assert "data.sha256" in bad_cell.differences

    # Mutate dtype -> data.schema and data.sha256 mismatch
    retyped = dict(data)
    retyped["x3"] = retyped["x3"].astype(np.float32)
    bad_schema = mb.reproduce(fitted.trail.to_dict(), retyped)
    assert bad_schema.matched is False
    assert bad_schema.data_verified is False
    assert "data.schema" in bad_schema.differences
    assert "data.sha256" in bad_schema.differences

    # Cross-machine environment drift does not fail bitwise matched reproduction
    drifted_trail = fitted.trail.to_dict()
    drifted_trail["provenance"]["environment"]["platform"] = "OtherOS-1.0"
    drifted_trail["provenance"]["environment"]["packages"]["numpy"] = "0.0.0"
    drifted = mb.reproduce(drifted_trail, data)
    assert drifted.matched is True
    assert drifted.data_verified is True
    assert drifted.environment_matches is False
    assert "platform" in drifted.environment_differences
    assert "numpy" in drifted.environment_differences["packages"]

    # Legacy trail without sha256/environment reports None for lock fields
    legacy_trail = fitted.trail.to_dict()
    legacy_trail["data"].pop("sha256")
    legacy_trail["data"].pop("schema")
    legacy_trail["provenance"].pop("environment")
    legacy = mb.reproduce(legacy_trail, data)
    assert legacy.matched is True
    assert legacy.data_verified is None
    assert legacy.environment_matches is None
    assert legacy.environment_differences == {}


def test_c12_submodule_namespaces_and_diagnostics_all():
    import types

    for mod_name in ("families", "learners", "causal", "conformal", "diagnostics", "quantile"):
        submod = getattr(mb, mod_name)
        assert isinstance(submod, types.ModuleType), f"mb.{mod_name} is not a module"
        assert mod_name not in mb.__all__

    assert hasattr(mb.diagnostics, "__all__")
    for name in mb.diagnostics.__all__:
        assert hasattr(mb.diagnostics, name)
    assert hasattr(mb.causal, "aipw")
    assert hasattr(mb.conformal, "conformal_interval")
    assert hasattr(mb.quantile, "quantile_boost")
