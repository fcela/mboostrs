"""Shared test configuration and fixtures."""

import json
import os
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "r_parity: requires R + rpy2")


# ---------------------------------------------------------------------------
# Evidence settings.
#
# A validation record in python/mboostrs/capability_manifest.json says which
# settings its test runs with (`settings`), and the capability page derives
# its status from that: a comparison with R run at R-compatible settings is
# not evidence for the mboostrs default. The library notes every setting in
# `mboostrs._reference_settings.REFERENCE_SETTINGS` that is resolved to a
# non-default value; these hooks collect the notes made while a test's module
# is imported, while each fixture is set up and while the test runs, and fail
# an evidence test whose notes differ from its record. With
# MBOOSTRS_EVIDENCE_OBSERVE=<directory> the notes are written there instead
# (one file per process), which is how the records' settings are filled in.
# ---------------------------------------------------------------------------

_MANIFEST = Path(__file__).resolve().parents[1] / "python" / "mboostrs" / "capability_manifest.json"
_module_notes: dict[str, dict[str, set[str]]] = {}
_evidence_seen: dict[str, dict] = {}
_evidence_collected: dict[str, int] = {}
_fixture_notes: dict[int, dict[str, set[str]]] = {}


def _evidence_records():
    if not hasattr(_evidence_records, "cache"):
        records = json.loads(_MANIFEST.read_text(encoding="utf-8"))["validations"]
        cache: dict[str, list[dict]] = {}
        for r in records:
            if r["node_id"].startswith("tests/"):
                cache.setdefault(r["node_id"], []).append(r)
        _evidence_records.cache = cache
    return _evidence_records.cache


def _records_for(nodeid):
    records = _evidence_records()
    return records.get(nodeid) or records.get(nodeid.split("[", 1)[0]) or []


def _merge(into, notes):
    for name, values in notes.items():
        into.setdefault(name, set()).update(values)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        yield
        return
    from mboostrs._reference_settings import recording

    with recording() as notes:
        yield
    _module_notes[str(collector.path)] = notes


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    from mboostrs._reference_settings import recording

    with recording() as notes:
        yield
    _merge(_fixture_notes.setdefault(id(fixturedef), {}), notes)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    cited = _records_for(item.nodeid)
    if not cited:
        yield
        return
    from mboostrs._reference_settings import recording

    with recording() as notes:
        outcome = yield
    if outcome.excinfo is not None:
        return
    observed: dict[str, set[str]] = {}
    _merge(observed, notes)
    _merge(observed, _module_notes.get(str(item.path), {}))
    for name in item.fixturenames:
        for fixturedef in item._fixtureinfo.name2fixturedefs.get(name, ()):
            _merge(observed, _fixture_notes.get(id(fixturedef), {}))
    observed_sorted = {name: sorted(values) for name, values in sorted(observed.items())}
    target = os.environ.get("MBOOSTRS_EVIDENCE_OBSERVE")
    if target:
        path = Path(target) / f"settings-{os.getpid()}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            for record in cited:
                handle.write(json.dumps({"id": record["id"], "nodeid": item.nodeid,
                                         "settings": observed_sorted}) + "\n")
        return
    for record in cited:
        declared = record.get("settings", {})
        seen = _evidence_seen.setdefault(record["id"], {"runs": 0, "settings": {}})
        seen["runs"] += 1
        _merge(seen["settings"], {k: set(v) for k, v in observed_sorted.items()})
        extra = {name: sorted(set(values) - set(declared.get(name, [])))
                 for name, values in observed_sorted.items() if set(values) - set(declared.get(name, []))}
        if extra:
            outcome.force_exception(AssertionError(
                f"validation `{record['id']}` declares settings {declared} in "
                f"capability_manifest.json, and {item.nodeid} also ran with {extra}. "
                f"The capability page states what this test is evidence for from the declared "
                f"settings; correct the record's `settings` (or the test)."))
            return


def pytest_collection_modifyitems(config, items):
    for item in items:
        for record in _records_for(item.nodeid):
            _evidence_collected[record["id"]] = _evidence_collected.get(record["id"], 0) + 1
    if config.getoption("--run-r-parity"):
        return
    skip_r = pytest.mark.skip(reason="need --run-r-parity option to run")
    for item in items:
        if "r_parity" in item.keywords:
            item.add_marker(skip_r)


@pytest.fixture(autouse=True)
def _fresh_extrapolation_summaries():
    """Start each test with no extrapolation summary marked as shown.

    ``show_summary_once`` keeps a process-wide record, so a summary issued in
    one test would otherwise suppress the same wording in a later test."""
    from mboostrs._extrapolation import reset_shown_summaries

    reset_shown_summaries()
    yield


def pytest_addoption(parser):
    parser.addoption(
        "--run-r-parity",
        action="store_true",
        default=False,
        help="Run R parity tests (requires R + rpy2)",
    )


import importlib.util

HAS_RPY2 = importlib.util.find_spec("rpy2") is not None

try:
    import subprocess

    subprocess.run(["R", "--version"], capture_output=True, check=True)
    HAS_R = True
except (FileNotFoundError, subprocess.CalledProcessError):
    HAS_R = False


def r_call(fn, *args, packages=("mboost",)):
    """Call the R function ``fn`` with ``args`` and return its result.

    The test skips only when rpy2 cannot load R or when one of ``packages``
    is not installed in R. An exception raised by the R call itself is not
    caught, so an R error fails the test.
    """
    try:
        from rpy2.robjects.packages import isinstalled
    except Exception as exc:  # rpy2 missing, or R not found when rpy2 loads
        pytest.skip(f"rpy2 or R unavailable: {exc}")
    for package in packages:
        if not isinstalled(package):
            pytest.skip(f"R package {package!r} is not installed")
    return fn(*args)


def pytest_sessionfinish(session, exitstatus):
    """Every setting a record declares must have been used by one of its tests.

    Checked when every collected test of the record ran in this process, so a
    run of a subset (one parametrization, or an xdist worker's share) is not
    judged on the settings of tests it did not run."""
    if os.environ.get("MBOOSTRS_EVIDENCE_OBSERVE"):
        return
    unused = []
    for record_id, seen in _evidence_seen.items():
        if seen["runs"] != _evidence_collected.get(record_id):
            continue
        record = next(r for rs in _evidence_records().values() for r in rs if r["id"] == record_id)
        observed = {name: sorted(values) for name, values in sorted(seen["settings"].items())}
        if observed != record.get("settings", {}):
            unused.append(f"`{record_id}` declares {record.get('settings', {})} and its tests ran with {observed}")
    if unused:
        session.exitstatus = 1
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        message = "capability records whose settings their tests did not use: " + "; ".join(unused)
        if reporter is not None:
            reporter.write_line(message, red=True)
