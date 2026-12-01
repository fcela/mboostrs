"""Collect the distributional shootout's scores for Kumo Tabular, the current
mboostrs arms and the other libraries into one artifact for the book.

    python benches/distributional_shootout/analyze_kumo.py OTHER_RESULTS

OTHER_RESULTS is the v2 results file of the other libraries (results_v2.jsonl,
run 2026-11-25). Kumo's runs (docs/benchmarks/distributional_shootout/
results_kumo.jsonl) and the mboostrs arms rerun with the current code
(results_mboostrs_0.2.12.jsonl in the same directory) replace that file's rows
for those arms; the mboostrs arms that were not rerun are left out, so every
mboostrs row comes from one version. Writes
docs/book/benchmarks/bench_kumo_distributional.json with one row per (task,
seed, arm) and the scores the page reports.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs/benchmarks/distributional_shootout"
OUT = ROOT / "docs/book/benchmarks/bench_kumo_distributional.json"
CURRENT = ("kumo.tabular", "mboostrs.fit", "mboostrs.fit_lss_trees", "mboostrs.quantiles")
SCORES = ("crps", "oracle_crps", "coverage_50", "coverage_80", "coverage_90", "coverage_98",
          "width_90_over_sd", "quantile_calibration_mae", "rmse_mean")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(other):
    sys.path.insert(0, str(ROOT / "benches"))
    from _jobs import provenance

    sources = {"other libraries": Path(other), "Kumo": RECORD / "results_kumo.jsonl",
               "mboostrs 0.2.12": RECORD / "results_mboostrs_0.2.12.jsonl"}
    kept = [r for r in rows(sources["other libraries"]) if not r["arm"].startswith("mboostrs.")]
    kept += rows(sources["Kumo"]) + rows(sources["mboostrs 0.2.12"])
    results = []
    for r in kept:
        entry = {k: r[k] for k in ("kind", "task", "seed", "arm", "status")}
        entry.update(n_dev=r.get("n_dev"), n_test=r.get("n_test"), seconds=r.get("seconds"))
        if r.get("status") == "ok":
            entry["scores"] = {k: r["scores"][k] for k in SCORES if k in r["scores"]}
        results.append(entry)
    protocol = {
        "harness": "benches/distributional_shootout (PROTOCOL_v2.md): 99 predicted quantiles per "
                   "test row, CRPS from them; 16 simulated settings x 3 seeds, 35 OpenML-CTR23 "
                   "regression tables x 3 splits",
        "arms": sorted({r["arm"] for r in results}),
        "sources": {name: {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for name, path in sources.items()},
        "left out": "mboostrs arms of the 2026-11-25 run that were not rerun with the current code",
    }
    document = {"provenance": provenance(protocol=protocol, repeats={"seeds": 3},
                                         uncertainty="per-run scores; the page reports means and ranks"),
                "protocol": protocol, "results": results}
    OUT.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(results)} rows, {len(protocol['arms'])} arms")


if __name__ == "__main__":
    main(*sys.argv[1:])
