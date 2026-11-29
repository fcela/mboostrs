"""Analysis fixed in docs/benchmarks/fresh_heldout/PROTOCOL.md.

Usage: python analyze.py RESULTS.jsonl ANALYSIS.json
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

rows = [json.loads(line) for line in pathlib.Path(sys.argv[1]).read_text().splitlines()]
LIBS = ("mboostrs", "catboost", "lightgbm", "xgboost", "ebm")
ARMS = LIBS + ("reference",)
SEEDS = (7000, 7001, 7002)
by = {(str(r["id"]), r["seed"], r["arm"]): r for r in rows}
kind = {str(r["id"]): r["kind"] for r in rows if r.get("kind")}
name = {str(r["id"]): r["name"] for r in rows if r.get("name")}
tasks = sorted(kind, key=int)


def ok(r):
    return r is not None and r.get("status") == "ok"


def task_loss(t, arm):
    rs = [by.get((t, s, arm)) for s in SEEDS]
    return float(np.mean([r["loss"] for r in rs])) if all(map(ok, rs)) else None


def boot_ci(logs, n=10000):
    rng = np.random.default_rng(0)
    v = np.asarray(logs)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return [round(float(np.exp(np.percentile(m, 2.5))), 4), round(float(np.exp(np.percentile(m, 97.5))), 4)]


L = {t: {a: task_loss(t, a) for a in ARMS} for t in tasks}


def ranks_of(t):
    # A library that failed any seed on a table shares the worst ranks.
    vals = [L[t][a] if L[t][a] is not None else np.inf for a in LIBS]
    return dict(zip(LIBS, rankdata(vals, method="average"), strict=True))


def block(ts):
    out = {"tasks": len(ts), "by_library": {}, "mboostrs_vs": {}}
    R = {t: ranks_of(t) for t in ts}
    for a in LIBS:
        wins = sum(1 for t in ts if R[t][a] == 1.0)
        secs = [by[(t, s, a)]["fit_predict_seconds"] for t in ts for s in SEEDS
                if ok(by.get((t, s, a)))]
        out["by_library"][a] = dict(
            mean_rank=round(float(np.mean([R[t][a] for t in ts])), 3),
            wins=wins,
            complete_tasks=sum(1 for t in ts if L[t][a] is not None),
            completed_runs=sum(1 for t in ts for s in SEEDS if ok(by.get((t, s, a)))),
            median_fit_predict_seconds=round(float(np.median(secs)), 3) if secs else None,
        )
    for a in LIBS[1:] + ("reference",):
        pairs = [(L[t]["mboostrs"], L[t][a]) for t in ts
                 if L[t]["mboostrs"] is not None and L[t][a] is not None and L[t][a] > 0]
        if not pairs:
            continue
        ratio = np.array([m / c for m, c in pairs])
        logs = np.log(np.maximum(ratio, 1e-300))
        nz = logs[logs != 0]
        out["mboostrs_vs"][a] = dict(
            paired_tasks=len(pairs),
            mboostrs_better=int(np.sum(ratio < 1)),
            mboostrs_worse=int(np.sum(ratio > 1)),
            median_loss_ratio=round(float(np.median(ratio)), 4),
            geometric_mean_loss_ratio=round(float(np.exp(logs.mean())), 4),
            geometric_mean_ci95=boot_ci(logs),
            wilcoxon_p=float(wilcoxon(nz).pvalue) if nz.size >= 5 else None,
        )
    return out


rep = {
    "overall": block(tasks),
    "regression": block([t for t in tasks if kind[t] == "regression"]),
    "binary": block([t for t in tasks if kind[t] == "binary"]),
}
ece = defaultdict(list)
cov = defaultdict(list)
for r in rows:
    if not ok(r):
        continue
    if "ece" in r:
        ece[r["arm"]].append(r["ece"])
    iv = r.get("interval")
    if isinstance(iv, dict):
        cov[r["arm"]].append(iv["coverage"])
rep["secondary"] = {
    "binary_median_ece": {a: round(float(np.median(v)), 4) for a, v in ece.items()},
    "regression_median_90pct_interval_coverage": {a: round(float(np.median(v)), 4) for a, v in cov.items()},
}
rep["failures"] = [
    dict(id=str(r["id"]), name=name.get(str(r["id"])), seed=r["seed"], arm=r["arm"], status=r["status"])
    for r in rows if not ok(r)
]
rep["per_task_mean_loss"] = {f"{t} {name.get(t, '')}": {a: L[t][a] for a in ARMS} for t in tasks}
json.dump(rep, open(sys.argv[2], "w"), indent=1)
for part in ("overall", "regression", "binary"):
    b = rep[part]
    print(f"== {part} ({b['tasks']} tables)")
    for a, s in sorted(b["by_library"].items(), key=lambda kv: kv[1]["mean_rank"]):
        print(f"  {a:9s} mean rank {s['mean_rank']:.2f}  wins {s['wins']:2d}  "
              f"complete {s['complete_tasks']}/{b['tasks']}  median s {s['median_fit_predict_seconds']}")
    for a, s in b["mboostrs_vs"].items():
        print(f"  vs {a:9s} better {s['mboostrs_better']:2d} worse {s['mboostrs_worse']:2d}  "
              f"geo ratio {s['geometric_mean_loss_ratio']} {s['geometric_mean_ci95']}  p {s['wilcoxon_p']}")
