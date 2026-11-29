"""Run every (table, seed, arm) job of docs/benchmarks/fresh_heldout/PROTOCOL.md.

Each job runs ../competitive_heldout/run_one.py in its own process with
HELDOUT_DATA_DIR pointing at ./data, one thread per job and a 900 s limit.

Usage: python run_all.py PYTHON WORKERS OUT.jsonl
Jobs already present in OUT.jsonl are skipped, so an interrupted run resumes.
"""
import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
RUN_ONE = HERE.parent / "competitive_heldout" / "run_one.py"
DATA = HERE / "data"
PY, WORKERS, OUT = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]).resolve()
# HELDOUT_ARMS (comma-separated) restricts the run to some arms, e.g. the
# kumo arm, which needs its own environment.
ARMS = tuple(os.environ.get("HELDOUT_ARMS", "mboostrs,catboost,lightgbm,xgboost,ebm,reference").split(","))
SEEDS = (7000, 7001, 7002)
tasks = [str(t["id"]) for t in json.load(open(DATA / "manifest.json"))["tasks"]]
jobs = [(t, s, a) for t in tasks for s in SEEDS for a in ARMS]
done = set()
if OUT.exists():
    for line in OUT.read_text().splitlines():
        r = json.loads(line)
        done.add((str(r["id"]), r["seed"], r["arm"]))
env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", HELDOUT_DATA_DIR=str(DATA))


def run(job):
    t, s, a = job
    try:
        p = subprocess.run([PY, "-I", str(RUN_ONE), t, str(s), a], capture_output=True,
                           text=True, timeout=900, env=env, cwd=str(RUN_ONE.parent))
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        if line:
            return line[-1]
        err = (p.stderr.strip().splitlines() or ["no output"])[-1]
        return json.dumps(dict(id=t, seed=s, arm=a, status=f"error: crash: {err}"[:400], loss=None))
    except subprocess.TimeoutExpired:
        return json.dumps(dict(id=t, seed=s, arm=a, status="error: timeout 900 s", loss=None))


todo = [j for j in jobs if j not in done]
print(f"{len(todo)} jobs", flush=True)
with ThreadPoolExecutor(WORKERS) as pool, open(OUT, "a") as fh:
    for i, line in enumerate(pool.map(run, todo), 1):
        fh.write(line + "\n")
        fh.flush()
        if i % 50 == 0:
            print(f"{i}/{len(todo)}", flush=True)
print("done", flush=True)
