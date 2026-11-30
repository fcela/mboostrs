"""Run one per-table study script over every table of a data directory.

usage: python run_many.py SCRIPT DATA_DIR SEED OUT.jsonl [WORKERS]

SCRIPT is `catboost_ablation.py` or `tree_options.py` (in this directory);
each prints one JSON line per table. One thread per job, 900 s per table.
"""
import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT, DATA, SEED, OUT = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4])
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 8
ids = [str(t["id"]) for f in ("manifest.json", "manifest_uci.json", "manifest_mb.json")
       if (DATA / f).exists() for t in json.load(open(DATA / f))["tasks"]
       if (DATA / f"{t['id']}.parquet").exists()]
env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")


def run(tid):
    try:
        p = subprocess.run([sys.executable, str(HERE / SCRIPT), str(DATA), tid, SEED],
                           capture_output=True, text=True, timeout=900, env=env)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        if lines:
            return lines[-1]
        return json.dumps(dict(id=int(tid), error=(p.stderr.strip().splitlines() or ["?"])[-1][:300]))
    except subprocess.TimeoutExpired:
        return json.dumps(dict(id=int(tid), error="timeout 900 s"))


with ThreadPoolExecutor(WORKERS) as pool, open(OUT, "w") as fh:
    for line in pool.map(run, ids):
        fh.write(line + "\n")
        fh.flush()
print("done", len(ids))
