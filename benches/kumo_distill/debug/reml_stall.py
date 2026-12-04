"""Time gamlss_refit on the airfoil selection with a subset of its location terms.

    python reml_stall.py CACHE_DIR i,j,...   (indices into the location terms)
"""
import json
import sys
import time

import mboostrs as mb
import polars as pl

d, idx = sys.argv[1], [int(i) for i in sys.argv[2].split(",")]
sel = json.load(open(f"{d}/selection.json"))
TR = pl.read_parquet(f"{d}/sel_F1.parquet")
loc = [t for i, (_, ts) in enumerate(sel["chosen"]["loc"]) if i in idx for t in ts]
scale = [t for _, ts in sel["chosen"]["scale"] for t in ts]
forms = {"mu": "y ~ " + " + ".join(loc), "sigma": "y ~ " + (" + ".join(scale) or "1")}
m = mb.gamlss = mb.gamboostLSS(forms, TR, families=mb.LogisticLSS(), mstop=500, method="noncyclic")
t0 = time.perf_counter()
mb.gamlss_refit(m, which="all")
print(f"{sys.argv[2]}: {time.perf_counter() - t0:.1f}s", flush=True)
