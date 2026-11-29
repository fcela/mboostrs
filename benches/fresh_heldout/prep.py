"""Download the tables listed in docs/benchmarks/fresh_heldout/selection.json.

Writes data/<id>.parquet and data/manifest.json in the layout that
../competitive_heldout/run_one.py reads (set HELDOUT_DATA_DIR to this data/
directory). The OpenML download cache is kept in ./openml_cache, apart from
the default scikit-learn cache that ../fit_heldout/prep_openml.py scans, so
these tables cannot leak into the development set.

Rules (fixed in PROTOCOL.md before any model was run):
- the OpenML default target is the response; rows with a missing response
  are dropped;
- regression: numeric target with more than two distinct values;
- binary: exactly two classes, the second in sorted order coded 1;
- columns are renamed c0..ck; non-numeric and boolean columns become strings
  (categoricals);
- a table that fails to load or whose target fits neither kind is dropped
  and listed under "skipped".
"""
import json
import pathlib

import pandas as pd
import polars as pl
from sklearn.datasets import fetch_openml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "data"
CACHE = HERE / "openml_cache"
OUT.mkdir(exist_ok=True)
selection = json.load(open(ROOT / "docs/benchmarks/fresh_heldout/selection.json"))["selected"]

manifest, skipped = [], []
for entry in selection:
    did, want = entry["id"], entry["kind"]
    try:
        b = fetch_openml(data_id=did, as_frame=True, parser="auto", data_home=str(CACHE))
    except Exception as exc:  # network, parse or format errors
        skipped.append(dict(id=did, reason=f"load: {type(exc).__name__}: {exc}"[:200]))
        continue
    X, y = b.data.copy(), b.target
    if y is None or isinstance(y, pd.DataFrame):
        skipped.append(dict(id=did, reason="no single default target"))
        continue
    y = pd.Series(y)
    keep = y.notna().to_numpy()
    X, y = X[keep], y[keep]
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 2:
        kind, yv = "regression", y.astype(float).to_numpy()
    elif y.nunique() == 2:
        classes = sorted(y.astype(str).unique())
        kind, yv = "binary", (y.astype(str) == classes[1]).astype(float).to_numpy()
    else:
        skipped.append(dict(id=did, reason=f"target has {y.nunique()} classes"))
        continue
    if kind != want:
        skipped.append(dict(id=did, reason=f"listed as {want}, target reads as {kind}"))
        continue
    data, cats = {}, []
    for i, col in enumerate(X.columns):
        s = X[col]
        name = f"c{i}"
        if not pd.api.types.is_numeric_dtype(s) or s.dtype == bool:
            data[name] = pl.Series(name, [None if pd.isna(v) else str(v) for v in s], dtype=pl.Utf8)
            cats.append(name)
        else:
            data[name] = s.astype(float).to_numpy()
    data["y"] = yv
    frame = pl.DataFrame(data)
    frame.write_parquet(OUT / f"{did}.parquet")
    manifest.append(dict(id=did, name=b.details.get("name"), kind=kind, n=frame.height,
                         p=frame.width - 1, categorical=cats, source="OpenML",
                         columns={f"c{i}": str(c) for i, c in enumerate(X.columns)}))
    print(did, b.details.get("name"), kind, frame.shape, flush=True)

json.dump(dict(tasks=manifest, skipped=skipped), open(OUT / "manifest.json", "w"), indent=1)
print("tasks", len(manifest), "skipped", skipped)
