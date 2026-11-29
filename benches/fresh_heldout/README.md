# Held-out real-table benchmark

Runner for [docs/benchmarks/fresh_heldout/PROTOCOL.md](../../docs/benchmarks/fresh_heldout/PROTOCOL.md):
`mb.fit` and five other arms on real OpenML tables that no mboostrs development
step has used, run once. The table list and the reason for every exclusion are
in `docs/benchmarks/fresh_heldout/selection.json`.

The jobs use the per-run script of the 95-table study,
`../competitive_heldout/run_one.py`, pointed at `./data` through
`HELDOUT_DATA_DIR`, so the arms, splits, caps and metrics are the same.
`data/` and `openml_cache/` are gitignored.

From this directory, with the repository venv and scikit-learn, catboost,
lightgbm, xgboost and interpret installed:

```sh
PY=../../.venv/bin/python
$PY -I prep.py                                  # downloads into ./openml_cache, writes data/
$PY -I run_all.py $PY 8 results.jsonl           # 6 arms x 3 seeds per table, 900 s per job
$PY -I analyze.py results.jsonl analysis.json
```
