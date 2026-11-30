# Deviations from PROTOCOL.md

1. Yolanda (OpenML 42705) is not in the run. Its first download failed the
   md5 checksum, so `prep.py` dropped it as the protocol specifies. A second
   download was attempted before any model was run; it had fetched 80 MB in
   54 minutes and stalled, and was stopped. The run has 55 tables: 22
   regression and 33 binary.
2. 2026-11-29, after the held-out run: the `mboostrs` arm was rerun with the
   0.2.11 code (branch `feat/btree-catboost-options`, commit `b30e895` plus
   the docs merge) on the same 55 tables and seeds; competitor rows are those
   of the held-out run. `btree`'s defaults and `mb.fit`'s tree candidate had
   been changed using the 95 development tables. These 55 tables were not
   used to choose any setting, but their per-table losses and categorical
   cardinalities were inspected while diagnosing the gap to CatBoost, so the
   rerun (`results_v0.2.11.jsonl`, `analysis_v0.2.11.json`) is reported as a
   second, development-exposed measurement; the held-out result is the first
   run.
