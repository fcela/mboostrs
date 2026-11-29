# Ten-task development benchmark

`mboostrs` `0.2.10` against four libraries at their defaults on 10 tasks (3 splits each, 30 runs per library). The suite was held out only for its first run, on the 0.2.7 code, where mboostrs placed third (mean rank 2.60, behind EBM 1.70 and CatBoost 1.90). The 0.2.8 specification-search change was tuned after seeing those results, so later runs are development measurements.

| Library | Mean Rank (10 tasks) | Tasks Won | Median Fit+Predict (s) |
| --- | ---: | ---: | ---: |
| mboostrs | 1.20 | 8 | 11.62 |
| ebm | 2.40 | 1 | 93.49 |
| catboost | 2.60 | 1 | 4.42 |
| lightgbm | 4.00 | 0 | 0.14 |
| xgboost | 4.80 | 0 | 0.25 |

The version string above is what the package reported at run time; this run
used the 0.2.11 code (the `btree` defaults change and the two-tree `mb.fit`
search) before the version bump. Earlier runs: 0.2.8 code in git at
`ea223cb` (reported `0.2.7`), 0.2.7 code at `c6fd7a9` (reported `0.2.6`).
