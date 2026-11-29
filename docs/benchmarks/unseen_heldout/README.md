# Ten-task development benchmark

`mboostrs` `0.2.7` against four libraries at their defaults on 10 tasks (3 splits each, 30 runs per library). The suite was held out only for its first run, on the 0.2.7 code, where mboostrs placed third (mean rank 2.60, behind EBM 1.70 and CatBoost 1.90). The 0.2.8 specification-search change was tuned after seeing those results, so later runs are development measurements.

| Library | Mean Rank (10 tasks) | Tasks Won | Median Fit+Predict (s) |
| --- | ---: | ---: | ---: |
| mboostrs | 1.30 | 8 | 9.68 |
| ebm | 2.30 | 1 | 93.49 |
| catboost | 2.60 | 1 | 4.42 |
| lightgbm | 4.00 | 0 | 0.14 |
| xgboost | 4.80 | 0 | 0.25 |

The version string `0.2.7` above is what the package reported when this run
was made; the code was the 0.2.8 change (commit `ad28f16`) before the version
bump. The first, held-out run is in git at commit `c6fd7a9` and reports
`0.2.6` for the same reason.
