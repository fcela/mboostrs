# Fresh Unseen Held-Out Benchmark

Evaluated on `mboostrs` `0.2.7` across 10 tasks never used during development (3 splits each, 30 runs per library).

| Library | Mean Rank (10 tasks) | Tasks Won | Median Fit+Predict (s) |
| --- | ---: | ---: | ---: |
| mboostrs | 1.30 | 8 | 9.68 |
| ebm | 2.30 | 1 | 93.49 |
| catboost | 2.60 | 1 | 4.42 |
| lightgbm | 4.00 | 0 | 0.14 |
| xgboost | 4.80 | 0 | 0.25 |
