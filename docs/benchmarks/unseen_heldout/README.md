# Fresh Unseen Held-Out Benchmark

Evaluated on `mboostrs` `0.2.6` across 10 tasks never used during development (3 splits each, 30 runs per library).

| Library | Mean Rank (10 tasks) | Tasks Won | Median Fit+Predict (s) |
| --- | ---: | ---: | ---: |
| ebm | 1.70 | 5 | 93.49 |
| catboost | 1.90 | 4 | 4.42 |
| mboostrs | 2.60 | 1 | 4.83 |
| lightgbm | 4.00 | 0 | 0.14 |
| xgboost | 4.80 | 0 | 0.25 |
