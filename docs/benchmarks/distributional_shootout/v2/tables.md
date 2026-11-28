## Planted-truth tasks

16 tasks. Mean rank, gap to best and best-on count use the 16 tasks completed by every arm that finished at least 90% of its runs; other arms show a dash.

| Arm | Completed | Mean rank | Skill, median | Skill, mean | Median gap to best | Best on | Calibration MAE | Cov 50 | Cov 90 | Cov 98 | Median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mboostrs.LSS_select_noncyclic | 48/48 | 5.12 | 0.325 | 0.360 | 0.001 | 3 | 0.016 | 0.497 | 0.905 | 0.977 | 8.8 |
| mboostrs.LSS_select | 48/48 | 6.12 | 0.326 | 0.360 | 0.003 | 3 | 0.016 | 0.492 | 0.903 | 0.977 | 7.6 |
| mboostrs.quantiles | 48/48 | 6.19 | 0.345 | 0.363 | 0.011 | 4 | 0.011 | 0.498 | 0.887 | 0.975 | 22.9 |
| mboostrs.fit | 48/48 | 7.19 | 0.406 | 0.370 | 0.027 | 2 | 0.028 | 0.504 | 0.874 | 0.954 | 3.5 |
| mboostrs.fit_lss_trees | 48/48 | 7.19 | 0.406 | 0.370 | 0.027 | 2 | 0.028 | 0.504 | 0.874 | 0.954 | 3.2 |
| hessboost.tuned | 48/48 | 7.25 | 0.381 | 0.366 | 0.033 | 0 | 0.015 | 0.492 | 0.889 | 0.969 | 2.8 |
| drforest.mmd | 48/48 | 8.50 | 0.361 | 0.363 | 0.038 | 1 | 0.022 | 0.553 | 0.928 | 0.985 | 11.3 |
| distreebution.crps_rf_tuned | 48/48 | 8.84 | 0.373 | 0.367 | 0.038 | 0 | 0.012 | 0.504 | 0.901 | 0.975 | 16.9 |
| drforest.tuned | 48/48 | 8.94 | 0.360 | 0.363 | 0.037 | 0 | 0.022 | 0.554 | 0.928 | 0.985 | 34.4 |
| mboostrs.GaussianLSS | 48/48 | 9.69 | 0.302 | 0.349 | 0.031 | 0 | 0.029 | 0.526 | 0.915 | 0.972 | 1.1 |
| lightgbm.quantiles | 48/48 | 10.06 | 0.367 | 0.370 | 0.038 | 1 | 0.025 | 0.450 | 0.840 | 0.958 | 2.5 |
| drforest.cart | 48/48 | 10.25 | 0.357 | 0.357 | 0.037 | 0 | 0.022 | 0.551 | 0.926 | 0.985 | 6.3 |
| distreebution.pmqrf | 48/48 | 10.44 | 0.367 | 0.361 | 0.043 | 0 | 0.012 | 0.498 | 0.897 | 0.973 | 91.0 |
| distreebution.crps_rf | 48/48 | 10.84 | 0.369 | 0.360 | 0.043 | 0 | 0.012 | 0.501 | 0.899 | 0.973 | 6.6 |
| catboost.uncertainty | 48/48 | 13.19 | 0.327 | 0.350 | 0.049 | 1 | 0.031 | 0.484 | 0.893 | 0.962 | 1.9 |
| ngboost.normal | 48/48 | 13.75 | 0.316 | 0.337 | 0.076 | 0 | 0.030 | 0.516 | 0.903 | 0.967 | 15.7 |
| qrf | 48/48 | 14.62 | 0.353 | 0.348 | 0.075 | 0 | 0.013 | 0.493 | 0.880 | 0.959 | 3.2 |
| reference.gaussian_linear | 48/48 | 15.81 | 0.219 | 0.303 | 0.132 | 1 | 0.031 | 0.569 | 0.913 | 0.973 | 0.0 |
| mboostrs.LSS_select_tree | 48/48 | 17.56 | 0.321 | 0.319 | 0.118 | 0 | 0.020 | 0.492 | 0.893 | 0.972 | 12.7 |
| hessboost.normal | 48/48 | 18.75 | 0.170 | < −10 | 0.196 | 0 | 0.029 | 0.551 | 0.903 | 0.967 | 0.2 |
| reference.climatology | 48/48 | 20.69 | 0.000 | 0.000 | 0.704 | 0 | 0.011 | 0.499 | 0.900 | 0.978 | 0.0 |

### mboostrs.LSS_select against each arm

| Other arm | Tasks | CRPS ratio (geometric mean) | 95% interval | Wins | Ties | Losses | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| hessboost.normal | 16 | 0.201 | 0.015–0.897 | 14 | 1 | 1 | 0.0027 |
| reference.climatology | 16 | 0.608 | 0.511–0.710 | 16 | 0 | 0 | 0.0000 |
| reference.gaussian_linear | 16 | 0.909 | 0.871–0.946 | 14 | 2 | 0 | 0.0002 |
| mboostrs.LSS_select_tree | 16 | 0.929 | 0.890–0.976 | 14 | 1 | 1 | 0.0042 |
| ngboost.normal | 16 | 0.964 | 0.938–0.994 | 15 | 0 | 1 | 0.0042 |
| qrf | 16 | 0.973 | 0.933–1.030 | 12 | 0 | 4 | 0.0443 |
| catboost.uncertainty | 16 | 0.978 | 0.923–1.053 | 14 | 0 | 2 | 0.0443 |
| drforest.cart | 16 | 0.984 | 0.947–1.026 | 11 | 2 | 3 | 0.1591 |
| mboostrs.GaussianLSS | 16 | 0.985 | 0.973–0.994 | 7 | 9 | 0 | 0.0122 |
| distreebution.crps_rf | 16 | 0.992 | 0.956–1.042 | 11 | 1 | 4 | 0.1928 |
| distreebution.pmqrf | 16 | 0.993 | 0.957–1.042 | 11 | 1 | 4 | 0.2114 |
| drforest.tuned | 16 | 0.994 | 0.950–1.053 | 10 | 2 | 4 | 0.2312 |
| drforest.mmd | 16 | 0.994 | 0.950–1.053 | 10 | 2 | 4 | 0.2522 |
| mboostrs.LSS_select_noncyclic | 16 | 1.001 | 1.000–1.002 | 0 | 16 | 0 | 0.0250 |
| distreebution.crps_rf_tuned | 16 | 1.002 | 0.959–1.066 | 11 | 0 | 5 | 0.3484 |
| mboostrs.quantiles | 16 | 1.003 | 0.988–1.022 | 6 | 7 | 3 | 0.5966 |
| hessboost.tuned | 16 | 1.006 | 0.973–1.062 | 10 | 4 | 2 | 0.0290 |
| lightgbm.quantiles | 16 | 1.008 | 0.959–1.073 | 11 | 1 | 4 | 0.4037 |
| mboostrs.fit | 16 | 1.015 | 0.979–1.070 | 7 | 7 | 2 | 0.2114 |
| mboostrs.fit_lss_trees | 16 | 1.015 | 0.979–1.070 | 7 | 7 | 2 | 0.2114 |

### mboostrs.fit against each arm

| Other arm | Tasks | CRPS ratio (geometric mean) | 95% interval | Wins | Ties | Losses | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| hessboost.normal | 16 | 0.198 | 0.015–0.885 | 16 | 0 | 0 | 0.0000 |
| reference.climatology | 16 | 0.599 | 0.504–0.702 | 16 | 0 | 0 | 0.0000 |
| reference.gaussian_linear | 16 | 0.895 | 0.843–0.944 | 11 | 5 | 0 | 0.0003 |
| mboostrs.LSS_select_tree | 16 | 0.916 | 0.884–0.946 | 14 | 1 | 1 | 0.0002 |
| ngboost.normal | 16 | 0.949 | 0.919–0.976 | 13 | 1 | 2 | 0.0010 |
| qrf | 16 | 0.959 | 0.936–0.984 | 13 | 1 | 2 | 0.0092 |
| catboost.uncertainty | 16 | 0.964 | 0.932–0.994 | 10 | 2 | 4 | 0.0443 |
| drforest.cart | 16 | 0.969 | 0.933–1.008 | 9 | 2 | 5 | 0.1439 |
| mboostrs.GaussianLSS | 16 | 0.970 | 0.922–1.005 | 4 | 7 | 5 | 0.4954 |
| distreebution.crps_rf | 16 | 0.977 | 0.948–1.009 | 10 | 2 | 4 | 0.1439 |
| distreebution.pmqrf | 16 | 0.978 | 0.950–1.009 | 10 | 2 | 4 | 0.1297 |
| drforest.tuned | 16 | 0.979 | 0.944–1.015 | 9 | 2 | 5 | 0.2312 |
| drforest.mmd | 16 | 0.980 | 0.944–1.015 | 9 | 2 | 5 | 0.2312 |
| mboostrs.LSS_select | 16 | 0.985 | 0.934–1.021 | 2 | 7 | 7 | 0.2114 |
| mboostrs.LSS_select_noncyclic | 16 | 0.986 | 0.936–1.022 | 2 | 6 | 8 | 0.1297 |
| distreebution.crps_rf_tuned | 16 | 0.987 | 0.958–1.019 | 8 | 3 | 5 | 0.3225 |
| mboostrs.quantiles | 16 | 0.989 | 0.936–1.031 | 6 | 2 | 8 | 0.7057 |
| hessboost.tuned | 16 | 0.991 | 0.971–1.009 | 7 | 3 | 6 | 0.8603 |
| lightgbm.quantiles | 16 | 0.993 | 0.967–1.020 | 8 | 2 | 6 | 0.5282 |
| mboostrs.fit_lss_trees | 16 | 1.000 | 1.000–1.000 | 0 | 16 | 0 | – |

### Excess CRPS over the true distribution, by task

| Task | mboostrs.LSS_select_noncyclic | mboostrs.LSS_select | mboostrs.quantiles | mboostrs.fit | mboostrs.fit_lss_trees | hessboost.tuned | drforest.mmd | distreebution.crps_rf_tuned | drforest.tuned | mboostrs.GaussianLSS | lightgbm.quantiles | drforest.cart | distreebution.pmqrf | distreebution.crps_rf | catboost.uncertainty | ngboost.normal | qrf | reference.gaussian_linear | mboostrs.LSS_select_tree | hessboost.normal | reference.climatology |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_hetero_gauss@500 | 0.017 | 0.023 | 0.034 | 0.016 | 0.016 | 0.082 | 0.207 | 0.160 | 0.206 | 0.022 | 0.140 | 0.203 | 0.146 | 0.150 | 0.221 | 0.110 | 0.167 | 0.225 | 0.311 | 0.235 | 2.226 |
| S1_hetero_gauss@5000 | 0.003 | 0.005 | 0.005 | 0.004 | 0.004 | 0.016 | 0.052 | 0.056 | 0.052 | 0.005 | 0.042 | 0.057 | 0.056 | 0.056 | 0.025 | 0.020 | 0.081 | 0.202 | 0.109 | 0.068 | 2.219 |
| S2_student_t3@500 | 0.026 | 0.027 | 0.033 | 0.063 | 0.063 | 0.063 | 0.131 | 0.099 | 0.132 | 0.038 | 0.107 | 0.134 | 0.103 | 0.106 | 0.179 | 0.109 | 0.137 | 0.151 | 0.243 | 0.214 | 1.484 |
| S2_student_t3@5000 | 0.007 | 0.007 | 0.005 | 0.030 | 0.030 | 0.017 | 0.035 | 0.039 | 0.035 | 0.027 | 0.036 | 0.037 | 0.039 | 0.039 | 0.036 | 0.035 | 0.079 | 0.145 | 0.086 | 15.374 | 1.456 |
| S3_gamma@500 | 0.023 | 0.021 | 0.046 | 0.077 | 0.077 | 0.054 | 0.064 | 0.078 | 0.064 | 0.052 | 0.083 | 0.064 | 0.080 | 0.078 | 0.098 | 0.106 | 0.105 | 0.133 | 0.102 | 0.357 | 0.304 |
| S3_gamma@5000 | 0.002 | 0.002 | 0.020 | 0.049 | 0.049 | 0.006 | 0.013 | 0.016 | 0.014 | 0.034 | 0.025 | 0.015 | 0.016 | 0.016 | 0.030 | 0.032 | 0.052 | 0.129 | 0.031 | 0.195 | 0.292 |
| S4_lognormal@500 | 0.023 | 0.023 | 0.066 | 0.043 | 0.043 | 0.057 | 0.087 | 0.086 | 0.090 | 0.105 | 0.089 | 0.086 | 0.102 | 0.098 | 0.194 | 0.194 | 0.135 | 0.338 | 0.155 | 3.506 | 0.727 |
| S4_lognormal@5000 | 0.001 | 0.001 | 0.035 | 0.005 | 0.005 | 0.008 | 0.020 | 0.025 | 0.020 | 0.062 | 0.031 | 0.022 | 0.025 | 0.024 | 0.039 | 0.052 | 0.068 | 0.295 | 0.049 | 578184539.167 | 0.722 |
| S5_bimodal@500 | 0.136 | 0.136 | 0.047 | 0.165 | 0.165 | 0.148 | 0.051 | 0.059 | 0.051 | 0.137 | 0.090 | 0.054 | 0.076 | 0.073 | 0.204 | 0.190 | 0.104 | 0.160 | 0.285 | 0.257 | 0.453 |
| S5_bimodal@5000 | 0.104 | 0.104 | 0.011 | 0.137 | 0.137 | 0.108 | 0.011 | 0.014 | 0.012 | 0.104 | 0.029 | 0.011 | 0.017 | 0.016 | 0.117 | 0.117 | 0.058 | 0.148 | 0.150 | 0.153 | 0.460 |
| S6_skew_flip@500 | 0.029 | 0.030 | 0.021 | 0.037 | 0.037 | 0.049 | 0.032 | 0.043 | 0.034 | 0.040 | 0.059 | 0.036 | 0.051 | 0.049 | 0.070 | 0.067 | 0.083 | 0.045 | 0.089 | 0.112 | 0.156 |
| S6_skew_flip@5000 | 0.023 | 0.024 | 0.004 | 0.034 | 0.034 | 0.024 | 0.010 | 0.010 | 0.010 | 0.036 | 0.019 | 0.020 | 0.014 | 0.013 | 0.042 | 0.045 | 0.050 | 0.037 | 0.043 | 0.238 | 0.149 |
| S7_interaction@500 | 0.593 | 0.595 | 0.604 | 0.398 | 0.398 | 0.555 | 0.588 | 0.561 | 0.588 | 0.595 | 0.303 | 0.622 | 0.570 | 0.606 | 0.368 | 0.649 | 0.493 | 0.670 | 0.599 | 0.593 | 1.004 |
| S7_interaction@5000 | 0.571 | 0.572 | 0.562 | 0.114 | 0.114 | 0.077 | 0.132 | 0.079 | 0.132 | 0.572 | 0.080 | 0.275 | 0.191 | 0.183 | 0.035 | 0.352 | 0.143 | 0.649 | 0.298 | 0.225 | 0.998 |
| S8_linear@500 | 0.013 | 0.017 | 0.027 | 0.012 | 0.012 | 0.091 | 0.129 | 0.088 | 0.129 | 0.016 | 0.107 | 0.128 | 0.092 | 0.092 | 0.156 | 0.083 | 0.111 | 0.014 | 0.200 | 0.161 | 0.742 |
| S8_linear@5000 | 0.001 | 0.001 | 0.002 | 0.001 | 0.001 | 0.015 | 0.033 | 0.033 | 0.033 | 0.001 | 0.033 | 0.032 | 0.032 | 0.033 | 0.018 | 0.019 | 0.058 | 0.000 | 0.071 | 0.047 | 0.741 |

### Log score, parametric arms (mean rank over 15 tasks)

- mboostrs.LSS_select_noncyclic: 2.27 (runs with a zero-density test row: 0)
- mboostrs.LSS_select: 3.40 (runs with a zero-density test row: 0)
- hessboost.tuned: 4.87 (runs with a zero-density test row: 0)
- mboostrs.fit: 5.03 (runs with a zero-density test row: 0)
- mboostrs.fit_lss_trees: 5.03 (runs with a zero-density test row: 0)
- mboostrs.GaussianLSS: 5.27 (runs with a zero-density test row: 1)
- catboost.uncertainty: 7.33 (runs with a zero-density test row: 0)
- mboostrs.LSS_select_tree: 7.53 (runs with a zero-density test row: 0)
- ngboost.normal: 7.60 (runs with a zero-density test row: 0)
- reference.gaussian_linear: 8.20 (runs with a zero-density test row: 0)
- hessboost.normal: 9.47 (runs with a zero-density test row: 0)

## OpenML-CTR23

35 tasks. Mean rank, gap to best and best-on count use the 33 tasks completed by every arm that finished at least 90% of its runs; other arms show a dash.

| Arm | Completed | Mean rank | Skill, median | Skill, mean | Median gap to best | Best on | Calibration MAE | Cov 50 | Cov 90 | Cov 98 | Median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm.quantiles | 105/105 | 3.39 | 0.686 | 0.592 | 0.011 | 14 | 0.049 | 0.484 | 0.846 | 0.968 | 12.7 |
| qrf | 105/105 | 4.97 | 0.621 | 0.562 | 0.106 | 6 | 0.076 | 0.586 | 0.885 | 0.951 | 5.9 |
| distreebution.crps_rf_tuned | 105/105 | 5.85 | 0.592 | 0.548 | 0.158 | 1 | 0.067 | 0.620 | 0.931 | 0.980 | 68.4 |
| hessboost.tuned | 105/105 | 6.64 | 0.592 | 0.540 | 0.119 | 2 | 0.038 | 0.488 | 0.867 | 0.951 | 13.5 |
| catboost.uncertainty | 105/105 | 7.21 | 0.659 | 0.521 | 0.167 | 1 | 0.045 | 0.488 | 0.879 | 0.958 | 7.8 |
| mboostrs.fit | 105/105 | 8.14 | 0.607 | 0.517 | 0.210 | 2 | 0.071 | 0.557 | 0.825 | 0.890 | 17.7 |
| mboostrs.fit_lss_trees | 105/105 | 8.14 | 0.607 | 0.517 | 0.210 | 2 | 0.071 | 0.557 | 0.825 | 0.890 | 17.6 |
| drforest.tuned | 102/105 | 9.26 | 0.538 | 0.524 | 0.294 | 1 | 0.068 | 0.670 | 0.960 | 0.992 | 119.7 |
| ngboost.normal | 105/105 | 9.30 | 0.649 | 0.494 | 0.231 | 0 | 0.045 | 0.498 | 0.892 | 0.964 | 49.9 |
| drforest.cart | 105/105 | 9.59 | 0.530 | 0.509 | 0.291 | 1 | 0.077 | 0.675 | 0.961 | 0.992 | 17.9 |
| drforest.mmd | 102/105 | 9.85 | 0.536 | 0.522 | 0.300 | 0 | 0.068 | 0.669 | 0.960 | 0.992 | 38.2 |
| distreebution.crps_rf | 105/105 | 9.97 | 0.480 | 0.485 | 0.295 | 2 | 0.061 | 0.612 | 0.937 | 0.986 | 16.8 |
| mboostrs.quantiles | 102/105 | 10.52 | 0.477 | 0.467 | 0.397 | 1 | 0.024 | 0.525 | 0.898 | 0.978 | 119.0 |
| mboostrs.LSS_select_tree | 105/105 | 11.52 | 0.574 | 0.463 | 0.402 | 0 | 0.043 | 0.567 | 0.914 | 0.978 | 33.4 |
| mboostrs.LSS_select | 105/105 | 12.59 | 0.477 | 0.404 | 0.506 | 0 | 0.042 | 0.539 | 0.917 | 0.980 | 19.8 |
| mboostrs.GaussianLSS | 105/105 | 14.62 | 0.380 | < −10 | 0.739 | 0 | 0.053 | 0.582 | 0.930 | 0.980 | 2.8 |
| hessboost.normal | 105/105 | 14.82 | 0.114 | < −10 | 1.553 | 0 | 0.066 | 0.429 | 0.912 | 0.972 | 0.3 |
| reference.gaussian_linear | 105/105 | 15.52 | 0.348 | 0.314 | 0.730 | 2 | 0.052 | 0.617 | 0.919 | 0.971 | 0.0 |
| reference.climatology | 105/105 | 18.12 | 0.000 | 0.000 | 2.488 | 1 | 0.042 | 0.555 | 0.913 | 0.985 | 0.0 |
| distreebution.pmqrf | 10/105 | – | 0.413 | 0.413 | 876.654 | 0 | 0.028 | 0.578 | 0.942 | 0.991 | 662.0 |
| mboostrs.LSS_select_noncyclic | 94/105 | – | 0.438 | 0.424 | 0.500 | 0 | 0.028 | 0.463 | 0.907 | 0.978 | 123.4 |

### mboostrs.LSS_select against each arm

| Other arm | Tasks | CRPS ratio (geometric mean) | 95% interval | Wins | Ties | Losses | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| hessboost.normal | 35 | 0.080 | 0.012–0.378 | 21 | 0 | 14 | 0.0107 |
| distreebution.pmqrf | 2 | 0.482 | 0.270–0.861 | 2 | 0 | 0 | – |
| reference.climatology | 35 | 0.522 | 0.439–0.621 | 32 | 0 | 3 | 0.0000 |
| mboostrs.GaussianLSS | 35 | 0.736 | 0.490–0.934 | 15 | 20 | 0 | 0.0000 |
| reference.gaussian_linear | 35 | 1.035 | 0.797–1.562 | 28 | 0 | 7 | 0.0107 |
| mboostrs.LSS_select_noncyclic | 30 | 1.044 | 0.999–1.103 | 3 | 18 | 9 | 0.0081 |
| mboostrs.LSS_select_tree | 35 | 1.152 | 1.039–1.292 | 10 | 5 | 20 | 0.0161 |
| distreebution.crps_rf | 35 | 1.167 | 0.988–1.380 | 11 | 3 | 21 | 0.0300 |
| mboostrs.quantiles | 34 | 1.204 | 1.045–1.440 | 6 | 6 | 22 | 0.0026 |
| drforest.mmd | 34 | 1.221 | 1.051–1.434 | 8 | 1 | 25 | 0.0012 |
| drforest.cart | 35 | 1.222 | 1.050–1.435 | 9 | 1 | 25 | 0.0015 |
| drforest.tuned | 34 | 1.231 | 1.056–1.453 | 8 | 1 | 25 | 0.0010 |
| ngboost.normal | 35 | 1.359 | 1.168–1.615 | 8 | 2 | 25 | 0.0005 |
| distreebution.crps_rf_tuned | 35 | 1.396 | 1.176–1.677 | 5 | 2 | 28 | 0.0000 |
| catboost.uncertainty | 35 | 1.576 | 1.293–1.972 | 7 | 1 | 27 | 0.0000 |
| qrf | 35 | 1.582 | 1.291–1.993 | 6 | 0 | 29 | 0.0000 |
| hessboost.tuned | 35 | 1.590 | 1.282–2.042 | 4 | 2 | 29 | 0.0000 |
| mboostrs.fit | 35 | 1.675 | 1.280–2.351 | 8 | 3 | 24 | 0.0001 |
| mboostrs.fit_lss_trees | 35 | 1.675 | 1.282–2.315 | 8 | 3 | 24 | 0.0001 |
| lightgbm.quantiles | 35 | 1.796 | 1.438–2.319 | 2 | 4 | 29 | 0.0000 |

### mboostrs.fit against each arm

| Other arm | Tasks | CRPS ratio (geometric mean) | 95% interval | Wins | Ties | Losses | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| distreebution.pmqrf | 2 | 0.038 | 0.003–0.434 | 2 | 0 | 0 | – |
| hessboost.normal | 35 | 0.048 | 0.008–0.218 | 30 | 1 | 4 | 0.0000 |
| reference.climatology | 35 | 0.312 | 0.203–0.449 | 33 | 0 | 2 | 0.0000 |
| mboostrs.GaussianLSS | 35 | 0.439 | 0.262–0.659 | 28 | 2 | 5 | 0.0000 |
| mboostrs.LSS_select | 35 | 0.597 | 0.429–0.784 | 24 | 3 | 8 | 0.0001 |
| reference.gaussian_linear | 35 | 0.618 | 0.489–0.781 | 32 | 1 | 2 | 0.0000 |
| mboostrs.LSS_select_noncyclic | 30 | 0.683 | 0.529–0.846 | 19 | 3 | 8 | 0.0020 |
| mboostrs.LSS_select_tree | 35 | 0.688 | 0.492–0.868 | 25 | 2 | 8 | 0.0001 |
| distreebution.crps_rf | 35 | 0.696 | 0.459–0.931 | 20 | 1 | 14 | 0.0840 |
| mboostrs.quantiles | 34 | 0.712 | 0.568–0.875 | 19 | 1 | 14 | 0.0227 |
| drforest.mmd | 34 | 0.719 | 0.484–0.929 | 19 | 1 | 14 | 0.0391 |
| drforest.tuned | 34 | 0.724 | 0.484–0.944 | 19 | 1 | 14 | 0.0426 |
| drforest.cart | 35 | 0.729 | 0.500–0.944 | 19 | 2 | 14 | 0.0557 |
| ngboost.normal | 35 | 0.811 | 0.599–0.986 | 23 | 0 | 12 | 0.0438 |
| distreebution.crps_rf_tuned | 35 | 0.833 | 0.571–1.075 | 13 | 3 | 19 | 0.4708 |
| catboost.uncertainty | 35 | 0.941 | 0.715–1.128 | 14 | 3 | 18 | 0.7038 |
| qrf | 35 | 0.944 | 0.666–1.164 | 12 | 1 | 22 | 0.0421 |
| hessboost.tuned | 35 | 0.949 | 0.719–1.156 | 15 | 1 | 19 | 0.5436 |
| mboostrs.fit_lss_trees | 35 | 1.000 | 1.000–1.000 | 0 | 35 | 0 | – |
| lightgbm.quantiles | 35 | 1.072 | 0.782–1.310 | 4 | 0 | 31 | 0.0000 |

### Log score, parametric arms (mean rank over 28 tasks)

- hessboost.tuned: 2.50 (runs with a zero-density test row: 0)
- catboost.uncertainty: 3.79 (runs with a zero-density test row: 0)
- mboostrs.LSS_select_tree: 4.68 (runs with a zero-density test row: 0)
- ngboost.normal: 4.89 (runs with a zero-density test row: 0)
- mboostrs.LSS_select_noncyclic: 5.07 (runs with a zero-density test row: 1)
- mboostrs.LSS_select: 5.91 (runs with a zero-density test row: 0)
- hessboost.normal: 6.82 (runs with a zero-density test row: 0)
- mboostrs.GaussianLSS: 7.27 (runs with a zero-density test row: 4)
- mboostrs.fit: 7.79 (runs with a zero-density test row: 0)
- mboostrs.fit_lss_trees: 7.79 (runs with a zero-density test row: 0)
- reference.gaussian_linear: 9.50 (runs with a zero-density test row: 0)
