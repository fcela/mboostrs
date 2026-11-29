# Tree-learner studies

Two per-table studies on the 95 development tables of the held-out comparison
(`../fit_heldout/data`, seed 5000 split, training rows capped at 4,000 and
test rows at 2,000, as in `../competitive_heldout/run_one.py`). Their results
are in `docs/benchmarks/btree_options/` and are read by the book's
tree-learner chapter (`docs/book/methodology/tree_learners.ipynb`).

- `catboost_ablation.py`: CatBoost at its defaults and with one ingredient
  changed at a time (depth 4, 300 iterations, no randomization, depthwise
  trees, no L2 leaf penalty, one-hot categoricals). Measures how much each of
  the published ideas contributes.
- `tree_options.py`: one mboostrs `btree` learner (depth 6, minbucket 5,
  `lambda_leaf=3`, histogram splits, `nu = 0.1`, up to 3,000 steps chosen on an
  inner 20% validation split) in six configurations of `grow`, `subsample` and
  `random_strength`. Chose the `btree` defaults.

```sh
PY=../../.venv/bin/python
$PY run_many.py catboost_ablation.py ../fit_heldout/data 5000 ../../docs/benchmarks/btree_options/catboost_ablation_dev95.jsonl
$PY run_many.py tree_options.py ../fit_heldout/data 5000 ../../docs/benchmarks/btree_options/tree_options_dev95.jsonl
```

The configurations name `grow`, `subsample` and `random_strength`
explicitly, so the study reproduces under any `btree` defaults.
