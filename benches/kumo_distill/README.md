# Kumo distillation study

Kumo Tabular (run locally through onceover's Kumo add-on) is used to find the
specification of a short distributional mboostrs model; the model is then
fitted to the real outcomes.

    K=~/.cache/mboostrs-venvs/kumo-rs/bin/python      # has onceover_kumo, polars, scipy, scikit-learn
    $K benches/kumo_distill/design.py 44957 5000      # designed Kumo experiments
    $K benches/kumo_distill/active.py 44957 5000      # active subspace
    .venv/bin/python benches/kumo_distill/stylized.py 44957 5000

Raw outputs go to benches/.cache/kumo_distill/; summaries to results/.
