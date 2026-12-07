(legacy-benchmarks-archive)=
# Legacy benchmarks and engineering archive

This appendix collects earlier benchmark studies, single-family micro-benchmarks, conformal diagnostic studies, and internal engineering ablations produced across `mboostrs 0.2.0–0.2.12`. They are kept here in full for reproducibility and auditability, separated from the current **Part V — Benchmarks** so that Part V stays focused on the modern `0.2.13` **Explainability–Accuracy Frontier** (`mb.autofit()`, `mb.staged()`, ARD `brad`, and surrogate workflows).

:::{admonition} Important caveats when reading these archived pages
:class: warning

1. **Deprecated `mb.fit` API (`0.2.7–0.2.12`):** Most studies here benchmark the legacy `mb.fit()` / `autospec()` pipelines prior to `0.2.13`. They do **not** reflect the immutable 4-stage `mb.staged()` / `mb.autofit()` pipeline, ARD-weighted multivariate `brad` surfaces, or Kumo DGP-spec surrogate guidance introduced in `0.2.13`.
2. **Development exposure:** Several suites (notably the 95-table `heldout_competition`, the 10-table `competitive_shootout`, and later reruns of `fresh_heldout` with `0.2.11`) informed library remediation and tree-depth/stopping tuning during development; treat those as historical development records rather than fresh unseen evaluations.
3. **Point-in-time artifact commits:** Many JSON artifacts in this archive predate the public repository history or precede later `mboostrs-core` refactors; each page records its exact commit, version, and protocol.
:::

## How this archive is organized

- **Legacy `mb.fit` competitive suites:** The 95-table development comparison (`heldout_competition`), the earlier 55-table `0.2.9`/`0.2.11` `mb.fit` run (`fresh_heldout`), the pre-`brad` 150-table Kumo study (`kumo_tabular`), the tuned 10-table shootout (`competitive_shootout`), and the earlier predictive refresh.
- **Per-family, library & search evaluations:** Single-family studies (`Gamma`, `NegBin`, `Zero-Inflated`, `Beta`, `Student-t`, `Survival`, `Spatial`, `Multiclass`, `Public count/binary/spatial`) and historical specification-search / agent-search studies.
- **Uncertainty & conformal micro-studies:** Conformal coding, response-unit invariance, count rank calibration, and Gaussian scale development studies.
- **Component ablations and engineering history:** Stopping-rule ablations, chooser shootouts, interaction capacity, `nu` / `dlib` tuning studies, and iteration-speed gap-closing logs.

For current **`0.2.13`** numbers organized around **Driving stick** vs. **Automatic mode & the Explainability–Accuracy Frontier**, return to **[Part V — Summary of benchmark results](../benchmarks/where_we_stand.ipynb)**.
