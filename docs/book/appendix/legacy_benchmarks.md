(legacy-benchmarks-archive)=
# Legacy benchmarks and engineering archive

This appendix holds earlier benchmark studies, single-family micro-benchmarks, conformal checks, and internal tuning ablations from `mboostrs 0.2.0–0.2.12`. Keeping them here preserves reproducibility while leaving **Part V — Benchmarks** focused on the current `0.2.13` suites (`mb.autofit()`, `mb.staged()`, ARD `brad`, and Kumo/EpICL workflows).

:::{admonition} Caveats for archived studies
:class: warning

1. **Pre-`0.2.13` `mb.fit` API:** Most studies in this section benchmark the legacy `mb.fit()` and `autospec()` pipelines prior to `0.2.13`. They do not measure the four-stage `mb.staged()` / `mb.autofit()` pipeline, ARD-weighted multivariate `brad` surfaces, or Kumo DGP-spec guidance introduced in `0.2.13`.
2. **Development exposure:** Several suites (including the 95-table `heldout_competition`, the 13-dataset `competitive_shootout`, and the `0.2.11` rerun of `fresh_heldout`) informed tuning and tree-depth fixes during development. Read them as historical development records rather than fresh held-out checks.
3. **Older artifact commits:** Many JSON files here predate the public repository history or earlier core refactors. Each page records its exact commit, version, and protocol.
:::

## Contents of this archive

- **Legacy `mb.fit` competitive suites:** The 95-table development study (`heldout_competition`), the earlier 55-table `0.2.9`/`0.2.11` `mb.fit` run (`fresh_heldout`), the pre-`brad` 150-table Kumo study (`kumo_tabular`), the frozen 13-dataset shootout (`competitive_shootout`), and the earlier predictive refresh.
- **Per-family, library, and search evaluations:** Single-family studies (`Gamma`, `NegBin`, `Zero-Inflated`, `Beta`, `Student-t`, `Survival`, `Spatial`, `Multiclass`, and `Public count/binary/spatial`) and earlier specification-search studies.
- **Uncertainty and conformal micro-studies:** Conformal coding, response-unit invariance, count rank calibration, and Gaussian scale studies.
- **Component ablations and engineering history:** Stopping-rule ablations, chooser shootouts, interaction capacity, `nu` / `dlib` tuning studies, and iteration-speed notes.

For current `0.2.13` results organized by **Explicit specification** and **Automatic mode**, return to [Summary of benchmark results](../benchmarks/where_we_stand.ipynb).
