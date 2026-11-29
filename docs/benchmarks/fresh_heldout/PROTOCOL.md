# Held-out real-table benchmark: protocol

Written 2026-11-29, before any model was fitted to these tables. This file,
`selection.json`, and the scripts in `benches/fresh_heldout/` and
`benches/competitive_heldout/run_one.py` are committed and hashed in
`protocol.sha256` before the run starts. Any departure is recorded in
`DEVIATIONS.md`.

## Purpose

`mb.fit` has been adjusted after looking at results on the 95 real tables of
the held-out comparison and on the 10-task suite in `../unseen_heldout/`, so
neither measures how it performs on new data. This benchmark scores `mb.fit`
and the same competitors on real tables that no mboostrs development step has
used, and it is run once. No mboostrs code is changed between the first look at
these results and their publication.

## Tables

The candidates are every dataset in these OpenML suites: OpenML-CC18 (99),
AutoML Benchmark (218, 269, 271), the Grinsztajn et al. tabular benchmark
(297, 299, 334, 335, 336, 337), OpenML-CTR23 (353), TabZilla hard (379),
TabArena v0.1 (457), and AutoML Benchmark training datasets (293). Rules, in
order (`selection.json` lists every candidate excluded and why):

1. Exclude a dataset whose OpenML id is in the local scikit-learn OpenML cache
   on the development machine, in any of the three manifests of the 95
   development tables, or cited as an OpenML id anywhere in the repository,
   the book, or the session notes in `.remember/`.
2. Exclude a dataset whose name (lower-cased, letters and digits only) matches
   a development table, any of the 210 UCI candidates in
   `benches/fit_heldout/uci/metadata.json`, or any text in the repository.
3. Keep binary (two classes) and regression (numeric target) tasks; keep 500 to
   1,000,000 rows and at most 500 features; keep active datasets.
4. Drop datasets listed only in suite 293, which contains many artificial
   binarizations of regression tables.
5. Drop ten datasets that contain the same data as a development table under a
   different name (listed in `selection.json`, for example `MiamiHousing2016`
   and `miami_housing`).
6. When several versions share a name, keep the regression version over a
   binarized one, then the highest OpenML id.

This leaves 56 tables: 23 regression and 33 binary. All of them are used; there
is no sampling. A table that fails to download, or whose default target is not
of the kind listed, is dropped by `prep.py` before any model is run and listed
in the manifest's `skipped` field.

## Runs

- Libraries: `mboostrs` (`mb.fit(train, "y", seed=seed)`), CatBoost, LightGBM,
  XGBoost, and EBM at their defaults, plus a linear reference (ridge or
  logistic regression on standardized and one-hot encoded inputs). The arms
  are the ones in `benches/competitive_heldout/run_one.py`, unchanged except
  for reading the data directory from `HELDOUT_DATA_DIR`.
- Splits: seeds 7000, 7001, 7002; a random 80/20 split (stratified for binary
  tasks), then training rows capped at 4,000 and test rows at 2,000 by seeded
  subsampling, as in the 95-table study.
- One thread per job, eight concurrent jobs, 900 s limit per job, on the same
  Apple M4 machine. A job that times out or raises is a failure.
- Code under test: the mboostrs commit recorded in `provenance.json`, which must
  be committed before the run starts. Competitor versions are recorded there
  too.

## Analysis

Fixed in `benches/fresh_heldout/analyze.py`.

- Loss: test mean squared error (regression) or log loss (binary), averaged
  over the three seeds. A library that fails any seed on a table has no loss
  on that table.
- Ranks: on each table the five libraries are ranked by loss (the reference is
  not ranked). Libraries with no loss share the worst ranks.
- Primary results, reported for all tables and separately for regression and
  binary: each library's mean rank and number of first places; and, for
  mboostrs against each other library on the tables where both have a loss,
  the number of tables where mboostrs is better and worse, the median and
  geometric-mean loss ratio (mboostrs over competitor) with a bootstrap 95%
  interval for the geometric mean, and a two-sided Wilcoxon signed-rank test
  on the log ratios.
- Secondary: completed runs, median fit-plus-predict seconds, median binary
  expected calibration error (10 bins), and median coverage of nominal 90%
  prediction intervals on regression tables.
- Every result is reported, including tables where mboostrs does badly and
  failures of any library.

## After the run

If a harness defect (not a library's behaviour) breaks some jobs, it is fixed,
only the affected jobs are rerun, and the fix is recorded in `DEVIATIONS.md`.
Changes to mboostrs prompted by these results may be made afterwards, but any
later run on these tables is reported as a development measurement, and the
first run remains the held-out result.
