"""Clustered assignment in the causal estimators (#87).

When a whole clinic receives a programme, its patients are not independent
units. A ``CausalSpec`` declares that unit with ``cluster=``; the estimators
then keep each cluster in one cross-fitting fold and count clusters, not rows,
as the independent units of the interval.
"""

import warnings

import numpy as np
import polars as pl
import pytest

import mboostrs as mb


def clinic_trial(clinics=60, per=80, seed=20261218, effect=0.0):
    """The reproduction of #87: treatment assigned by clinic, a clinic effect
    with standard deviation 1.5, and a true effect of ``effect``."""
    rng = np.random.default_rng(seed)
    clinic = np.repeat(np.arange(clinics), per)
    treat = rng.binomial(1, 0.5, clinics)[clinic]
    clinic_effect = rng.normal(0, 1.5, clinics)
    x = rng.normal(0, 1, clinics * per)
    y = effect * treat + 0.5 * x + clinic_effect[clinic] + rng.standard_t(3, clinics * per)
    return pl.DataFrame({"clinic_id": clinic, "clinic_program": treat,
                         "risk_score": x, "outcome": y})


def clinic_spec(**extra):
    return mb.causal.CausalSpec(
        treatment="clinic_program", outcome="outcome", covariates=("risk_score",),
        time_zero="clinic adoption", follow_up="patient outcome",
        adjustment_rationale="risk score is the measured baseline prognostic variable",
        **extra)


def clinic_level_se(frame):
    """The standard error of the difference in clinic means, the reference the
    issue compares against."""
    means = (frame.group_by("clinic_id", "clinic_program").agg(pl.col("outcome").mean()))
    treated = means.filter(pl.col("clinic_program") == 1)["outcome"].to_numpy()
    control = means.filter(pl.col("clinic_program") == 0)["outcome"].to_numpy()
    return float(np.sqrt(treated.var(ddof=1) / treated.size
                         + control.var(ddof=1) / control.size))


def quiet_aipw(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mb.causal.aipw(*args, **kwargs)


def test_declared_cluster_gives_a_clinic_level_interval():
    frame = clinic_trial()
    result = quiet_aipw(frame, clinic_spec(cluster="clinic_id"))
    reference = clinic_level_se(frame)
    assert 0.75 * reference < result.standard_error < 1.5 * reference
    lower, upper = result.interval
    assert lower < 0.0 < upper
    assert result.diagnostics["variance"] == "cluster_robust_influence"
    assert result.diagnostics["independent_units"] == 60
    assert result.diagnostics["degrees_of_freedom"] == 59
    assert "60 clusters" in result.describe()
    clinic = frame["clinic_id"].to_numpy()
    for label in np.unique(clinic):
        assert np.unique(result.fold_id[clinic == label]).size == 1


def test_declared_cluster_matches_explicit_grouped_folds():
    frame = clinic_trial(clinics=30, per=20)
    declared = quiet_aipw(frame, clinic_spec(cluster="clinic_id"), folds=5, seed=3)
    explicit = quiet_aipw(frame, clinic_spec(),
                          folds=mb.grouped_folds(frame["clinic_id"].to_numpy(), B=5, seed=3),
                          seed=3)
    assert declared.estimate == pytest.approx(explicit.estimate)
    assert declared.standard_error == pytest.approx(explicit.standard_error)


def test_undeclared_clustered_assignment_warns_with_the_column():
    frame = clinic_trial()
    with pytest.warns(UserWarning, match="cluster='clinic_id'") as record:
        mb.causal.aipw(frame, clinic_spec())
    message = next(str(w.message) for w in record if "cluster='clinic_id'" in str(w.message))
    assert "'clinic_id' (60 values)" in message


def test_no_assignment_warning_when_treatment_varies_within_clusters():
    frame = clinic_trial(clinics=30, per=20)
    rng = np.random.default_rng(5)
    frame = frame.with_columns(
        pl.Series("clinic_program", rng.binomial(1, 0.5, frame.height)),
        pl.Series("patient_id", np.arange(frame.height)))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mb.causal.aipw(frame, clinic_spec())
    assert not any("assigned by" in str(w.message) for w in record)


def test_no_assignment_warning_with_a_declared_cluster_or_grouped_folds():
    frame = clinic_trial(clinics=30, per=20)
    grouped = mb.grouped_folds(frame["clinic_id"].to_numpy(), B=5, seed=1)
    for spec, folds in ((clinic_spec(cluster="clinic_id"), 5), (clinic_spec(), grouped)):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            mb.causal.aipw(frame, spec, folds=folds)
        assert not any("assigned by" in str(w.message) for w in record)


def test_cluster_refuses_folds_that_split_clusters():
    frame = clinic_trial(clinics=30, per=20)
    spec = clinic_spec(cluster="clinic_id")
    rows = mb.stratified_folds(frame["clinic_program"].to_numpy(), B=5, seed=1)
    with pytest.raises(ValueError, match="without groups"):
        mb.causal.aipw(frame, spec, folds=rows)
    halves = frame["clinic_id"].to_numpy() * 2 + (np.arange(frame.height) % 2)
    with pytest.raises(ValueError, match="spans more than one"):
        mb.causal.aipw(frame, spec, folds=mb.grouped_folds(halves, B=5, seed=1))
    with pytest.raises(ValueError, match="exceeds the 30 clusters"):
        mb.causal.aipw(frame, spec, folds=31)


def test_coarser_grouped_folds_are_accepted_with_a_cluster():
    frame = clinic_trial(clinics=30, per=20)
    regions = frame["clinic_id"].to_numpy() // 3
    result = quiet_aipw(frame, clinic_spec(cluster="clinic_id"),
                        folds=mb.grouped_folds(regions, B=5, seed=1))
    assert result.diagnostics["independent_units"] == 10


def test_cluster_column_is_checked():
    frame = clinic_trial(clinics=30, per=20)
    with pytest.raises(ValueError, match="no column for cluster='site'"):
        mb.causal.aipw(frame, clinic_spec(cluster="site"))
    holed = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("clinic_id"))
        .alias("clinic_id"))
    with pytest.raises(ValueError, match="missing for 1 rows"):
        mb.causal.aipw(holed, clinic_spec(cluster="clinic_id"))
    with pytest.raises(ValueError, match="treatment or the outcome"):
        clinic_spec(cluster="outcome")
    with pytest.raises(ValueError, match="column name or None"):
        clinic_spec(cluster="")


def test_spec_records_the_cluster():
    spec = clinic_spec(cluster="clinic_id")
    assert "clustered by clinic_id" in spec.describe()
    assert spec.to_dict()["cluster"] == "clinic_id"
    assert clinic_spec().cluster is None


def test_cluster_bootstrap_resamples_clusters():
    frame = clinic_trial(clinics=20, per=15)
    result = quiet_aipw(frame, clinic_spec(cluster="clinic_id"), interval="bootstrap",
                        bootstrap_draws=8, mstop=40, tune=False)
    record = result.diagnostics["bootstrap"]
    assert record["unit"] == "cluster"
    assert record["n_failed"] == 0


def test_inside_overlap_standard_error_counts_clusters():
    frame = clinic_trial()
    result = quiet_aipw(frame, clinic_spec(cluster="clinic_id"))
    overlap = result.diagnostics["overlap"]
    assert overlap["n_inside"] == frame.height
    assert overlap["standard_error_inside"] == pytest.approx(result.standard_error, rel=1e-6)


def test_trap_report_names_the_assignment_column():
    frame = clinic_trial(clinics=30, per=20)
    report = mb.causal.causal_trap_report(frame, clinic_spec())
    names = [finding.name for finding in report.findings]
    assert "treatment_assigned_by_cluster" in names
    declared = mb.causal.causal_trap_report(frame, clinic_spec(cluster="clinic_id"))
    assert "treatment_assigned_by_cluster" not in [f.name for f in declared.findings]
    absent = mb.causal.causal_trap_report(frame, clinic_spec(cluster="site"))
    assert any(f.name == "columns_absent" and "site" in f.message for f in absent.findings)


def test_iv_effect_counts_clusters():
    rng = np.random.default_rng(11)
    clinics, per = 40, 30
    clinic = np.repeat(np.arange(clinics), per)
    z = rng.binomial(1, 0.5, clinics)[clinic].astype(float)
    shock = rng.normal(0, 1.5, clinics)[clinic]
    x = rng.normal(size=clinic.size)
    d = (rng.random(clinic.size) < 0.2 + 0.6 * z).astype(float)
    y = 0.5 * x + shock + rng.normal(size=clinic.size)
    frame = {"clinic_id": clinic, "z": z, "d": d, "x": x, "y": y}
    kw = dict(treatment="d", outcome="y", covariates=("x",), time_zero="offer",
              follow_up="one year", adjustment_rationale="x is the baseline covariate")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = mb.causal.iv_effect(frame, mb.causal.CausalSpec(**kw), "z", mstop=40, tune=False)
        clustered = mb.causal.iv_effect(frame, mb.causal.CausalSpec(**kw, cluster="clinic_id"),
                                        "z", mstop=40, tune=False)
    assert clustered.standard_error > 2 * rows.standard_error
    lower, upper = clustered.interval
    assert lower < 0.0 < upper


def test_effect_model_keeps_clusters_together_and_warns_about_its_intervals():
    frame = clinic_trial(clinics=30, per=20)
    with pytest.warns(UserWarning, match="still treat rows as independent"):
        fit = mb.causal.effect_model(frame, clinic_spec(cluster="clinic_id"),
                                     modifiers=("risk_score",), terms="smooth")
    assert fit is not None
