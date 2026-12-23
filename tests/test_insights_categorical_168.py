"""#168: insights() crashed with a formula-authoring ValueError when a string
categorical column was a strong enough predictor to enter the screened mains.
The additive fit built ``bbs(<column>)`` for every column with more than two
levels; a string column needs ``bols``/``brandom``."""

import warnings

import numpy as np
import polars as pl

import mboostrs


def _small_mixed(seed=168, n=1200):
    """A 3-level string group with a strong effect plus one numeric predictor."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 3, n)
    x = rng.normal(size=n)
    y = np.array([0.0, 4.0, 8.0])[group] + 0.5 * x + rng.normal(0, 0.5, n)
    return pl.DataFrame({"g": np.array(["a", "b", "c"])[group], "x": x, "y": y})


def _stepped_wedge():
    """The issue's reproduction: a stepped-wedge table with a string clinic id."""
    rng = np.random.default_rng(2801)
    clusters, n = 24, 40
    seq = np.repeat(np.arange(2, 7), [5, 5, 5, 5, 4])
    rng.shuffle(seq)
    ce = rng.normal(0, 3, clusters)
    rows = []
    for c in range(clusters):
        for p in range(1, 7):
            tr = int(p >= seq[c])
            mu = 50 + 2 * (p - 1) + 3 * tr + ce[c] + rng.normal(0, 0.4)
            for y in rng.normal(mu, 4, n):
                rows.append({"clinic_id": f"clinic_{c + 1:02d}", "period": p,
                             "treated": tr, "outcome": float(y)})
    return pl.DataFrame(rows)


def _term_for(findings, column):
    """The fitted term naming `column` in a measured finding, if any."""
    for f in findings:
        if f.basis != "measured":
            continue
        term = f.evidence.get("term", "")
        if term.startswith(("bols(", "brandom(", "bbs(")) and column in f.evidence.get("columns", []):
            return term
    return None


def test_string_categorical_predictor_gets_level_learner_not_bbs():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        findings = mboostrs.insights(_small_mixed(), "y", seed=0)
    assert findings
    term = _term_for(findings, "g")
    assert term is not None, [f.evidence.get("term") for f in findings]
    assert term.startswith(("bols(g)", "brandom(g")), term
    assert not term.startswith("bbs(")


def test_stepped_wedge_reproduction_does_not_raise():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        findings = mboostrs.insights(_stepped_wedge(), "outcome", seed=0)
    assert isinstance(findings, list)
    assert findings
    clinic_terms = [f.evidence.get("term", "") for f in findings
                    if "clinic_id" in f.evidence.get("columns", [])
                    and f.evidence.get("term")]
    assert clinic_terms, [f.evidence for f in findings]
    for term in clinic_terms:
        assert not term.startswith("bbs(clinic_id"), term
