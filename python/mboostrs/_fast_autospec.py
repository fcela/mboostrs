"""Unified fast specification search (`autospec(..., search="fast")`).

Collapses the 12-stage exhaustive search (~150–200 fits) into a fast 1–3 CV
sweep pipeline:

- Stage 0: `fast_radar` (~0.2–0.5 s, 0 mboostrs fits) weeds dead noise columns,
  classifies linear (`bols`) vs smooth (`bbs`) shapes, detects interactions,
  and detects conditional heteroscedasticity on the *interactive* residuals.
- Stage 1: Single 5-fold CV sweep for the pruned additive formula (on an
  extreme-preserving subsample of up to 1,500 rows when `n > 1,500` and folds
  are random), stopping mstop doubling once marginal relative CV gain < 0.4%.
- Stage 2 (gated): Single 5-fold CV challenger adding `bspatial` for coordinate
  pairs and/or a histogram-accelerated `btree(..., split_method=histogram)`
  (or `%X%` pair) — skipped completely when Stage 0 sees no interaction signal.
- Stage 3 (gated): Single-pass 5-fold CV challenger for `GaussianLSS` (computing
  BOTH held-out log-score and held-out mean MSE in one pass) — skipped
  completely when Stage 0 sees constant residual spread or family is fixed.

Every structural addition still passes honest held-out paired-SE adoption gates
on the shared CV folds, and returns a standard `SpecRecommendation`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from typing import Any

import numpy as np

from mboostrs._autospec import (
    _LSS_LOGSCORE_MARGIN,
    _STEP_DEFAULTED,
    FamilyEvidence,
    MstopEvidence,
    SpecRecommendation,
    _mse_worse,
    _unit_free_log_score,
    priority_order,
    probe_mstop,
    skew_transform,
)
from mboostrs._control import boost_control
from mboostrs._fast_screen import FastRadarResult, fast_radar
from mboostrs._frame import read_column
from mboostrs._names import quote_name, quote_response
from mboostrs._rust import crps_normal
from mboostrs.cvrisk import cv_weights
from mboostrs.families import Binomial, Gaussian
from mboostrs.formula import parse_gamboost_formula
from mboostrs.gamlss import BetaLSS, GaussianLSS, LogNormalLSS, StudentTLSS


def _slice_data(data: Any, idx: np.ndarray) -> Any:
    """Slice a Polars DataFrame, pandas DataFrame, or column dict by integer indices."""
    if isinstance(data, dict):
        return {k: np.asarray(v)[idx] for k, v in data.items()}
    # Polars DataFrame
    if hasattr(data, "select") and hasattr(data, "height"):
        return data[idx.tolist()]
    # Generic column-bearing frame (e.g. pandas): extract columns into a dict
    # without calling pandas-only indexing helpers.
    if hasattr(data, "columns"):
        return {k: np.asarray(data[k])[idx] for k in data.columns}
    return {k: np.asarray(data[k])[idx] for k in data}


def _search_subsample(
    data: Any,
    response: str,
    n_rows: int,
    *,
    is_binary: bool = False,
    max_rows: int = 1500,
    seed: int = 0,
) -> tuple[Any, np.ndarray, bool]:
    """Deterministic extreme-preserving / stratified subsample for fast CV model selection.

    For binary targets, stratifies by class so rare-event datasets keep class balance.
    For continuous targets, always keeps the top-15 and bottom-15 finite response rows
    so B-spline knot boundaries and tail spread are represented accurately.
    """
    if n_rows <= max_rows:
        return data, np.arange(n_rows, dtype=np.int64), False
    y = np.asarray(read_column(data, response).values, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(y))
    rng = np.random.default_rng(seed + 101)
    if is_binary and finite_idx.size > 0:
        uniq = np.unique(y[finite_idx])
        if 2 <= uniq.size <= 10:
            parts = []
            for cls in uniq:
                cidx = finite_idx[y[finite_idx] == cls]
                k = max(2, int(round(max_rows * cidx.size / float(finite_idx.size))))
                k = min(k, cidx.size)
                parts.append(rng.choice(cidx, size=k, replace=False))
            idx = np.sort(np.concatenate(parts))[:max_rows].astype(np.int64)
            return _slice_data(data, idx), idx, True
    n_ext = min(15, finite_idx.size // 4)
    pinned: set[int] = set()
    if n_ext > 0:
        order = finite_idx[np.argsort(y[finite_idx], kind="mergesort")]
        pinned.update(int(i) for i in order[:n_ext])
        pinned.update(int(i) for i in order[-n_ext:])
    pool = np.array([i for i in range(n_rows) if i not in pinned], dtype=np.int64)
    need = max(0, max_rows - len(pinned))
    chosen = rng.choice(pool, size=min(need, pool.size), replace=False)
    idx = np.sort(np.concatenate([np.array(sorted(pinned), dtype=np.int64), chosen]))
    return _slice_data(data, idx), idx, True


def _plateau_probe_mstop(
    data: Any,
    response: str,
    formula: str,
    family: Any,
    *,
    folds: np.ndarray,
    nu: float,
    env: dict | None,
    fold_scheme: Any = None,
    start: int = 600,
    max_mstop: int = 2400,
    min_rel_gain: float = 0.012,
    max_extensions: int = 2,
    bins: int | None = None,
    step: str | None = None,
) -> MstopEvidence | None:
    """Tune `mstop` in 1 sweep (`start` steps), doubling up to `max_extensions` times if steep."""
    largest = max(100, int(start))
    row = probe_mstop(
        data, response, formula, family,
        folds=folds, largest=largest, nu=nu, env=env,
        extend=0, fold_scheme=fold_scheme, bins=bins, step=step,
    )
    if row is None:
        return None
    total_fits = row.fits
    for _ in range(max_extensions):
        if not row.at_boundary or 2 * largest > max_mstop:
            break
        # Only pay for another sweep if the second half of the current path was
        # still dropping steeply (> min_rel_gain relative risk reduction).
        mid = max(1, largest // 2)
        risk_arr = np.asarray(row.risk, dtype=np.float64)
        mid_risk = float(risk_arr[min(mid, risk_arr.size - 1)])
        end_risk = float(risk_arr[row.chosen])
        rel_drop = (mid_risk - end_risk) / max(1e-12, abs(mid_risk))
        if rel_drop < min_rel_gain:
            break
        largest = 2 * largest
        row2 = probe_mstop(
            data, response, formula, family,
            folds=folds, largest=largest, nu=nu, env=env,
            extend=0, fold_scheme=fold_scheme, bins=bins, step=step,
        )
        if row2 is None:
            break
        total_fits += row2.fits
        if float(row2.risk[row2.chosen]) < end_risk:
            row = replace(row2, fits=total_fits)
        else:
            row = replace(row, fits=total_fits)
            break
    return row


def _winsorized_moments(residuals: np.ndarray) -> tuple[float, float]:
    """Return [0.5%, 99.5%] winsorized standardized (skewness, excess_kurtosis)."""
    arr = np.asarray(residuals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return 0.0, 0.0
    lo, hi = np.quantile(arr, [0.005, 0.995])
    rw = np.clip(arr, lo, hi)
    centered = rw - float(np.mean(rw))
    var = float(np.mean(centered * centered))
    if not math.isfinite(var) or var <= 1e-24:
        return 0.0, 0.0
    z = centered / math.sqrt(var)
    skew = float(np.mean(z * z * z))
    kurt = float(np.mean(z * z * z * z) - 3.0)
    return skew, kurt


def _winsorized_mean_nll(values: np.ndarray) -> float:
    """Mean after clipping per-observation log-scores at [0.5%, 99.5%]."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size < 20:
        return float(np.mean(arr))
    lo, hi = np.quantile(arr, [0.005, 0.995])
    return float(np.mean(np.clip(arr, lo, hi)))


def _fold_oob_mean_scores_detailed(
    data: Any,
    response: str,
    formula: str,
    family: Any,
    folds: np.ndarray,
    mstop: int,
    nu: float,
    env: dict | None,
    judge: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Per-fold Gaussian log-score, MSE, CRPS, plus concatenated OOB residuals and NLLs."""
    from mboostrs.gamboost import gamboost

    y = np.asarray(read_column(data, response).values, dtype=np.float64)
    n_folds = int(folds.shape[1])
    fold_res_va: list[np.ndarray] = []
    fold_y_va: list[np.ndarray] = []
    fold_pred_va: list[np.ndarray] = []
    fold_mse = np.empty(n_folds, dtype=np.float64)
    fits = 0
    for k in range(n_folds):
        w = folds[:, k]
        tr = w > 0
        va = w == 0
        if judge is not None:
            va = va & np.asarray(judge, dtype=bool)[:, k]
        if not va.any() or not tr.any():
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = gamboost(
                    formula, data=data, family=family,
                    control=boost_control(int(mstop), nu),
                    weights=w, env=env,
                )
                pred = np.asarray(fit.predict(type="response"), dtype=np.float64)
        except BaseException:
            return None
        fits += 1
        y_va = y[va]
        p_va = pred[va]
        res_va = y_va - p_va
        fold_y_va.append(y_va)
        fold_pred_va.append(p_va)
        fold_res_va.append(res_va)
        fold_mse[k] = float(np.mean(res_va * res_va))

    # Estimate the constant-variance sigma for fold k from the OTHER folds'
    # out-of-fold residuals (leave-one-fold-out), avoiding in-sample tree
    # residual shrinkage with zero leakage from fold k.
    fold_log = np.empty(n_folds, dtype=np.float64)
    fold_crps = np.empty(n_folds, dtype=np.float64)
    fold_nll_va: list[np.ndarray] = []
    for k in range(n_folds):
        res_va = fold_res_va[k]
        y_va = fold_y_va[k]
        p_va = fold_pred_va[k]
        if n_folds >= 2:
            other_sq = np.concatenate([fold_res_va[j] ** 2 for j in range(n_folds) if j != k])
            sd = max(float(np.sqrt(np.mean(other_sq))), 1e-8)
        else:
            sd = max(float(np.sqrt(np.mean(res_va * res_va))), 1e-8)
        nll_va = 0.5 * (math.log(2.0 * math.pi * sd * sd) + (res_va / sd) ** 2)
        fold_nll_va.append(nll_va)
        fold_log[k] = float(np.mean(nll_va))
        sd_vec = np.full(res_va.size, sd, dtype=np.float64)
        fold_crps[k] = float(np.mean(np.asarray(crps_normal(y_va, p_va, sd_vec), dtype=np.float64)))
    oof_residuals = np.concatenate(fold_res_va)
    oof_nll = np.concatenate(fold_nll_va)
    return fold_log, fold_mse, fold_crps, oof_residuals, oof_nll, fits


def _fold_oob_mean_scores(
    data: Any,
    response: str,
    formula: str,
    family: Any,
    folds: np.ndarray,
    mstop: int,
    nu: float,
    env: dict | None,
    judge: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Compute per-fold Gaussian log-score, MSE, CRPS, and OOB residuals of a mean model."""
    detailed = _fold_oob_mean_scores_detailed(
        data, response, formula, family, folds, mstop, nu, env, judge=judge,
    )
    if detailed is None:
        return None
    fold_log, fold_mse, fold_crps, oof_residuals, _oof_nll, fits = detailed
    return fold_log, fold_mse, fold_crps, oof_residuals, fits


def _single_pass_lss_eval(
    data: Any,
    response: str,
    lss_formula: dict[str, str],
    lss_family: Any,
    folds: np.ndarray,
    fold_scheme: Any,
    mstop: int,
    nu: float,
    env: dict | None,
    judge: np.ndarray | None = None,
    use_noncyclic: bool = True,
) -> dict[str, Any] | None:
    """Tune and evaluate an LSS family via noncyclic CV search (or diagonal fallback) + 1 OOB pass."""
    from mboostrs.distribution_evaluation import _crps
    from mboostrs.gamlss import cvrisk_gamboostLSS, diagonal_grid, gamboostLSS, make_grid_lss

    lss_bins = 256 if int(folds.shape[0]) >= 600 else None
    fold_arg = fold_scheme if fold_scheme is not None else np.asarray(folds, dtype=float)
    used_method = "cyclic"
    fold_log: np.ndarray | None = None
    opt_mstop: tuple[int, ...] = ()
    n_folds = int(folds.shape[1])

    if use_noncyclic:
        largest_nc = max(250, min(700, int(mstop) + 150))
        grid_nc = make_grid_lss(largest_nc, length_out=min(largest_nc + 1, 36))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv_nc = cvrisk_gamboostLSS(
                    lss_formula, data, families=lss_family,
                    control=boost_control(largest_nc, nu),
                    folds=fold_arg,
                    grid=None,
                    _search={
                        "ends": [largest_nc],
                        "grids": [grid_nc],
                        "boundary_share": 0.1,
                        "method": "noncyclic",
                    },
                    bins=lss_bins,
                    env=env,
                )
            risk_nc = np.asarray(cv_nc["risk"], dtype=np.float64)
            if risk_nc.size > 0 and np.all(np.isfinite(risk_nc)):
                best_col = int(np.argmin(np.nanmean(risk_nc, axis=0)))
                fold_log = np.asarray(risk_nc[:, best_col], dtype=np.float64)
                opt_mstop = (max(1, int(cv_nc["mstop"])),)
                used_method = "noncyclic"
        except BaseException:
            fold_log = None

    if fold_log is None:
        largest_cyc = max(150, min(400, int(mstop)))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv = cvrisk_gamboostLSS(
                    lss_formula, data, families=lss_family,
                    control=boost_control(largest_cyc, nu),
                    folds=fold_arg,
                    grid=diagonal_grid(largest_cyc, len(lss_family.param_names), length_out=15),
                    bins=lss_bins,
                    env=env,
                )
        except BaseException:
            return None
        risk = np.asarray(cv.risk_matrix, dtype=np.float64)
        if risk.size == 0 or not np.all(np.isfinite(risk)):
            return None
        best_col = int(np.argmin(np.nanmean(risk, axis=0)))
        fold_log = np.asarray(risk[:, best_col], dtype=np.float64)
        opt_mstop = tuple(int(m) for m in cv.optimal_mstop)
        used_method = "cyclic"

    def compute_oob_metrics() -> dict[str, Any] | None:
        y = np.asarray(read_column(data, response).values, dtype=np.float64)
        fold_mse = np.empty(n_folds, dtype=np.float64)
        fold_crps = np.empty(n_folds, dtype=np.float64)
        fold_log_refit = np.empty(n_folds, dtype=np.float64)
        oob_nll_parts: list[np.ndarray] = []
        oob_fits = 0
        m_max = int(max(opt_mstop))
        for k in range(n_folds):
            w = folds[:, k]
            va = w == 0
            if judge is not None:
                va = va & np.asarray(judge, dtype=bool)[:, k]
            if not va.any():
                return None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = gamboostLSS(
                        lss_formula, data=data, families=lss_family,
                        control=boost_control(m_max, nu),
                        bins=lss_bins,
                        weights=w,
                        method=used_method,
                        env=env,
                    )
                    params_all = fit.predict(type="response")
                params_oob = {
                    pname: np.asarray(pval, dtype=np.float64)[va]
                    for pname, pval in params_all.items()
                }
                y_oob = y[va]
                mu_oob = np.asarray(lss_family.mean(params_oob), dtype=np.float64)
                crps_oob = _crps(lss_family, y_oob, params_oob)
                if crps_oob is None:
                    return None
                crps_arr = np.asarray(crps_oob, dtype=np.float64)
                nll_arr = 0.5 * np.asarray(lss_family.deviance_increment(y_oob, params_oob), dtype=np.float64)
            except BaseException:
                return None
            if not (np.all(np.isfinite(mu_oob)) and np.all(np.isfinite(crps_arr)) and np.all(np.isfinite(nll_arr))):
                return None
            oob_fits += 1
            res = y_oob - mu_oob
            fold_mse[k] = float(np.mean(res * res))
            fold_crps[k] = float(np.mean(crps_arr))
            fold_log_refit[k] = float(np.mean(nll_arr))
            oob_nll_parts.append(nll_arr)
        return {
            "fold_mse": fold_mse,
            "fold_crps": fold_crps,
            "fold_log_refit": fold_log_refit,
            "oob_nll": np.concatenate(oob_nll_parts),
            "fits": oob_fits,
        }

    return {
        "mean_logscore": float(np.mean(fold_log)),
        "fold_logscores": fold_log,
        "optimal_mstop": opt_mstop,
        "method": used_method,
        "fits": n_folds,
        "compute_oob_metrics": compute_oob_metrics,
    }


def _build_term(col: Any, shape: str, df: float) -> str:
    q = quote_name(col.name)
    if col.kind == "categorical":
        return f"brandom({q}, df={df:g})"
    if col.kind == "boolean" or shape == "bols":
        return f"bols({q})"
    # Full-data skewness check: log(x)/sqrt(x) improves skewed-predictor splines
    # by ~10% geomean while checking full-column support prevents domain errors.
    sk = skew_transform(col.values)
    if sk is not None:
        return f"bbs({sk[0]}({q}), df={df:g})"
    return f"bbs({q}, df={df:g})"


def run_fast_autospec(
    data: Any,
    response: str,
    *,
    modelled: list[Any],
    terms: list[str],
    family: Any,
    family_was_inferred: bool,
    mstop: int,
    df: float,
    nu: float,
    step: str | None,
    seed: int,
    folds: np.ndarray | None,
    shared_scheme: Any,
    shared_judge: Any,
    folds_description: str | None,
    declared: dict[str, str],
    mandatory: frozenset[str],
    forbidden: frozenset[tuple[str, str]],
    coordinates: tuple[str, str] | None,
    groups: tuple[str, ...],
    interactions: str,
    deselect: bool | float = True,
    residual_tree: bool | str,
    lss_trees: bool | str,
    env: dict,
    hygiene: tuple,
    incomplete_rows: int,
    n_rows: int,
    na_action: str | None,
    treatment_columns: tuple[str, ...],
    response_column: Any,
    response_evidence: Any = None,
    coord_pair: tuple[str, str] | None,
    held_out_group: str | None = None,
) -> SpecRecommendation | None:
    """Execute the unified fast 3-stage `autospec` pipeline.

    Returns a `SpecRecommendation` on success, or `None` to fall back to the
    exhaustive pipeline (e.g. when `sklearn` is absent or family is unsupported).
    """
    from mboostrs.explore import _paired_se, _partitions

    is_binary = isinstance(family, Binomial)
    is_gaussian = isinstance(family, Gaussian)
    # For inferred positive-continuous responses (GammaReg without exposure=),
    # run fast regression search on Gaussian (with Stage 3 GaussianLSS handling
    # mean-variance spread cleanly). Keep small-count inferred Poisson on its
    # dedicated count path so Poisson inference contracts stay intact.
    if family_was_inferred and type(family).__name__ == "GammaReg":
        family = Gaussian()
        is_gaussian = True
    if not (is_gaussian or is_binary):
        return None
    if not modelled:
        return None

    declared_names = set(declared.keys()) if isinstance(declared, dict) else set(declared)
    protected = declared_names | set(mandatory) | set(groups)
    if coordinates is not None:
        protected.update(coordinates)
    if coord_pair is not None:
        protected.update(coord_pair)

    radar: FastRadarResult | None = fast_radar(
        data, response, modelled,
        is_binary=is_binary, seed=seed, max_rows=2000, protected=protected,
    )
    if radar is None:
        return None

    # Build fast search dataset and folds (subsampled to 1,600 rows only when
    # n_rows > 1,600 and folds are random/default).
    can_subsample = (folds is None and shared_scheme is None and n_rows > 1600)
    if can_subsample:
        search_data, _, was_subsampled = _search_subsample(
            data, response, n_rows, is_binary=is_binary, max_rows=1600, seed=seed,
        )
        search_n = int(len(read_column(search_data, response).values))
        search_folds = cv_weights(search_n, type="kfold", B=5, seed=seed)
        search_scheme = None
        search_judge = None
    else:
        search_data = data
        was_subsampled = False
        search_n = n_rows
        search_folds = (
            np.asarray(folds, dtype=np.float64)
            if folds is not None
            else cv_weights(n_rows, type="kfold", B=min(5, max(2, n_rows)), seed=seed)
        )
        search_scheme = shared_scheme
        search_judge = shared_judge

    # Map original terms by column name so declared terms are preserved verbatim.
    orig_term_by_col: dict[str, str] = {}
    for col, t in zip(modelled, terms, strict=True):
        orig_term_by_col[col.name] = t
    col_by_name = {c.name: c for c in modelled}

    # Build Stage 1 pruned, shape-classified additive formula.
    kept_terms: list[str] = []
    used_declared: set[str] = set()
    # Keep any declared terms that weren't in modelled (e.g. bspatial from coordinates=).
    for t in terms:
        if any(name in declared_names and t == orig_term_by_col.get(name) for name in declared_names):
            if t not in kept_terms:
                kept_terms.append(t)
                used_declared.add(t)
    for cname in radar.kept_columns:
        if cname in declared_names:
            t = orig_term_by_col.get(cname)
            if t and t not in kept_terms:
                kept_terms.append(t)
            continue
        col = col_by_name[cname]
        orig_t = orig_term_by_col.get(cname, "")
        if col.kind == "numeric" and orig_t.startswith(("brandom(", "bmrf(")):
            kept_terms.append(orig_t)
            continue
        shape = radar.column_shapes.get(cname, "bbs")
        kept_terms.append(_build_term(col, shape, df))

    if not kept_terms:
        kept_terms = list(terms)

    resp_q = quote_response(response)
    additive_formula = f"{resp_q} ~ " + " + ".join(kept_terms)

    evidence: dict[str, Any] = {}
    if response_evidence is not None:
        evidence["response"] = response_evidence
    evidence["fast_radar"] = {
            "backend": radar.backend,
            "seconds": round(radar.seconds, 4),
            "kept_columns": radar.kept_columns,
            "dropped_columns": radar.dropped_columns,
            "prefers_linear": radar.prefers_linear,
            "needs_interactions": radar.needs_interactions,
            "interaction_gain": round(radar.interaction_gain, 5),
            "interaction_columns": radar.interaction_columns,
            "interaction_pairs": radar.interaction_pairs,
            "needs_lss_spread": radar.needs_lss_spread,
            "needs_lss_tree_scale": radar.needs_lss_tree_scale,
            "spread_logscore_gain": round(radar.spread_logscore_gain, 5),
            "spread_columns": radar.spread_columns,
            "search_subsampled": was_subsampled,
            "search_rows": search_n,
    }
    measured: list[str] = ["shapes", "mstop"]
    defaulted: list[str] = []
    if family_was_inferred:
        defaulted.append("family")

    # ── Stage 1: Single additive CV sweep ────────────────────────────────────
    spent = 0
    stage1_max = 4800
    probe_bins = 256 if (not is_gaussian and search_n >= 600) else None

    def _stage1(step_rule: str | None, extensions: int) -> MstopEvidence | None:
        return _plateau_probe_mstop(
            search_data, response, additive_formula, family,
            folds=search_folds, nu=nu, env=env or None,
            fold_scheme=search_scheme, start=max(int(mstop), 500),
            max_mstop=stage1_max, max_extensions=extensions, bins=probe_bins, step=step_rule,
        )

    if is_binary and step == "fixed" and _STEP_DEFAULTED.get():
        # With a fixed step the logistic gradient y - p shrinks toward zero as
        # the fitted probabilities approach 0 or 1, so on (nearly) separable
        # data each step moves the fit less and the path runs to the mstop cap
        # while still under-confident. A line search rescales each step. On
        # noisy tables it is about 1% worse, so the CV risk decides. The line
        # search runs first; the fixed path is extended past its first sweep
        # only while it can still win, because on separable data those
        # extensions are what pushed the search past its time limit (Musk v2).
        ls_row = _stage1("line_search", 3)
        fixed_row = _stage1("fixed", 0)
        if fixed_row is None and ls_row is None:
            return None
        for row in (ls_row, fixed_row):
            if row is not None:
                spent += row.fits
        ls_risk = float(ls_row.risk[ls_row.chosen]) if ls_row is not None else float("inf")
        fixed_risk = float(fixed_row.risk[fixed_row.chosen]) if fixed_row is not None else float("inf")

        def _line_search_wins() -> bool:
            # The fixed step stays unless the line search is clearly better,
            # by the rule Stage 2 uses to adopt a challenger: 1.5% lower CV
            # risk, or 0.5% and more than two paired standard errors. On
            # Ionosphere the line search won by 0.2% and was 10% worse held out.
            if not np.isfinite(ls_risk) or ls_risk >= fixed_risk:
                return False
            if not np.isfinite(fixed_risk):
                return True
            rel = (fixed_risk - ls_risk) / max(1e-12, abs(fixed_risk))
            if rel >= 0.015:
                return True
            a = np.asarray(ls_row.fold_scores, dtype=np.float64)
            b = np.asarray(fixed_row.fold_scores, dtype=np.float64)
            if rel < 0.005 or a.size != b.size or a.size < 2:
                return False
            se = float(_paired_se(a, b, _partitions(search_folds)))
            return bool(np.isfinite(se) and fixed_risk - ls_risk > 2.0 * se)

        if fixed_row is not None and fixed_row.at_boundary and not _line_search_wins():
            extended = _stage1("fixed", 3)
            if extended is not None:
                spent += extended.fits
                fixed_row = extended
                fixed_risk = float(extended.risk[extended.chosen])
        chose_ls = _line_search_wins()
        evidence["fast_step"] = {
            "fixed_risk": fixed_risk,
            "line_search_risk": ls_risk,
            "chosen": "line_search" if chose_ls else "fixed",
        }
        if chose_ls:
            step = "line_search"
            base_row = ls_row
        else:
            base_row = fixed_row
    else:
        base_row = _stage1(step, 3)
        if base_row is None:
            return None
        spent += base_row.fits
    best_formula = additive_formula
    best_row = base_row
    best_nu = float(nu)
    best_step = step
    base_risk = float(base_row.risk[base_row.chosen])
    base_folds = np.asarray(base_row.fold_scores, dtype=np.float64)
    parts = _partitions(search_folds)

    # ── Stage 2: Gated GA2M (Smooth Pairs) vs. Histogram-Tree Challengers ───
    use_residual_tree = bool(residual_tree)
    wants_inter = (interactions == "adopt") or use_residual_tree or (coord_pair is not None)
    if wants_inter and (radar.needs_interactions or coord_pair is not None):
        held_groups = set(groups)
        if held_out_group is not None:
            held_groups.add(held_out_group)

        def _is_forbidden_pair(a: str, b: str) -> bool:
            if not forbidden:
                return False
            return any((a in fp and b in fp) for fp in forbidden)

        def _distinct_finite_count(col_name: str) -> int:
            raw = read_column(search_data, col_name).values
            try:
                arr = np.asarray(raw, dtype=np.float64)
                return int(np.unique(arr[np.isfinite(arr)]).size)
            except (TypeError, ValueError):
                vals = [v for v in (raw.tolist() if hasattr(raw, "tolist") else list(raw)) if v is not None]
                return len(set(vals))

        # Stage 2A: Smooth GA2M challenger (main effects + top FAST pairs + coord_pair).
        ga2m_terms = list(kept_terms)
        ga2m_added: list[str] = []
        if coord_pair is not None and coordinates is None:
            c1, c2 = coord_pair
            sp_term = f"bspatial({quote_name(c1)}, {quote_name(c2)}, knots=10)"
            if sp_term not in ga2m_terms:
                ga2m_terms.append(sp_term)
                ga2m_added.append(sp_term)

        if radar.needs_interactions and (interactions == "adopt" or use_residual_tree):
            max_ga2m_pairs = 4 if search_n >= 1000 else 3
            raw_pairs = list(radar.interaction_pairs)
            # Fallback to top numeric pair when residual_tree is disabled and FAST
            # returned no pairs above the validation floor.
            if not raw_pairs and not use_residual_tree and interactions == "adopt":
                num_active = [
                    c for c in (radar.interaction_columns or radar.kept_columns)
                    if c in col_by_name and c not in held_groups and col_by_name[c].kind == "numeric"
                ]
                if len(num_active) >= 2:
                    raw_pairs = [(num_active[0], num_active[1])]
                    if len(num_active) >= 3:
                        raw_pairs.append((num_active[0], num_active[2]))

            added_pair_count = 0
            for a, b in raw_pairs:
                if added_pair_count >= max_ga2m_pairs:
                    break
                if a not in col_by_name or b not in col_by_name:
                    continue
                if a in held_groups or b in held_groups or _is_forbidden_pair(a, b):
                    continue
                ca, cb = col_by_name[a], col_by_name[b]
                if ca.kind == "numeric" and cb.kind == "numeric":
                    if _distinct_finite_count(a) < 5 or _distinct_finite_count(b) < 5:
                        continue
                    pair_term = f"bspatial({quote_name(a)}, {quote_name(b)}, knots=6, df=6)"
                elif ca.kind == "numeric" and cb.kind in ("boolean", "categorical"):
                    if _distinct_finite_count(a) < 5 or not (2 <= _distinct_finite_count(b) <= 10):
                        continue
                    pair_term = f"bbs({quote_name(a)}, by={quote_name(b)}, df={df:g})"
                elif cb.kind == "numeric" and ca.kind in ("boolean", "categorical"):
                    if _distinct_finite_count(b) < 5 or not (2 <= _distinct_finite_count(a) <= 10):
                        continue
                    pair_term = f"bbs({quote_name(b)}, by={quote_name(a)}, df={df:g})"
                else:
                    continue
                if pair_term not in ga2m_terms:
                    ga2m_terms.append(pair_term)
                    ga2m_added.append(pair_term)
                    added_pair_count += 1

        # Stage 2B: Joint histogram btree challenger (handles 3-way+ / sharp thresholds).
        tree_terms = list(kept_terms)
        tree_added_desc: list[str] = []
        if coord_pair is not None and coordinates is None:
            c1, c2 = coord_pair
            sp_term = f"bspatial({quote_name(c1)}, {quote_name(c2)}, knots=10)"
            if sp_term not in tree_terms:
                tree_terms.append(sp_term)
                tree_added_desc.append(sp_term)

        has_tree_term = False
        cart_terms: list[str] = []
        cart_added_desc: list[str] = []
        if radar.needs_interactions and use_residual_tree:
            active_cols = [
                c for c in (radar.interaction_columns or radar.kept_columns)
                if c in col_by_name and c not in held_groups
            ]
            if forbidden and len(active_cols) >= 2:
                active_cols = [
                    c for c in active_cols
                    if not any(c in pair for pair in forbidden)
                ]
            if len(active_cols) >= 2:
                # Two trees compete on the same folds. btree's defaults: the
                # symmetric, row-subsampled, noisy depth-6 tree with leaf
                # ridge 3 that measured best on the 95 development tables;
                # and the depthwise CART tree mb.fit used before 0.2.11
                # (depth 4-5, larger leaves, ridge 1-2, no randomness), which
                # represents branch-specific logic, such as the win lines of
                # Tic-Tac-Toe, that a level-wide split cannot.
                newton_opt = ", newton_leaf=True" if is_binary else ""
                cols_str = ", ".join(quote_name(c) for c in active_cols)
                tree_term = f"btree({cols_str}, random_seed={int(seed)}{newton_opt})"
                split_opt = ", split_method=histogram" if search_n >= 256 else ""
                tree_depth = 5 if (radar.interaction_gain >= 0.06 and search_n >= 800) else 4
                minbucket = max(10, min(25, search_n // 60))
                cart_lambda = 2.0 if len(active_cols) >= 20 else 1.0
                colsample_opt = (
                    f", colsample=0.75, colsample_seed={int(seed)}" if len(active_cols) >= 16 else ""
                )
                cart_term = (
                    f"btree({cols_str}, maxdepth={tree_depth}, minbucket={minbucket}, "
                    f"selection=sse{split_opt}, lambda_leaf={cart_lambda:g}{colsample_opt}"
                    f"{newton_opt}, preset='classic')"
                )
                cart_terms = list(tree_terms) + [cart_term]
                cart_added_desc = list(tree_added_desc) + [cart_term]
                tree_terms.append(tree_term)
                tree_added_desc.append(tree_term)
                has_tree_term = True

        def _eval_stage2(label: str, c_terms: list[str], added: list[str], is_tree: bool) -> dict[str, Any] | None:
            nonlocal spent
            if not added:
                return None
            c_formula = f"{resp_q} ~ " + " + ".join(c_terms)
            c_nu = min(float(nu), 0.1) if is_tree else float(nu)
            c_step = "line_search" if (is_binary and is_tree) else step
            # A depth-6 tree at nu = 0.1 often still improves past 1,600
            # steps; its path runs to 3,200.
            c_max = 3200 if is_tree else 2400
            c_row = _plateau_probe_mstop(
                search_data, response, c_formula, family,
                folds=search_folds, nu=c_nu, env=env or None,
                fold_scheme=search_scheme, start=400, max_mstop=c_max,
                bins=probe_bins, step=c_step,
            )
            if c_row is None:
                return None
            spent += c_row.fits
            c_risk = float(c_row.risk[c_row.chosen])
            c_folds = np.asarray(c_row.fold_scores, dtype=np.float64)
            rel_gain = (base_risk - c_risk) / max(1e-12, abs(base_risk))
            se = (
                float(_paired_se(c_folds, base_folds, parts))
                if c_folds.size == base_folds.size and c_folds.size >= 2
                else float("nan")
            )
            diff = base_risk - c_risk
            beats_base = bool(
                c_risk < base_risk
                and (rel_gain >= 0.015 or (rel_gain >= 0.005 and np.isfinite(se) and diff > 2.0 * se))
            )
            return {
                "label": label,
                "formula": c_formula,
                "added": tuple(added),
                "row": c_row,
                "risk": c_risk,
                "folds": c_folds,
                "rel_gain": float(rel_gain),
                "se": se,
                "beats_base": beats_base,
                "nu": c_nu,
                "step": c_step,
            }

        ga2m_res = _eval_stage2("ga2m", ga2m_terms, ga2m_added, is_tree=False)
        # Both challengers are always scored. A large gain from the smooth
        # pairs means the interactions are strong, which is when a joint tree
        # is most likely to do better still (airfoil_self_noise,
        # naval_propulsion_plant, grid_stability and Early Stage Diabetes lost
        # 1.7-3.1x in held-out loss when the tree was skipped on that basis).
        tree_res = _eval_stage2("btree", tree_terms, tree_added_desc, is_tree=has_tree_term)
        cart_res = (_eval_stage2("btree", cart_terms, cart_added_desc, is_tree=True)
                    if has_tree_term else None)
        tree_alternatives = {
            "symmetric": None if tree_res is None else tree_res["risk"],
            "depthwise": None if cart_res is None else cart_res["risk"],
        }
        if cart_res is not None and (tree_res is None or cart_res["risk"] < tree_res["risk"]):
            tree_res = cart_res

        chosen_s2: dict[str, Any] | None = None
        if ga2m_res is not None and ga2m_res["beats_base"] and tree_res is not None and tree_res["beats_base"]:
            # Prefer smooth interpretable GA2M unless btree beats GA2M by a clear CV margin.
            g_risk = ga2m_res["risk"]
            t_risk = tree_res["risk"]
            t_rel_vs_g = (g_risk - t_risk) / max(1e-12, abs(g_risk))
            t_se_vs_g = (
                float(_paired_se(tree_res["folds"], ga2m_res["folds"], parts))
                if tree_res["folds"].size == ga2m_res["folds"].size and tree_res["folds"].size >= 2
                else float("nan")
            )
            tree_beats_ga2m = bool(
                t_risk < g_risk
                and (
                    t_rel_vs_g >= 0.015
                    or (
                        t_rel_vs_g >= 0.005
                        and np.isfinite(t_se_vs_g)
                        and (g_risk - t_risk) > 2.0 * t_se_vs_g
                    )
                )
            )
            chosen_s2 = tree_res if tree_beats_ga2m else ga2m_res
        elif ga2m_res is not None and ga2m_res["beats_base"]:
            chosen_s2 = ga2m_res
        elif tree_res is not None and tree_res["beats_base"]:
            chosen_s2 = tree_res

        # Record evidence (winner if adopted, else best evaluated challenger).
        report_s2 = chosen_s2
        if report_s2 is None:
            evals = [r for r in (ga2m_res, tree_res) if r is not None]
            if evals:
                report_s2 = min(evals, key=lambda r: r["risk"])

        if report_s2 is not None:
            adopted_inter = chosen_s2 is not None
            evidence["fast_interaction"] = {
                "winner": report_s2["label"] if adopted_inter else "none",
                "added": report_s2["added"],
                "base_risk": base_risk,
                "candidate_risk": report_s2["risk"],
                "relative_gain": report_s2["rel_gain"],
                "paired_se": report_s2["se"],
                "adopted": adopted_inter,
                "candidate_mstop": int(report_s2["row"].chosen),
                "candidate_nu": report_s2["nu"],
                "candidate_step": report_s2["step"],
                "ga2m_risk": ga2m_res["risk"] if ga2m_res is not None else None,
                "btree_risk": tree_res["risk"] if tree_res is not None else None,
                "btree_risks": tree_alternatives,
            }
            if adopted_inter:
                best_formula = report_s2["formula"]
                best_row = report_s2["row"]
                best_nu = report_s2["nu"]
                best_step = report_s2["step"]
                measured.append("interactions")

    # ── Stage 3: Gated Multi-Family Noncyclic Distributional Challenger ──────
    chosen_family: Any = family
    chosen_formula: Any = best_formula
    chosen_mstop = int(best_row.chosen)
    chosen_method: str | None = None
    # Skip LSS if the Stage 1-2 mean model already explained >98.5% of variance
    # (residuals are numerical/discretization noise) or sample size is too small.
    y_search = np.asarray(read_column(search_data, response).values, dtype=np.float64)
    y_search_var = float(np.nanvar(y_search)) if y_search.size else 1.0
    best_r2_cv = 1.0 - float(best_row.risk[best_row.chosen]) / max(1e-12, y_search_var)
    if (
        is_gaussian
        and family_was_inferred
        and best_r2_cv < 0.985
        and search_n >= 120
    ):
        y_fin = y_search[np.isfinite(y_search)]
        y_positive = bool(y_fin.size > 0 and np.all(y_fin > 0.0))
        y_unit = bool(
            y_fin.size > 0
            and np.all((y_fin > 0.0) & (y_fin < 1.0))
            and (np.max(y_fin) - np.min(y_fin) >= 0.12)
        )
        # Cheap-screen on the radar's validation residuals before paying for 5
        # out-of-fold mean refits: ordinary homoscedastic near-Gaussian datasets
        # skip Stage 3 at zero extra cost.
        cheap_lss_signal = bool(
            radar.needs_lss_spread
            or radar.res_kurt >= 1.4
            or (y_positive and radar.res_skew >= 0.8)
            or (y_unit and abs(radar.res_skew) >= 0.35)
        )
        mean_eval = (
            _fold_oob_mean_scores_detailed(
                search_data, response, best_formula, family,
                search_folds, int(best_row.chosen), best_nu, env or None,
                judge=search_judge,
            )
            if cheap_lss_signal
            else None
        )
        if mean_eval is not None:
            mean_log, mean_mse, mean_crps, oof_residuals, mean_oob_nll, m_fits = mean_eval
            spent += m_fits
            res_skew, res_kurt = _winsorized_moments(oof_residuals)
            trigger_lss = bool(
                radar.needs_lss_spread
                or res_kurt >= 2.0
                or (y_positive and res_skew >= 1.1)
                or (y_unit and abs(res_skew) >= 0.5)
            )
            if trigger_lss:
                sigma_terms: list[str] = []
                if radar.needs_lss_spread:
                    spread_cols = [c for c in radar.spread_columns if c in col_by_name]
                    sigma_terms = [
                        _build_term(col_by_name[c], radar.column_shapes.get(c, "bbs"), df)
                        for c in spread_cols
                    ]
                    use_tree_scale = bool(radar.needs_lss_tree_scale and lss_trees is not False)
                    num_for_scale = [
                        c for c in (spread_cols or list(radar.kept_columns))
                        if c in col_by_name and col_by_name[c].kind in ("numeric", "boolean")
                    ]
                    if (use_tree_scale or not sigma_terms) and len(num_for_scale) >= 2 and lss_trees is not False:
                        split_opt = ", split_method=histogram" if search_n >= 256 else ""
                        cols_str = ", ".join(quote_name(c) for c in num_for_scale[:12])
                        sigma_terms.append(f"btree({cols_str}, maxdepth=4, selection=sse{split_opt}, preset='classic')")
                scale_rhs = " + ".join(sigma_terms) if sigma_terms else "1"

                candidates: list[tuple[Any, dict[str, str], bool]] = []
                if radar.needs_lss_spread and sigma_terms:
                    candidates.append((
                        GaussianLSS(stabilization="L2"),
                        {"mu": best_formula, "sigma": f"{resp_q} ~ {scale_rhs}"},
                        True,
                    ))
                if y_unit and abs(res_skew) >= 0.5:
                    candidates.append((
                        BetaLSS(stabilization="L2"),
                        {"mu": best_formula, "phi": f"{resp_q} ~ {scale_rhs}"},
                        True,
                    ))
                elif y_positive and res_skew >= 1.1:
                    candidates.append((
                        LogNormalLSS(stabilization="L2").uncensored(),
                        {"mu": best_formula, "sigma": f"{resp_q} ~ {scale_rhs}"},
                        True,
                    ))
                elif res_kurt >= 2.0:
                    candidates.append((
                        StudentTLSS(stabilization="L2"),
                        {
                            "mu": best_formula,
                            "sigma": f"{resp_q} ~ {scale_rhs}",
                            "df": f"{resp_q} ~ 1",
                        },
                        True,
                    ))

                mean_log_avg = float(np.mean(mean_log))
                mean_mse_avg = float(np.mean(mean_mse))
                mean_crps_avg = float(np.mean(mean_crps))
                mean_winsor_nll = _winsorized_mean_nll(mean_oob_nll)
                n_folds_eval = int(mean_log.size)

                cand_records: list[dict[str, Any]] = []
                eligible: list[dict[str, Any]] = []
                for lss_family, lss_formula, use_nc in candidates[:2]:
                    lss_eval = _single_pass_lss_eval(
                        search_data, response, lss_formula, lss_family,
                        search_folds, search_scheme, int(best_row.chosen), best_nu,
                        env or None, judge=search_judge, use_noncyclic=use_nc,
                    )
                    if lss_eval is None:
                        continue
                    spent += lss_eval["fits"]
                    lss_log = lss_eval["fold_logscores"]
                    lss_log_avg = float(lss_eval["mean_logscore"])
                    bar = _LSS_LOGSCORE_MARGIN * abs(
                        _unit_free_log_score(mean_log_avg, search_data, response, lss_family)
                    )
                    log_imp = mean_log_avg - lss_log_avg
                    log_se = (
                        float(_paired_se(lss_log, mean_log, parts))
                        if lss_log.size == mean_log.size and lss_log.size >= 2
                        else float("nan")
                    )

                    rec_entry: dict[str, Any] = {
                        "family": type(lss_family).__name__,
                        "method": lss_eval["method"],
                        "mean_logscore": mean_log_avg,
                        "lss_logscore": lss_log_avg,
                        "improvement": float(log_imp),
                        "paired_se": log_se,
                        "bar": float(bar),
                        "mean_mse": mean_mse_avg,
                        "mean_crps": mean_crps_avg,
                        "lss_mse": float("nan"),
                        "lss_crps": float("nan"),
                        "winsor_log_imp": float("nan"),
                        "adopted": False,
                    }
                    # Skip OOB refit pass only if raw log-score is clearly worse than mean model.
                    if lss_log_avg <= mean_log_avg + max(0.1, 0.05 * abs(mean_log_avg)):
                        oob_res = lss_eval["compute_oob_metrics"]()
                        if oob_res is not None:
                            spent += oob_res["fits"]
                            lss_mse = oob_res["fold_mse"]
                            lss_crps = oob_res["fold_crps"]
                            lss_mse_avg = float(np.mean(lss_mse))
                            lss_crps_avg = float(np.mean(lss_crps))
                            mse_se = (
                                float(_paired_se(lss_mse, mean_mse, parts))
                                if lss_mse.size == mean_mse.size and lss_mse.size >= 2
                                else float("nan")
                            )
                            crps_se = (
                                float(_paired_se(lss_crps, mean_crps, parts))
                                if lss_crps.size == mean_crps.size and lss_crps.size >= 2
                                else float("nan")
                            )
                            crps_imp = mean_crps_avg - lss_crps_avg
                            lss_winsor_nll = _winsorized_mean_nll(oob_res["oob_nll"])
                            winsor_log_imp = mean_winsor_nll - lss_winsor_nll

                            mse_ok = bool(
                                lss_mse_avg <= mean_mse_avg * 1.05
                                and (
                                    (n_folds_eval < 2 and lss_mse_avg <= mean_mse_avg)
                                    or (np.isfinite(mse_se) and not _mse_worse(lss_mse_avg, mean_mse_avg, mse_se))
                                )
                            )
                            passes_log = bool(
                                log_imp > bar
                                and (n_folds_eval < 2 or (np.isfinite(log_se) and log_imp > 2.0 * log_se))
                                and lss_crps_avg <= mean_crps_avg * 1.005
                            )
                            passes_crps = bool(
                                crps_imp > max(0.01 * mean_crps_avg, 2.0 * crps_se if np.isfinite(crps_se) else 0.0)
                                and np.isfinite(winsor_log_imp)
                                and winsor_log_imp > 0.0
                            )
                            rec_entry.update({
                                "lss_mse": lss_mse_avg,
                                "lss_crps": lss_crps_avg,
                                "crps_imp": float(crps_imp),
                                "crps_se": crps_se,
                                "winsor_log_imp": float(winsor_log_imp),
                            })
                            if mse_ok and (passes_log or passes_crps):
                                eligible.append({
                                    "family": lss_family,
                                    "formula": lss_formula,
                                    "eval": lss_eval,
                                    "entry": rec_entry,
                                    "lss_crps_avg": lss_crps_avg,
                                    "lss_log_avg": lss_log_avg,
                                    "lss_mse_avg": lss_mse_avg,
                                    "log_imp": float(log_imp),
                                    "crps_imp": float(crps_imp),
                                })
                    cand_records.append(rec_entry)

                if eligible:
                    winner = min(eligible, key=lambda c: (c["lss_crps_avg"], c["lss_log_avg"]))
                    # GaussianLSS is nested inside StudentTLSS (df -> inf); keep
                    # the simpler 2-parameter GaussianLSS unless StudentTLSS
                    # beats it on CRPS by at least 0.5%.
                    if type(winner["family"]).__name__ == "StudentTLSS":
                        gauss_elig = [
                            c for c in eligible
                            if type(c["family"]).__name__ == "GaussianLSS"
                        ]
                        if gauss_elig:
                            g_best = min(gauss_elig, key=lambda c: (c["lss_crps_avg"], c["lss_log_avg"]))
                            if (g_best["lss_crps_avg"] - winner["lss_crps_avg"]) <= 0.005 * g_best["lss_crps_avg"]:
                                winner = g_best
                    winner["entry"]["adopted"] = True
                    chosen_family = winner["family"]
                    chosen_formula = winner["formula"]
                    chosen_method = winner["eval"]["method"]
                    chosen_mstop = int(max(winner["eval"]["optimal_mstop"]))
                    if "family" in defaulted:
                        defaulted.remove("family")
                    measured.append("family")
                    fam_label = type(chosen_family).__name__
                    evidence["family"] = FamilyEvidence(
                        recommended=chosen_family,
                        dispersion=float("nan"),
                        spread_tracks_mean=float("nan"),
                        n_scored=search_n,
                        fits=winner["eval"]["fits"],
                        lss_mstop=winner["eval"]["optimal_mstop"],
                        lss_formula=chosen_formula,
                        lss_score=float(winner["lss_log_avg"]),
                        mean_mstop=int(best_row.chosen),
                        mean_family=family,
                        sentence=(
                            f"{fam_label} ({chosen_method}) beat Gaussian on held-out CRPS "
                            f"({winner['lss_crps_avg']:.4f} vs {mean_crps_avg:.4f}) and log score "
                            f"({winner['lss_log_avg']:.4f} vs {mean_log_avg:.4f}) without hurting mean MSE"
                        ),
                    )
                    evidence["fast_lss"] = dict(winner["entry"])
                    evidence["fast_lss"]["candidates"] = cand_records
                    evidence["fast_lss"]["res_skew"] = float(res_skew)
                    evidence["fast_lss"]["res_kurt"] = float(res_kurt)
                elif cand_records:
                    evidence["fast_lss"] = dict(cand_records[0])
                    evidence["fast_lss"]["candidates"] = cand_records
                    evidence["fast_lss"]["res_skew"] = float(res_skew)
                    evidence["fast_lss"]["res_kurt"] = float(res_kurt)

    is_lss_family = getattr(chosen_family, "param_names", None) is not None

    # Optional post-search deselection (e.g. `deselect=0.025` for sparse specs).
    if (
        isinstance(deselect, (int, float))
        and not isinstance(deselect, bool)
        and 0.0 < float(deselect) < 0.5
        and not is_lss_family
        and isinstance(chosen_formula, str)
        and getattr(best_row, "_fit", None) is not None
    ):
        try:
            from mboostrs.selection import deselect as _deselect

            ds = _deselect(best_row._fit, threshold=float(deselect))
            if ds.kept:
                chosen_formula = ds.formula
                best_formula = ds.formula
                evidence["deselect"] = {
                    "threshold": float(deselect),
                    "kept": tuple(ds.kept),
                    "dropped": tuple(ds.dropped),
                }
        except Exception:
            pass

    # Scale mstop gently when search ran on a subsample and full data is larger.
    if was_subsampled and not is_lss_family:
        scale = min(2.0, math.sqrt(n_rows / float(search_n)))
        chosen_mstop = int(min(3000, round(chosen_mstop * scale)))

    evidence["mstop"] = best_row
    learners_out = (
        None
        if (
            "%X%" in best_formula
            or "log(" in best_formula
            or "sqrt(" in best_formula
            or is_lss_family
            or incomplete_rows > 0
        )
        else parse_gamboost_formula(best_formula, env=env or None)[1]
    )
    if is_lss_family and "family" in evidence and evidence["family"].lss_mstop:
        rec_control = boost_control(int(max(evidence["family"].lss_mstop)), best_nu, step=step)
    else:
        rec_control = boost_control(chosen_mstop, best_nu, step=best_step)

    return SpecRecommendation(
        formula=chosen_formula,
        learners=learners_out,
        family=chosen_family,
        mstop=chosen_mstop,
        response=response,
        hygiene=hygiene,
        evidence=evidence,
        measured=tuple(measured),
        priority=priority_order(
            evidence, hygiene, incomplete_rows=incomplete_rows,
            n_rows=len(response_column.values),
            missing_by_column={c.name: c.n_missing for c in modelled if c.n_missing},
            treatment=treatment_columns,
        ),
        defaulted=tuple(defaulted),
        declared=declared,
        env=env,
        groups=groups,
        folds_description=(
            folds_description
            or (f"5 random folds on {search_n}-row extreme-preserving subsample"
                if was_subsampled else "5 random folds")
        ),
        incomplete_rows=incomplete_rows,
        na_action=na_action,
        fits=spent,
        reused=0,
        treatment=treatment_columns,
        control=rec_control,
        method=chosen_method,
    )
