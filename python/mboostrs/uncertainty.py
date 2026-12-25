"""Epistemic vs. aleatoric predictive uncertainty decomposition.

Separates total predictive variance into reducible (epistemic / model)
uncertainty and irreducible (aleatoric / noise) uncertainty:

    std**2 == epistemic**2 + aleatoric**2
    epistemic_share == epistemic**2 / std**2

Works across penalized REML refits (:class:`~mboostrs.results.GamRefit`,
:class:`~mboostrs.results.GamlssRefit`), direct :func:`~mboostrs.gam` /
:func:`~mboostrs.gamlss` fits (including ``brad`` Matérn-3/2 radial GP bases),
and staged / automatic models (:class:`~mboostrs.StagedBoostModel`).
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl

__all__ = [
    "EmpiricalCopulaWarp",
    "student_t_quantile",
]

_NORM = NormalDist()
# 15-point Gauss-Hermite nodes/weights for standard Normal expectation:
# E[f(Z)] = sum_k w_k f(x_k) where Z ~ N(0, 1).
_GH_X_RAW, _GH_W_RAW = np.polynomial.hermite.hermgauss(15)
_GH_NODES = _GH_X_RAW * math.sqrt(2.0)
_GH_WEIGHTS = _GH_W_RAW / math.sqrt(math.pi)


# ── Pure-math Student-t CDF and quantile (no SciPy dependency) ──────────────


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t: float, df: float) -> float:
    if df >= 1e7:
        return _NORM.cdf(t)
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    return 1.0 - tail if t > 0.0 else tail


def _student_t_pdf(t: float, df: float) -> float:
    if df >= 1e7:
        return _NORM.pdf(t)
    log_c = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    return math.exp(log_c - 0.5 * (df + 1.0) * math.log1p((t * t) / df))


def student_t_quantile(p: float, df: float) -> float:
    """Exact quantile (inverse CDF) of Student's t distribution with ``df`` degrees of freedom.

    Pure-Python/math implementation with no SciPy dependency, accurate to
    ``~1e-11`` across ``df > 0`` and ``0 < p < 1``.
    """
    p = float(p)
    df = float(df)
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1); got {p!r}")
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"df must be positive and finite; got {df!r}")
    if df >= 1e7:
        return float(_NORM.inv_cdf(p))
    if abs(p - 0.5) < 1e-16:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    if abs(df - 1.0) < 1e-12:
        return math.tan(math.pi * (p - 0.5))
    if abs(df - 2.0) < 1e-12:
        s = 2.0 * p - 1.0
        return s * math.sqrt(2.0 / max(1.0 - s * s, 1e-300))

    # Cornish-Fisher initial guess for upper tail p > 0.5
    z = _NORM.inv_cdf(p)
    z2 = z * z
    g1 = (z2 * z + z) / (4.0 * df)
    g2 = (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / (96.0 * df * df)
    t = max(z + g1 + g2, 1e-8)

    # Bracket to guarantee monotone convergence even for small df / extreme p
    lo = 0.0
    hi = max(t * 2.0, 2.0)
    while _student_t_cdf(hi, df) < p:
        lo = hi
        hi *= 2.0

    t = min(max(t, lo), hi)
    for _ in range(60):
        err = _student_t_cdf(t, df) - p
        if abs(err) < 1e-13:
            break
        if err < 0.0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        pdf = _student_t_pdf(t, df)
        if pdf > 1e-300:
            cand = t - err / pdf
            if lo < cand < hi:
                t = cand
                continue
        t = 0.5 * (lo + hi)
    return float(t)


# ── Empirical rank-Gaussian copula warp (EpICL-style target warping) ────────


@dataclass(frozen=True)
class EmpiricalCopulaWarp:
    """Invertible empirical rank-Gaussian target warp (``y <-> z``).

    Maps skewed or bounded continuous outcomes ``y`` into standard-normal
    space ``z = Phi^{-1}(F_hat(y))`` via Blom plotting positions with smooth
    linear tail continuation, then maps predictive distributions and quantiles
    back to the original ``y`` scale while preserving the exact law-of-total-
    variance decomposition ``std**2 == epistemic**2 + aleatoric**2``.
    """

    y_sorted: np.ndarray
    z_knots: np.ndarray
    tail_slope_low: float
    tail_slope_high: float
    lower_bound: float | None = None
    upper_bound: float | None = None

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        *,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> EmpiricalCopulaWarp:
        arr = np.asarray(y, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size < 4:
            raise ValueError(f"EmpiricalCopulaWarp requires at least 4 finite values, got {arr.size}")
        y_sorted = np.sort(arr)
        n = y_sorted.size
        # Deduplicate ties by averaging their Blom ranks so forward/inverse are
        # strictly monotone piecewise-linear maps.
        uniq_y, idx_start, counts = np.unique(y_sorted, return_index=True, return_counts=True)
        if uniq_y.size < 2:
            raise ValueError("EmpiricalCopulaWarp requires at least 2 distinct target values")
        mean_rank = idx_start + 0.5 * (counts - 1.0)
        u = np.clip((mean_rank + 0.375) / (n + 0.25), 1e-6, 1.0 - 1e-6)
        z_knots = np.array([_NORM.inv_cdf(float(ui)) for ui in u], dtype=np.float64)

        # Estimate smooth tail slopes from outer 10% span so inverse stays well-behaved
        k = max(1, min(uniq_y.size - 1, int(round(0.10 * uniq_y.size))))
        dz_lo = max(float(z_knots[k] - z_knots[0]), 1e-3)
        dz_hi = max(float(z_knots[-1] - z_knots[-1 - k]), 1e-3)
        slope_lo = max(float(uniq_y[k] - uniq_y[0]) / dz_lo, 1e-6 * float(uniq_y[-1] - uniq_y[0]))
        slope_hi = max(float(uniq_y[-1] - uniq_y[-1 - k]) / dz_hi, 1e-6 * float(uniq_y[-1] - uniq_y[0]))
        return cls(
            y_sorted=uniq_y,
            z_knots=z_knots,
            tail_slope_low=slope_lo,
            tail_slope_high=slope_hi,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )

    def forward(self, y: np.ndarray) -> np.ndarray:
        """Map original target values ``y`` to standard-normal latent ``z``."""
        arr = np.asarray(y, dtype=np.float64)
        z = np.interp(arr, self.y_sorted, self.z_knots)
        below = arr < self.y_sorted[0]
        if np.any(below):
            z = np.where(below, self.z_knots[0] + (arr - self.y_sorted[0]) / self.tail_slope_low, z)
        above = arr > self.y_sorted[-1]
        if np.any(above):
            z = np.where(above, self.z_knots[-1] + (arr - self.y_sorted[-1]) / self.tail_slope_high, z)
        return z

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Map latent normal values ``z`` back to the original ``y`` scale."""
        arr = np.asarray(z, dtype=np.float64)
        y = np.interp(arr, self.z_knots, self.y_sorted)
        below = arr < self.z_knots[0]
        if np.any(below):
            y = np.where(below, self.y_sorted[0] + (arr - self.z_knots[0]) * self.tail_slope_low, y)
        above = arr > self.z_knots[-1]
        if np.any(above):
            y = np.where(above, self.y_sorted[-1] + (arr - self.z_knots[-1]) * self.tail_slope_high, y)
        if self.lower_bound is not None:
            y = np.maximum(y, self.lower_bound)
        if self.upper_bound is not None:
            y = np.minimum(y, self.upper_bound)
        return y

    def predictive_decomposition(
        self,
        mu_z: np.ndarray,
        epi_z: np.ndarray,
        ale_z: np.ndarray,
        *,
        level: float = 0.9,
        df: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Propagate latent-space ``(mu_z, epi_z, ale_z)`` to original ``y`` scale.

        Uses deterministic 2D Gauss-Hermite quadrature over ``(mu_z, eps_z)`` so
        the law of total variance ``std**2 == epistemic**2 + aleatoric**2``
        holds on the response scale to machine precision.
        """
        mu_z = np.asarray(mu_z, dtype=np.float64).ravel()
        epi_z = np.maximum(np.asarray(epi_z, dtype=np.float64).ravel(), 0.0)
        ale_z = np.maximum(np.asarray(ale_z, dtype=np.float64).ravel(), 0.0)
        n = mu_z.size

        # Outer quadrature over epistemic latent mean M_k = mu_z + epi_z * node_k
        # Inner quadrature over aleatoric noise Z_{k,l} = M_k + ale_z * node_l
        # Shape: (n, K_outer, K_inner)
        m_grid = mu_z[:, None] + epi_z[:, None] * _GH_NODES[None, :]
        z_grid = m_grid[:, :, None] + ale_z[:, None, None] * _GH_NODES[None, None, :]
        y_grid = self.inverse(z_grid)

        # Conditional mean m(M_k) and conditional variance v(M_k) given latent mean M_k
        cond_mean = np.tensordot(y_grid, _GH_WEIGHTS, axes=([2], [0]))  # (n, K)
        cond_var = np.tensordot(
            (y_grid - cond_mean[:, :, None]) ** 2, _GH_WEIGHTS, axes=([2], [0])
        )  # (n, K)

        mean = np.tensordot(cond_mean, _GH_WEIGHTS, axes=([1], [0]))
        epi_var = np.maximum(
            np.tensordot((cond_mean - mean[:, None]) ** 2, _GH_WEIGHTS, axes=([1], [0])),
            0.0,
        )
        ale_var = np.maximum(np.tensordot(cond_var, _GH_WEIGHTS, axes=([1], [0])), 0.0)
        tot_var = epi_var + ale_var
        std = np.sqrt(tot_var)
        epistemic = np.sqrt(epi_var)
        aleatoric = np.sqrt(ale_var)
        epistemic_share = np.where(tot_var > 0.0, epi_var / tot_var, 0.0)

        # Monotone quantiles transform directly via g(z_q)
        p_hi = 0.5 + 0.5 * float(level)
        crit_mean = float(_NORM.inv_cdf(p_hi))
        crit_pred = (
            student_t_quantile(p_hi, float(df))
            if (df is not None and math.isfinite(df) and df > 0.0)
            else crit_mean
        )
        tot_z = np.sqrt(epi_z**2 + ale_z**2)
        mean_lower = self.inverse(mu_z - crit_mean * epi_z)
        mean_upper = self.inverse(mu_z + crit_mean * epi_z)
        pred_lower = self.inverse(mu_z - crit_pred * tot_z)
        pred_upper = self.inverse(mu_z + crit_pred * tot_z)

        assert mean.shape == (n,)
        return {
            "mean": mean,
            "std": std,
            "epistemic": epistemic,
            "aleatoric": aleatoric,
            "epistemic_share": epistemic_share,
            "mean_lower": mean_lower,
            "mean_upper": mean_upper,
            "pred_lower": pred_lower,
            "pred_upper": pred_upper,
        }


# ── Exact constrained design matrix for GamRefitCore ────────────────────────


def _apply_householder(raw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact Python replica of ``mboostrs_core::gam::apply_constraint``."""
    if v.size == 0:
        return np.asarray(raw, dtype=np.float64).copy()
    vv = float(np.dot(v, v))
    xv = raw @ v
    return raw[:, 1:] - np.outer(xv, (2.0 / vv) * v[1:])


def constrained_design_matrix(
    refit: Any,
    newdata: Any,
    *,
    unseen_levels: str = "error",
) -> np.ndarray:
    """Build the exact ``(n_new, p)`` constrained design matrix ``X_star`` of ``GamRefit``.

    Column 0 is the intercept (ones); subsequent blocks match ``refit.vcov()``
    index-for-index and reproduce ``refit._core.prediction`` to machine precision.
    """
    raws, bys, zeros = refit._design_rows(refit._imputed(newdata), unseen_levels)
    if raws:
        n = int(raws[0].shape[0])
    else:
        n = _infer_n_rows(newdata)
    state = json.loads(refit._core.to_json())
    blocks = state["blocks"]
    cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]
    for blk, raw, by, zero_no_eff in zip(blocks, raws, bys, zeros, strict=True):
        v = np.asarray(blk.get("householder") or [], dtype=np.float64)
        x = _apply_householder(np.asarray(raw, dtype=np.float64), v)
        if zero_no_eff:
            zero_mask = np.all(raw == 0.0, axis=1)
            if np.any(zero_mask):
                x[zero_mask, :] = 0.0
        if blk.get("has_by") and by is not None:
            x = x * np.asarray(by, dtype=np.float64)[:, None]
        cols.append(x)
    return np.hstack(cols)


def _infer_n_rows(data: Any) -> int:
    if isinstance(data, dict):
        return int(len(np.asarray(next(iter(data.values())))))
    if hasattr(data, "height"):
        return int(data.height)
    return int(len(data))


# ── Heteroscedastic aleatoric variance estimator ────────────────────────────


def _to_polars_frame(data: Any) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, dict):
        return pl.DataFrame(data)
    return pl.from_pandas(data)


def fit_heteroscedastic_aleatoric(
    train_data: Any,
    residuals: np.ndarray,
    epi_var_train: np.ndarray | None = None,
    *,
    columns: list[str] | None = None,
    folds: int = 5,
    seed: int = 0,
) -> tuple[Any | None, float, float]:
    """Fit a CV-regularized smooth log-variance model for heteroscedastic aleatoric noise.

    Returns ``(var_model, scale_factor, fallback_var)``. If CV shrinks the
    log-variance model to zero steps (homoscedastic noise), ``var_model`` is
    ``None`` and callers use the scalar ``fallback_var``.
    """
    from mboostrs import GammaReg, boost_control, gamboost
    from mboostrs._names import quote_name
    from mboostrs.cvrisk import cv_weights

    df = _to_polars_frame(train_data)
    r = np.asarray(residuals, dtype=np.float64).ravel()
    n = r.size
    r2 = r * r
    if epi_var_train is not None:
        ev = np.maximum(np.asarray(epi_var_train, dtype=np.float64).ravel(), 0.0)
        raw_ale = np.maximum(r2 - ev, 0.0)
        mean_ale = float(np.mean(raw_ale))
        if mean_ale <= 1e-12:
            mean_ale = max(float(np.mean(r2)) * 0.05, 1e-12)
    else:
        raw_ale = r2
        mean_ale = max(float(np.mean(r2)), 1e-12)

    if n < 30:
        return None, 1.0, mean_ale

    if columns is None:
        columns = list(df.columns)
    cand_terms: list[str] = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col]
        if s.null_count() > 0:
            continue
        if s.dtype.is_numeric():
            arr = s.to_numpy().astype(np.float64)
            n_uniq = int(np.unique(arr[np.isfinite(arr)]).size)
            if n_uniq >= 8:
                knots = min(10, max(4, n_uniq // 5))
                cand_terms.append(f"bbs({quote_name(col)}, df=4, knots={knots}, knot_placement='quantile')")
            elif n_uniq >= 2:
                cand_terms.append(f"bols({quote_name(col)})")
        elif s.dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum, pl.Boolean):
            n_uniq = int(s.n_unique())
            if 2 <= n_uniq <= 20:
                cand_terms.append(f"bols({quote_name(col)})")
    if not cand_terms:
        return None, 1.0, mean_ale

    # A squared normal residual is a gamma variable with mean equal to the
    # variance, so the gamma likelihood with a log link estimates the variance
    # directly. Regressing log(r^2) instead needs a floor for residuals near
    # zero, and the floor flattens the estimated spread.
    target_name = "__mboostrs_ale_var__"
    fit_df = df.with_columns(pl.Series(target_name, np.maximum(r2 / mean_ale, 1e-6)))
    formula = f"{target_name} ~ " + " + ".join(cand_terms[:15])
    k = max(2, min(int(folds), n // 10))
    mstop_cap = 300
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = gamboost(formula, fit_df, family=GammaReg(), control=boost_control(mstop_cap, 0.1))
            cv = m.cvrisk(folds=cv_weights(n, type="kfold", B=k, seed=int(seed)))
            best_m = int(cv.optimal_mstop)
            mean_risks = np.mean(np.asarray(cv.risk_matrix, dtype=np.float64), axis=0)
            grid = np.asarray(cv.grid, dtype=int)
            idx_best = int(np.argmin(np.abs(grid - best_m)))
            null_risk = float(mean_risks[0])
            best_risk = float(mean_risks[idx_best])
            # Keep the constant variance unless the held-out negative log-likelihood
            # falls by at least 0.01 per row.
            if best_m < 5 or best_risk >= null_risk - 0.01:
                return None, 1.0, mean_ale
            m = m[best_m]
            pred_v = np.exp(
                np.clip(np.asarray(m.predict(fit_df, type="link", extrapolation="clip"), dtype=np.float64), -30.0, 30.0)
            )
            scale_factor = mean_ale / max(float(np.mean(pred_v)), 1e-12)
            return m, float(scale_factor), mean_ale
    except Exception:
        return None, 1.0, mean_ale


def predict_heteroscedastic_aleatoric(
    var_model: Any | None,
    scale_factor: float,
    fallback_var: float,
    newdata: Any,
) -> np.ndarray:
    """Evaluate fitted heteroscedastic aleatoric variance at ``newdata``."""
    n = _infer_n_rows(newdata)
    if var_model is None:
        return np.full(n, max(float(fallback_var), 0.0), dtype=np.float64)
    df = _to_polars_frame(newdata)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eta = np.asarray(
            var_model.predict(df, type="link", extrapolation="clip", unseen_levels="average"),
            dtype=np.float64,
        ).ravel()
    pred = np.exp(np.clip(eta, -30.0, 30.0)) * float(scale_factor)
    # Guard against wild edge variance estimates
    hi_cap = max(float(fallback_var) * 100.0, 1e-12)
    lo_cap = max(float(fallback_var) * 1e-4, 0.0)
    return np.clip(pred, lo_cap, hi_cap)


# ── Misspecification diagnostic for aleatoric residuals ─────────────────────


def check_aleatoric_misspecification(
    train_data: Any,
    residuals: np.ndarray,
    *,
    columns: list[str] | None = None,
    threshold: float = 0.12,
    seed: int = 0,
) -> tuple[bool, float]:
    """Check whether residuals still hold explainable nonlinear structure.

    Fits a fast 3-fold CV residual ``btree(maxdepth=4)`` on numeric/categorical
    covariates. Returns ``(flagged, residual_r2)``. When ``residual_r2`` exceeds
    ``threshold``, unmodeled signal is likely inflating reported aleatoric variance.
    """
    from mboostrs import Gaussian, boost_control, gamboost
    from mboostrs._names import quote_name
    from mboostrs.cvrisk import cv_weights

    df = _to_polars_frame(train_data)
    r = np.asarray(residuals, dtype=np.float64).ravel()
    n = r.size
    var_r = float(np.var(r))
    if n < 50 or var_r <= 1e-12:
        return False, 0.0

    if columns is None:
        columns = list(df.columns)
    usable = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col]
        if s.null_count() == 0 and (s.dtype.is_numeric() or s.dtype in (pl.Utf8, pl.String, pl.Categorical)):
            usable.append(col)
    usable = usable[:20]
    if not usable:
        return False, 0.0

    target_name = "__mboostrs_misspec_r__"
    fit_df = df.select(usable).with_columns(pl.Series(target_name, r))
    args = ", ".join(quote_name(c) for c in usable)
    formula = f"{target_name} ~ btree({args}, maxdepth=4)"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = gamboost(formula, fit_df, family=Gaussian(), control=boost_control(40, 0.1))
            cv = m.cvrisk(folds=cv_weights(n, type="kfold", B=3, seed=int(seed)))
            mean_risks = np.mean(np.asarray(cv.risk_matrix, dtype=np.float64), axis=0)
            best_mse = float(np.min(mean_risks))
            null_mse = float(mean_risks[0]) if float(mean_risks[0]) > 1e-12 else var_r
        r2 = max(0.0, 1.0 - best_mse / null_mse)
        return r2 >= float(threshold), float(r2)
    except Exception:
        return False, 0.0


# ── GamRefit uncertainty & joint covariance ─────────────────────────────────


def _unseen_group_effects(blocks, smoothing, scale, newdata):
    """The ``brandom`` terms' prior variance at rows whose group the fit never saw.

    A ``brandom`` term is a Gaussian random effect with variance
    ``scale / lambda``. The fit's covariance describes the groups it saw. A
    group it did not see has an effect drawn from that prior, so a prediction
    for one of its rows has the prior variance on top of the coefficient
    uncertainty, whichever value ``unseen_levels`` gives the effect's mean.

    Returns ``[(term index, labels, unseen, sd)]`` for the terms with an unseen
    row: ``labels`` numbers each row's group, ``unseen`` flags the rows and
    ``sd`` is the effect's standard deviation there (zero elsewhere), scaled
    by a numeric ``by=`` column.
    """
    from mboostrs.selection import _column, _term_columns

    out = []
    for index, (term, design, by) in enumerate(blocks):
        penalty = smoothing.get(term)
        # A factor `by=` is a tensor with one smoothing parameter per margin,
        # and a zero row there can also be the reference level.
        if (not term.lstrip().startswith("brandom") or "%X%" in term
                or type(design).__name__ == "_TensorDesign"
                or not isinstance(penalty, float) or penalty <= 0.0):
            continue
        rows = np.asarray(design.transform(newdata, unseen="zero"), dtype=np.float64)
        unseen = ~np.any(rows != 0.0, axis=1)
        if not unseen.any():
            continue
        sd = np.where(unseen, np.sqrt(scale / penalty), 0.0)
        if by is not None:
            sd = sd * np.abs(np.asarray(_column(newdata, by), dtype=np.float64))
        raw = np.asarray(_column(newdata, _term_columns(term)[0]))
        _, labels = np.unique(raw.astype(str), return_inverse=True)
        out.append((index, labels, unseen, sd))
    return out


def gam_refit_predict_cov(
    refit: Any,
    newdata: Any,
    *,
    corrected: bool = True,
    include_aleatoric: bool = False,
    aleatoric: str = "homoscedastic",
    unseen_levels: str = "error",
    extrapolation: str = "warn",
) -> np.ndarray:
    """Joint predictive covariance matrix ``(n_new, n_new)`` on the link scale.

    Returns ``X_star @ V_beta @ X_star.T`` (epistemic covariance of the latent
    linear predictor), optionally adding ``diag(aleatoric_var)`` when
    ``include_aleatoric=True`` (Gaussian / identity-link refits).
    """
    from mboostrs.selection import _apply_range_policy, _range_rows

    if unseen_levels not in ("error", "zero_effect", "average"):
        raise ValueError("unseen_levels must be 'error', 'zero_effect' or 'average'")
    pairs = _range_rows(refit._ranges, newdata)
    newdata = _apply_range_policy(pairs, newdata, extrapolation)
    x_star = constrained_design_matrix(refit, newdata, unseen_levels=unseen_levels)
    v = refit.vcov("corrected" if corrected else "bayesian")
    cov = x_star @ v @ x_star.T
    # Symmetrize against tiny floating-point asymmetry
    cov = 0.5 * (cov + cov.T)
    # Rows of one unseen group share its effect; rows of two do not.
    for _, labels, _, sd in _unseen_group_effects(
            refit._blocks, refit.smoothing, float(refit.sigma) ** 2, refit._imputed(newdata)):
        cov = cov + np.outer(sd, sd) * (labels[:, None] == labels[None, :])
    if include_aleatoric:
        if refit.link != "identity":
            raise NotImplementedError(
                f"include_aleatoric=True in predict_cov requires an identity-link (Gaussian) "
                f"refit; got link={refit.link!r}"
            )
        ale_var = _gam_refit_aleatoric_var(refit, newdata, aleatoric=aleatoric, corrected=corrected)
        cov = cov + np.diag(ale_var)
    return cov


def _gam_refit_aleatoric_var(
    refit: Any,
    newdata: Any,
    *,
    aleatoric: str = "homoscedastic",
    corrected: bool = True,
) -> np.ndarray:
    n = _infer_n_rows(newdata)
    hom_var = max(float(refit.sigma) ** 2, 0.0)
    if aleatoric == "homoscedastic":
        return np.full(n, hom_var, dtype=np.float64)
    if aleatoric != "heteroscedastic":
        raise ValueError(f"aleatoric must be 'homoscedastic' or 'heteroscedastic', got {aleatoric!r}")
    if refit._training_data is None or getattr(refit, "_y", None) is None:
        warnings.warn(
            "aleatoric='heteroscedastic' requires stored training data and response; "
            "falling back to homoscedastic REML variance.",
            UserWarning,
            stacklevel=3,
        )
        return np.full(n, hom_var, dtype=np.float64)

    cache_key = ("_hetero_ale_cache", bool(corrected))
    cached = getattr(refit, "_uncertainty_cache", None)
    if cached is not None and cache_key in cached:
        var_model, sf, fb = cached[cache_key]
    else:
        tr = refit._training_data
        y_tr = np.asarray(refit._y, dtype=np.float64).ravel()
        raws, bys, zeros = refit._design_rows(refit._imputed(tr), "average")
        eta_tr, se_tr = refit._core.prediction(raws, bys, zeros, corrected=bool(corrected))
        eta_tr = np.asarray(eta_tr, dtype=np.float64) + refit._held_contribution(tr, "average")
        se_tr = np.asarray(se_tr, dtype=np.float64)
        # Leverage adjustment: r_i / sqrt(1 - h_ii) where h_ii = se_tr^2 / sigma^2
        h = np.clip((se_tr**2) / max(hom_var, 1e-12), 0.0, 0.90)
        resid = (y_tr - eta_tr) / np.sqrt(np.maximum(1.0 - h, 0.10))
        cols = list(dict.fromkeys(c for c in refit._ranges)) or None
        var_model, sf, fb = fit_heteroscedastic_aleatoric(
            tr, resid, epi_var_train=se_tr**2, columns=cols, folds=5, seed=0
        )
        if cached is None:
            cached = {}
            object.__setattr__(refit, "_uncertainty_cache", cached)
        cached[cache_key] = (var_model, sf, fb)
    return predict_heteroscedastic_aleatoric(var_model, sf, fb, newdata)


def gam_refit_predict_uncertainty(
    refit: Any,
    newdata: Any,
    *,
    level: float = 0.9,
    aleatoric: str = "homoscedastic",
    corrected: bool = True,
    distribution: str = "t",
    decompose_epistemic: bool = False,
    check_misspecification: bool = False,
    unseen_levels: str = "error",
    extrapolation: str = "warn",
    output: str = "auto",
) -> Any:
    """Epistemic vs. aleatoric uncertainty decomposition for :class:`~mboostrs.results.GamRefit`."""
    from mboostrs._output import output_frame
    from mboostrs.selection import _apply_range_policy, _outside_mask, _range_rows

    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must be between 0 and 1; got {level!r}")
    if distribution not in ("t", "normal"):
        raise ValueError(f"distribution must be 't' or 'normal'; got {distribution!r}")
    if unseen_levels not in ("error", "zero_effect", "average"):
        raise ValueError("unseen_levels must be 'error', 'zero_effect' or 'average'")
    if refit.link != "identity":
        raise NotImplementedError(
            f"predict_uncertainty on GamRefit currently supports Gaussian (identity-link) "
            f"refits; got link={refit.link!r}. Use predict(..., interval=True) for link-scale "
            "epistemic bands on non-Gaussian refits."
        )

    pairs = _range_rows(refit._ranges, newdata)
    outside = _outside_mask(pairs, n=_infer_n_rows(newdata))
    newdata_pol = _apply_range_policy(pairs, newdata, extrapolation)
    imp = refit._imputed(newdata_pol)
    raws, bys, zeros = refit._design_rows(imp, unseen_levels)
    eta, se = refit._core.prediction(raws, bys, zeros, corrected=bool(corrected))
    mean = np.asarray(eta, dtype=np.float64) + refit._held_contribution(newdata_pol, unseen_levels)
    epi_var = np.maximum(np.asarray(se, dtype=np.float64), 0.0) ** 2
    group_var = {index: sd**2 for index, _, _, sd in _unseen_group_effects(
        refit._blocks, refit.smoothing, float(refit.sigma) ** 2, imp)}
    for extra in group_var.values():
        epi_var = epi_var + extra
    epistemic = np.sqrt(epi_var)
    ale_var = _gam_refit_aleatoric_var(refit, newdata_pol, aleatoric=aleatoric, corrected=corrected)
    aleatoric_sd = np.sqrt(np.maximum(ale_var, 0.0))
    tot_var = epi_var + np.maximum(ale_var, 0.0)
    std = np.sqrt(tot_var)
    epistemic_share = np.where(tot_var > 0.0, epi_var / tot_var, 0.0)

    p_hi = 0.5 + 0.5 * float(level)
    rdf = refit._core.residual_df
    if distribution == "t" and rdf is not None and float(rdf) > 0.0:
        crit_mean = student_t_quantile(p_hi, float(rdf))
        crit_pred = crit_mean
    else:
        crit_mean = float(_NORM.inv_cdf(p_hi))
        crit_pred = crit_mean

    mean_lower = mean - crit_mean * epistemic
    mean_upper = mean + crit_mean * epistemic
    pred_lower = mean - crit_pred * std
    pred_upper = mean + crit_pred * std

    if check_misspecification and refit._training_data is not None and getattr(refit, "_y", None) is not None:
        from mboostrs.selection import _term_columns

        tr = refit._training_data
        y_tr = np.asarray(refit._y, dtype=np.float64).ravel()
        r_raws, r_bys, r_zeros = refit._design_rows(refit._imputed(tr), "average")
        eta_tr, _ = refit._core.prediction(r_raws, r_bys, r_zeros, corrected=False)
        resid_tr = y_tr - (np.asarray(eta_tr, dtype=np.float64) + refit._held_contribution(tr, "average"))
        pred_cols = list(dict.fromkeys(c for term in refit.terms for c in _term_columns(term)))
        flagged, resid_r2 = check_aleatoric_misspecification(tr, resid_tr, columns=pred_cols)
        if flagged:
            warnings.warn(
                f"Residual structure detected (3-fold tree CV R^2 = {resid_r2:.1%} on residuals): "
                "reported aleatoric uncertainty may include unmodeled interactions or nonlinearities.",
                UserWarning,
                stacklevel=2,
            )

    extra_cols: dict[str, np.ndarray] = {}
    if decompose_epistemic:
        sum_term_var = np.zeros_like(epi_var)
        for idx, (term, _, _) in enumerate(refit._blocks):
            _, se_b = refit._core.effect(
                idx, raws[idx], bys[idx], zero_rows_have_no_effect=zeros[idx], corrected=bool(corrected)
            )
            v_b = np.maximum(np.asarray(se_b, dtype=np.float64), 0.0) ** 2 + group_var.get(idx, 0.0)
            sum_term_var += v_b
            extra_cols[f"epi_var::{term}"] = v_b
        extra_cols["epi_var::intercept_and_cov"] = epi_var - sum_term_var

    base_cols = [
        "mean",
        "std",
        "epistemic",
        "aleatoric",
        "epistemic_share",
        "mean_lower",
        "mean_upper",
        "pred_lower",
        "pred_upper",
        "outside_range",
    ]
    all_cols = tuple(base_cols + list(extra_cols.keys()))
    rows = []
    for i in range(mean.size):
        row: dict[str, Any] = {
            "mean": float(mean[i]),
            "std": float(std[i]),
            "epistemic": float(epistemic[i]),
            "aleatoric": float(aleatoric_sd[i]),
            "epistemic_share": float(epistemic_share[i]),
            "mean_lower": float(mean_lower[i]),
            "mean_upper": float(mean_upper[i]),
            "pred_lower": float(pred_lower[i]),
            "pred_upper": float(pred_upper[i]),
            "outside_range": bool(outside[i]),
        }
        for k, arr in extra_cols.items():
            row[k] = float(arr[i])
        rows.append(row)
    return output_frame(rows, output, columns=all_cols)


# ── GamlssRefit uncertainty decomposition ───────────────────────────────────


def _with_unseen_group_draws(refit, newdata, draws, unseen_levels, seed):
    """Posterior draws with a drawn effect for each group the fit never saw.

    Each draw gives an unseen group one effect from its random-effect prior,
    added on the parameter's link scale and shared by the group's rows. The
    scale of a distributional fit is one, so the prior variance is
    ``1 / lambda``.
    """
    if unseen_levels == "error":
        return draws
    prepared = refit._prepared(newdata, unseen_levels)
    rng = np.random.default_rng(seed + 29)
    out = dict(draws)
    for position, name in enumerate(refit.parameters):
        effects = _unseen_group_effects(
            refit._blocks[name], refit.smoothing[name], 1.0, prepared)
        if not effects:
            continue
        values = np.asarray(out[name], dtype=np.float64)
        at_zero, at_one = np.asarray(refit._core.response(position, np.array([0.0, 1.0])))
        shift = np.zeros_like(values)
        for _, labels, _, sd in effects:
            shift += rng.standard_normal((values.shape[0], labels.max() + 1))[:, labels] * sd
        if np.isclose(at_zero, 0.0) and np.isclose(at_one, 1.0):
            out[name] = values + shift
        elif np.isclose(at_zero, 1.0) and np.isclose(at_one, np.e):
            out[name] = values * np.exp(shift)
        else:
            raise NotImplementedError(
                f"predict_uncertainty cannot add an unseen group's effect to {name!r} of "
                f"{refit.family}: its link is neither the identity nor the log")
    return out


def gamlss_refit_predict_uncertainty(
    refit: Any,
    newdata: Any,
    *,
    level: float = 0.9,
    corrected: bool = True,
    n_draws: int = 500,
    seed: int = 0,
    unseen_levels: str = "error",
    extrapolation: str = "warn",
    output: str = "auto",
) -> Any:
    """Epistemic vs. aleatoric decomposition for :class:`~mboostrs.results.GamlssRefit`.

    Uses exact Laplace posterior draws from ``refit.draws(...)`` so both
    location uncertainty and scale/shape parameter uncertainty propagate via the
    law of total variance (``std**2 == epistemic**2 + aleatoric**2``).
    Currently supports ``GaussianLSS``, ``StudentTLSS``, ``GammaLSS``, and
    ``LogNormalLSS``.
    """
    from mboostrs._output import output_frame
    from mboostrs.selection import _apply_range_policy, _outside_mask, _range_rows

    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must be between 0 and 1; got {level!r}")
    if unseen_levels not in ("error", "zero_effect", "average"):
        raise ValueError("unseen_levels must be 'error', 'zero_effect' or 'average'")
    fam = getattr(refit, "family", "")
    supported = ("GaussianLSS", "StudentTLSS", "GammaLSS", "LogNormalLSS")
    if fam not in supported:
        raise NotImplementedError(
            f"GamlssRefit.predict_uncertainty supports {supported}; got family={fam!r}"
        )

    pairs = _range_rows(refit._union_ranges(), newdata)
    outside = _outside_mask(pairs, n=_infer_n_rows(newdata))
    newdata_pol = _apply_range_policy(pairs, newdata, extrapolation)
    draws = refit.draws(
        newdata_pol,
        n_draws=int(n_draws),
        seed=int(seed),
        corrected=bool(corrected),
        unseen_levels=unseen_levels,
    )
    draws = _with_unseen_group_draws(refit, newdata_pol, draws, unseen_levels, int(seed))

    # Conditional mean E[Y | theta_d] and conditional variance Var(Y | theta_d)
    # for each posterior parameter draw d = 1..D.
    if fam == "GaussianLSS":
        cond_mean = np.asarray(draws["mu"], dtype=np.float64)
        cond_var = np.asarray(draws["sigma"], dtype=np.float64) ** 2
    elif fam == "StudentTLSS":
        cond_mean = np.asarray(draws["mu"], dtype=np.float64)
        sigma = np.asarray(draws["sigma"], dtype=np.float64)
        nu = np.asarray(draws["df"], dtype=np.float64)
        # Finite variance requires nu > 2; clamp softly for extreme draws
        nu_eff = np.maximum(nu, 2.05)
        cond_var = (sigma**2) * (nu_eff / (nu_eff - 2.0))
    elif fam == "GammaLSS":
        mu = np.asarray(draws["mu"], dtype=np.float64)
        sigma = np.asarray(draws["sigma"], dtype=np.float64)
        cond_mean = mu
        # `sigma` of GammaLSS is the shape, so Var(Y) = mu^2 / sigma.
        cond_var = mu**2 / sigma
    else:  # LogNormalLSS
        mu = np.asarray(draws["mu"], dtype=np.float64)
        sigma = np.asarray(draws["sigma"], dtype=np.float64)
        s2 = sigma**2
        cond_mean = np.exp(mu + 0.5 * s2)
        cond_var = (np.exp(s2) - 1.0) * np.exp(2.0 * mu + s2)

    # Exact law of total variance across posterior draws
    mean = np.mean(cond_mean, axis=0)
    epi_var = np.var(cond_mean, axis=0, ddof=1) if cond_mean.shape[0] > 1 else np.zeros_like(mean)
    ale_var = np.maximum(np.mean(cond_var, axis=0), 0.0)
    tot_var = epi_var + ale_var
    std = np.sqrt(tot_var)
    epistemic = np.sqrt(epi_var)
    aleatoric = np.sqrt(ale_var)
    epistemic_share = np.where(tot_var > 0.0, epi_var / tot_var, 0.0)

    alpha = 1.0 - float(level)
    mean_lower = np.quantile(cond_mean, alpha / 2.0, axis=0)
    mean_upper = np.quantile(cond_mean, 1.0 - alpha / 2.0, axis=0)

    # Posterior predictive draws for pred_lower / pred_upper
    rng = np.random.default_rng(int(seed) + 17)
    if fam == "GaussianLSS":
        y_draws = cond_mean + np.sqrt(cond_var) * rng.standard_normal(cond_mean.shape)
    elif fam == "StudentTLSS":
        sigma = np.asarray(draws["sigma"], dtype=np.float64)
        nu = np.maximum(np.asarray(draws["df"], dtype=np.float64), 1.05)
        y_draws = cond_mean + sigma * rng.standard_t(nu)
    elif fam == "GammaLSS":
        mu = np.asarray(draws["mu"], dtype=np.float64)
        sigma = np.maximum(np.asarray(draws["sigma"], dtype=np.float64), 1e-6)
        y_draws = rng.gamma(sigma, mu / sigma)
    else:  # LogNormalLSS
        mu = np.asarray(draws["mu"], dtype=np.float64)
        sigma = np.asarray(draws["sigma"], dtype=np.float64)
        y_draws = np.exp(mu + sigma * rng.standard_normal(mu.shape))

    pred_lower = np.quantile(y_draws, alpha / 2.0, axis=0)
    pred_upper = np.quantile(y_draws, 1.0 - alpha / 2.0, axis=0)

    cols = (
        "mean",
        "std",
        "epistemic",
        "aleatoric",
        "epistemic_share",
        "mean_lower",
        "mean_upper",
        "pred_lower",
        "pred_upper",
        "outside_range",
    )
    rows = [
        {
            "mean": float(mean[i]),
            "std": float(std[i]),
            "epistemic": float(epistemic[i]),
            "aleatoric": float(aleatoric[i]),
            "epistemic_share": float(epistemic_share[i]),
            "mean_lower": float(mean_lower[i]),
            "mean_upper": float(mean_upper[i]),
            "pred_lower": float(pred_lower[i]),
            "pred_upper": float(pred_upper[i]),
            "outside_range": bool(outside[i]),
        }
        for i in range(mean.size)
    ]
    return output_frame(rows, output, columns=cols)


# ── StagedBoostModel uncertainty & joint covariance ─────────────────────────


def _split_top_level_plus(rhs: str) -> list[str]:
    from mboostrs._names import split_top_level

    return [term.strip() for _, term in split_top_level(rhs, "+") if term.strip()]


def _build_staged_smooth_refit(model: Any) -> tuple[Any, list[str], np.ndarray]:
    """Fit (and cache) a joint REML ``GamRefit`` over the active smooth stages of ``model``.

    Returns ``(refit, block_stage_names, held_train_offset)``. Active ``btree``
    stages are held at their boosted link contribution as an offset.
    """
    cache = getattr(model, "_uncertainty_reml_cache", None)
    if cache is not None:
        return cache

    from mboostrs import _rust
    from mboostrs._workflow import call_fit
    from mboostrs.selection import (
        _REFIT_BRAD,
        _REFIT_SPATIAL,
        _REFIT_TERM,
        GamRefit,
        _BradDesign,
        _refit_design,
        _term_columns,
        _training_ranges,
    )
    from mboostrs.staged import _stage_extrapolation
    from mboostrs.transforms import _column, _is_categorical

    if model._frozen or model._data is None or model._y is None:
        raise RuntimeError(
            "method='reml' requires training data on the StagedBoostModel "
            "(call predict_uncertainty before freeze(), or fit with retain_fold_models=True)."
        )

    data = model._data
    y = np.ascontiguousarray(model._y, dtype=np.float64)
    n = y.size
    w = (
        np.ones(n, dtype=np.float64)
        if model._weights is None
        else np.ascontiguousarray(model._weights, dtype=np.float64)
    )
    zeros = np.zeros(n, dtype=np.float64)
    held_offset = np.zeros(n, dtype=np.float64)

    blocks: list[tuple[str, Any, str | None]] = []
    names: list[str] = []
    designs: list[np.ndarray] = []
    penalties: list[list[np.ndarray]] = []
    bys: list[np.ndarray | None] = []
    block_stages: list[str] = []
    seen_terms: set[str] = set()

    import re

    from mboostrs._names import IDENT_SRC as IDENT
    from mboostrs._names import unquote_name
    from mboostrs.interactions import _by_factor_marginal, _parse_marginal
    from mboostrs.selection import _TensorDesign

    for s in model.active_stages:
        if s.model is None:
            continue
        stage_terms = _split_top_level_plus(s.spec.rhs)
        is_tree_stage = any(t.lstrip().startswith("btree(") for t in stage_terms)
        if is_tree_stage:
            held_offset = held_offset + np.asarray(
                s.model.predict(
                    data,
                    type="link",
                    offset=zeros,
                    extrapolation=_stage_extrapolation(s.spec.rhs, model.extrapolation),
                    unseen_levels=model.unseen_levels,
                ),
                dtype=np.float64,
            )
            continue

        # Prefer only learners actually selected by boosting in this stage
        selected_indices: set[int] | None = None
        sel_arr = getattr(s.model, "selected", None)
        if sel_arr is not None:
            try:
                selected_indices = {int(i) for i in np.asarray(sel_arr).ravel()}
            except Exception:
                selected_indices = None

        for t_idx, term in enumerate(stage_terms):
            if selected_indices is not None and len(stage_terms) > 1 and t_idx not in selected_indices:
                continue
            if term in seen_terms:
                continue
            if not (
                _REFIT_TERM.match(term)
                or _REFIT_SPATIAL.match(term)
                or _REFIT_BRAD.match(term)
                or "%X%" in term
            ):
                continue
            try:
                by_match = re.search(rf",\s*by\s*=\s*({IDENT})", term)
                by = unquote_name(by_match.group(1)) if by_match else None
                base = re.sub(rf",\s*by\s*=\s*{IDENT}", "", term)
                if _REFIT_BRAD.match(base):
                    # Ensure brad basis rank stays strictly below n for REML conditioning
                    max_k = max(8, min(120, n // 2))
                    base_k = re.sub(
                        r"knots\s*=\s*(\d+)",
                        lambda m, _mk=max_k: f"knots={min(int(m.group(1)), _mk)}",  # type: ignore[misc]
                        base,
                    )
                    design: Any = _BradDesign(base_k, data, env=s.spec.env)
                elif by is not None and _is_categorical(data, by):
                    design = _TensorDesign(
                        _parse_marginal(base, data), _by_factor_marginal(by, data), data
                    )
                    by = None
                else:
                    design = _refit_design(base, data)
                blocks.append((term, design, by))
                names.append(term)
                designs.append(np.ascontiguousarray(design.design, dtype=np.float64))
                penalties.append([np.ascontiguousarray(k, dtype=np.float64) for k in design.penalties])
                bys.append(
                    None if by is None else np.ascontiguousarray(_column(data, by), dtype=np.float64)
                )
                block_stages.append(s.spec.name)
                seen_terms.add(term)
            except Exception:
                continue

    if not blocks:
        raise RuntimeError(
            "No REML-representable smooth terms found across active stages; "
            "fit with retain_fold_models=True and use method='fold_ensemble'."
        )

    # Full-rank ridge penalties (brad) are identifiable without gam.side
    # null-space constraints; passing variables=None avoids spurious duplicate-
    # term rejections when brad shares coordinates with Stage-1 main smooths.
    has_brad = any(_REFIT_BRAD.match(nm) for nm in names)
    var_arg = None if has_brad else [list(_term_columns(name)) for name in names]

    def _fit_reml_subset(idxs: list[int], offset_vec: np.ndarray) -> Any:
        sub_names = [names[i] for i in idxs]
        sub_vars = None if has_brad else [list(_term_columns(nm)) for nm in sub_names]
        return call_fit(
            _rust.gam_refit_core,
            sub_names,
            [designs[i] for i in idxs],
            [penalties[i] for i in idxs],
            [bys[i] for i in idxs],
            y,
            weights=w,
            offset=np.ascontiguousarray(offset_vec, dtype=np.float64),
            family="Gaussian",
            theta=None,
            time=None,
            variables=sub_vars,
        )

    keep_idxs = list(range(len(blocks)))
    try:
        core = _fit_reml_subset(keep_idxs, held_offset)
    except Exception:
        # Fallback for tiny-n frames where higher-stage bases exceed n: keep Stage-1
        # main smooths in REML and hold later smooth stages as fixed offsets.
        first_stage = block_stages[0]
        keep_idxs = [i for i, st in enumerate(block_stages) if st == first_stage]
        if not keep_idxs:
            raise
        extra_off = held_offset.copy()
        for s in model.active_stages:
            if s.model is None or s.spec.name == first_stage:
                continue
            stage_terms = _split_top_level_plus(s.spec.rhs)
            if any(t.lstrip().startswith("btree(") for t in stage_terms):
                continue
            extra_off = extra_off + np.asarray(
                s.model.predict(
                    data,
                    type="link",
                    offset=zeros,
                    extrapolation=_stage_extrapolation(s.spec.rhs, model.extrapolation),
                    unseen_levels=model.unseen_levels,
                ),
                dtype=np.float64,
            )
        held_offset = extra_off
        has_brad = any(_REFIT_BRAD.match(names[i]) for i in keep_idxs)
        core = _fit_reml_subset(keep_idxs, held_offset)

    blocks = [blocks[i] for i in keep_idxs]
    names = [names[i] for i in keep_idxs]
    block_stages = [block_stages[i] for i in keep_idxs]
    _ = var_arg
    edf = {blk["name"]: float(blk["edf"]) for blk in core.blocks()}
    smoothing = {
        blk["name"]: (
            float(blk["lambda"][0])
            if len(blk["lambda"]) == 1
            else tuple(float(v) for v in blk["lambda"])
            if blk["lambda"]
            else 0.0
        )
        for blk in core.blocks()
    }
    refit = GamRefit(
        terms=tuple(names),
        edf=edf,
        smoothing=smoothing,
        sigma=float(np.sqrt(core.scale)),
        conditional_on_selection=True,
        link=core.link,
        reml_score=float(core.reml_score),
        convergence=dict(core.convergence()),
        theta=core.theta,
        held=(),
        _blocks=tuple(blocks),
        _core=core,
        _held_model=None,
        _held_learners=(),
        _held_scale=1.0,
        _impute=None,
        _training_data=data,
        _weights=w,
        _y=y,
        _ranges=_training_ranges(names, data),
    )
    result = (refit, block_stages, held_offset)
    model._uncertainty_reml_cache = result
    return result


def _staged_fold_ensemble_predictions(
    model: Any,
    df_clean: pl.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate all ``K`` retained fold chains at ``df_clean``.

    Returns ``(total_eta_k, per_stage_delta_k)`` where ``total_eta_k`` has
    shape ``(K, n_new)`` and each entry of ``per_stage_delta_k`` has shape
    ``(K, n_new)``.
    """
    from mboostrs.staged import _stage_extrapolation

    if not getattr(model, "retain_fold_models", False):
        raise RuntimeError(
            "method='fold_ensemble' requires fitting with retain_fold_models=True "
            "(e.g. mb.autofit(..., retain_fold_models=True) or mb.staged(..., retain_fold_models=True))."
        )
    null_k = getattr(model, "_fold_null_offsets", None)
    if null_k is None or len(null_k) < 2:
        raise RuntimeError("Retained fold null offsets are unavailable (model may be frozen).")
    k_folds = int(len(null_k))
    n = df_clean.height
    zeros = np.zeros(n, dtype=np.float64)
    total = np.repeat(np.asarray(null_k, dtype=np.float64)[:, None], n, axis=1)
    per_stage: dict[str, np.ndarray] = {}

    for s in model.active_stages:
        fms = getattr(s, "fold_models", ())
        if len(fms) != k_folds:
            raise RuntimeError(
                f"Stage {s.spec.name!r} does not have {k_folds} retained fold models; "
                "refit with retain_fold_models=True."
            )
        st_extrap = _stage_extrapolation(s.spec.rhs, model.extrapolation)
        deltas = np.empty((k_folds, n), dtype=np.float64)
        for k in range(k_folds):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                deltas[k] = np.asarray(
                    fms[k].predict(
                        df_clean,
                        type="link",
                        mstop=s.mstop,
                        offset=zeros,
                        extrapolation=st_extrap,
                        unseen_levels=model.unseen_levels,
                    ),
                    dtype=np.float64,
                ).ravel()
        per_stage[s.spec.name] = deltas
        total = total + deltas
    return total, per_stage


def _conformal_scale(
    oof_resid: np.ndarray,
    total_sd_train: np.ndarray,
    level: float,
) -> float:
    """Locally weighted (studentized) finite-sample conformal quantile."""
    valid = np.isfinite(oof_resid) & np.isfinite(total_sd_train) & (total_sd_train > 1e-12)
    if int(np.sum(valid)) < 5:
        return float(_NORM.inv_cdf(0.5 + 0.5 * float(level)))
    scores = np.abs(oof_resid[valid]) / total_sd_train[valid]
    m = scores.size
    q_level = min(math.ceil((m + 1) * float(level)) / m, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def staged_predict_cov(
    model: Any,
    newdata: Any,
    *,
    method: str = "auto",
    corrected: bool = True,
    include_aleatoric: bool = False,
    aleatoric: str = "heteroscedastic",
) -> np.ndarray:
    """Joint ``(n_new, n_new)`` link/latent predictive covariance for :class:`~mboostrs.StagedBoostModel`."""
    fam_name = type(model.family).__name__
    if fam_name != "Gaussian":
        raise NotImplementedError(
            f"StagedBoostModel.predict_cov currently supports Gaussian (or copula=True) models; "
            f"got family={fam_name!r}."
        )
    has_folds = bool(getattr(model, "retain_fold_models", False)) and all(
        len(getattr(s, "fold_models", ())) >= 2 for s in model.active_stages
    )
    has_tree = any(
        any(t.lstrip().startswith("btree(") for t in _split_top_level_plus(s.spec.rhs))
        for s in model.active_stages
    )
    resolved = method
    if resolved == "auto":
        resolved = "fold_ensemble" if (has_folds and has_tree) else ("reml" if model.active_stages else "fold_ensemble")
    if resolved not in ("reml", "fold_ensemble"):
        raise ValueError(f"method must be 'auto', 'reml', or 'fold_ensemble'; got {method!r}")

    df_clean = model._prepare_newdata(newdata)
    if resolved == "fold_ensemble":
        total_k, _ = _staged_fold_ensemble_predictions(model, df_clean)
        k_folds = total_k.shape[0]
        centered = total_k - np.mean(total_k, axis=0, keepdims=True)
        cov = ((k_folds - 1.0) / k_folds) * (centered.T @ centered)
        cov = 0.5 * (cov + cov.T)
        if include_aleatoric:
            unc = staged_predict_uncertainty(
                model, newdata, method="fold_ensemble", aleatoric=aleatoric, conformal=False
            )
            cov = cov + np.diag(unc["aleatoric"].to_numpy() ** 2)
        return cov

    refit, _, _ = _build_staged_smooth_refit(model)
    return gam_refit_predict_cov(
        refit,
        df_clean,
        corrected=corrected,
        include_aleatoric=include_aleatoric,
        aleatoric=aleatoric,
        unseen_levels="average",
        extrapolation="clip" if model.extrapolation == "clip" else "allow",
    )


def staged_predict_uncertainty(  # noqa: C901
    model: Any,
    newdata: Any,
    *,
    level: float = 0.9,
    method: str = "auto",
    aleatoric: str = "heteroscedastic",
    corrected: bool = True,
    distribution: str = "t",
    conformal: bool = True,
    decompose_epistemic: bool = False,
    check_misspecification: bool = False,
    output: str = "auto",
) -> Any:
    """Epistemic vs. aleatoric predictive uncertainty for :class:`~mboostrs.StagedBoostModel`."""
    from mboostrs._output import output_frame
    from mboostrs.selection import _outside_mask, _range_rows

    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must be between 0 and 1; got {level!r}")
    if distribution not in ("t", "normal"):
        raise ValueError(f"distribution must be 't' or 'normal'; got {distribution!r}")
    if aleatoric not in ("homoscedastic", "heteroscedastic"):
        raise ValueError(f"aleatoric must be 'homoscedastic' or 'heteroscedastic'; got {aleatoric!r}")
    fam_name = type(model.family).__name__
    if fam_name != "Gaussian":
        raise NotImplementedError(
            f"prediction intervals of a staged model need the Gaussian family; this one is "
            f"{fam_name}, which models the mean only. For intervals, "
            + {
                "Binomial": "fit gamboostLSS with BetaLSS() when the response is a proportion "
                            "strictly inside (0, 1), or refit with autofit(..., family='gaussian').",
                "Poisson": "fit autofit(..., family=NBinomialLSS()) for counts or gamboostLSS with "
                           "ZeroAdjustedGammaLSS() for amounts with exact zeros.",
                "NBinomial": "fit autofit(..., family=NBinomialLSS()).",
                "PropOdds": "use predict(..., type='probability') for the probability of each "
                            "ordered level, or refit with autofit(..., family='gaussian').",
                "GammaReg": "fit autofit(..., family=GammaLSS()).",
            }.get(fam_name, "refit with autofit(..., family='gaussian').")
        )

    has_folds = bool(getattr(model, "retain_fold_models", False)) and all(
        len(getattr(s, "fold_models", ())) >= 2 for s in model.active_stages
    )
    has_tree = any(
        any(t.lstrip().startswith("btree(") for t in _split_top_level_plus(s.spec.rhs))
        for s in model.active_stages
    )
    resolved = method
    if resolved == "auto":
        if has_folds and has_tree:
            resolved = "fold_ensemble"
        elif model.active_stages:
            resolved = "reml"
        elif has_folds:
            resolved = "fold_ensemble"
        else:
            resolved = "reml"
    if resolved not in ("reml", "fold_ensemble"):
        raise ValueError(f"method must be 'auto', 'reml', or 'fold_ensemble'; got {method!r}")

    df_clean = model._prepare_newdata(newdata)
    n_new = df_clean.height
    mu_link = np.asarray(model.predict(newdata, type="link"), dtype=np.float64).ravel()

    # OOF link residuals on judged training rows (in z-space if copula_warp is active)
    y_train = None if model._y is None else np.asarray(model._y, dtype=np.float64).ravel()
    oof_resid = None
    judged = None
    if not model._frozen and model._data is not None and y_train is not None:
        # Each held-out residual is measured against its own fold's target (a
        # copula model warps each fold's target on that fold's training rows).
        fold_resid = np.asarray(model._oof_link_residuals(), dtype=np.float64).ravel()
        judged = np.isfinite(fold_resid)
        oof_resid = np.where(judged, fold_resid, np.nan)

    extra_cols: dict[str, np.ndarray] = {}
    outside = np.zeros(n_new, dtype=bool)
    rdf: float | None = None

    if resolved == "fold_ensemble":
        total_k, per_stage_k = _staged_fold_ensemble_predictions(model, df_clean)
        k_folds = total_k.shape[0]
        jk_scale = (k_folds - 1.0) / k_folds
        epi_var = np.maximum(
            jk_scale * np.sum((total_k - np.mean(total_k, axis=0, keepdims=True)) ** 2, axis=0),
            0.0,
        )
        if decompose_epistemic:
            sum_st = np.zeros_like(epi_var)
            for sname, dk in per_stage_k.items():
                v_s = np.maximum(
                    jk_scale * np.sum((dk - np.mean(dk, axis=0, keepdims=True)) ** 2, axis=0),
                    0.0,
                )
                extra_cols[f"epi_var::stage_{sname}"] = v_s
                sum_st += v_s
            extra_cols["epi_var::cross_stage_cov"] = epi_var - sum_st

        # Flag rows falling outside training numeric ranges
        if model._data is not None:
            for col in model._data.columns:
                if col == model.target or col not in df_clean.columns:
                    continue
                dt = model._data[col].dtype
                if dt.is_numeric():
                    tr_vals = model._data[col].drop_nulls().to_numpy()
                    if tr_vals.size > 0:
                        lo = float(np.min(tr_vals))
                        hi = float(np.max(tr_vals))
                        new_vals = df_clean[col].to_numpy()
                        outside |= (new_vals < lo) | (new_vals > hi)

        # Training-row epistemic variance for unbiased aleatoric + conformal calibration.
        # For each row i held out in validation fold k, compute variance strictly across
        # the (K - 1) models {m != k} that saw row i symmetrically; including fold k
        # alongside the (K - 1) in-sample models leaks |r_oof| into the denominator of
        # studentized conformal scores (biasing test coverage downward).
        epi_var_train = getattr(model, "_uncertainty_fe_train_cache", None)
        if model._data is not None:
            if epi_var_train is None:
                n_tr = model._data.height
                splits = getattr(model, "_fold_splits", None)
                if splits is not None and len(splits) == k_folds and k_folds >= 3:
                    tr_k, _ = _staged_fold_ensemble_predictions(model, model._data)
                    scale_in = ((k_folds - 1.0) ** 2) / k_folds
                    ev_tr = np.zeros(n_tr, dtype=np.float64)
                    covered = np.zeros(n_tr, dtype=bool)
                    for k, (_, va) in enumerate(splits):
                        if va.size == 0:
                            continue
                        other = [j for j in range(k_folds) if j != k]
                        ev_tr[va] = np.maximum(
                            scale_in * np.var(tr_k[other][:, va], axis=0, ddof=1), 0.0
                        )
                        covered[va] = True
                    if not np.all(covered):
                        unc = ~covered
                        ev_tr[unc] = np.maximum(
                            jk_scale
                            * np.sum(
                                (tr_k[:, unc] - np.mean(tr_k[:, unc], axis=0, keepdims=True)) ** 2,
                                axis=0,
                            ),
                            0.0,
                        )
                    epi_var_train = ev_tr
                elif k_folds >= 3:
                    tr_k, _ = _staged_fold_ensemble_predictions(model, model._data)
                    epi_var_train = np.maximum(
                        jk_scale * np.sum((tr_k - np.mean(tr_k, axis=0, keepdims=True)) ** 2, axis=0),
                        0.0,
                    )
                else:
                    epi_var_train = None
                model._uncertainty_fe_train_cache = epi_var_train
            rdf = max(float(model._data.height - k_folds), 1.0)
    else:
        if has_tree and not has_folds:
            warnings.warn(
                "Active residual tree stage is held fixed under method='reml'; "
                "fit with retain_fold_models=True to include tree-split epistemic uncertainty.",
                UserWarning,
                stacklevel=2,
            )
        refit, block_stages, _ = _build_staged_smooth_refit(model)
        pairs = _range_rows(refit._ranges, df_clean)
        outside = _outside_mask(pairs, n=n_new)
        raws, bys, zeros = refit._design_rows(df_clean, "average")
        _, se_new = refit._core.prediction(raws, bys, zeros, corrected=bool(corrected))
        epi_var = np.maximum(np.asarray(se_new, dtype=np.float64), 0.0) ** 2
        # With groups= the held-out residuals come from groups their fold never
        # saw, so the aleatoric variance below already holds the group variance.
        group_var = {} if model.groups else {
            index: sd**2 for index, _, _, sd in _unseen_group_effects(
                refit._blocks, refit.smoothing, float(refit.sigma) ** 2, df_clean)}
        for extra in group_var.values():
            epi_var = epi_var + extra
        rdf = float(refit._core.residual_df) if refit._core.residual_df is not None else None

        if decompose_epistemic:
            stage_vars: dict[str, np.ndarray] = {}
            sum_st = np.zeros_like(epi_var)
            for idx, sname in enumerate(block_stages):
                _, se_b = refit._core.effect(
                    idx,
                    raws[idx],
                    bys[idx],
                    zero_rows_have_no_effect=zeros[idx],
                    corrected=bool(corrected),
                )
                v_b = np.maximum(np.asarray(se_b, dtype=np.float64), 0.0) ** 2
                v_b = v_b + group_var.get(idx, 0.0)
                if sname not in stage_vars:
                    stage_vars[sname] = np.zeros_like(epi_var)
                stage_vars[sname] = stage_vars[sname] + v_b
                sum_st += v_b
            for sname, arr in stage_vars.items():
                extra_cols[f"epi_var::stage_{sname}"] = arr
            extra_cols["epi_var::intercept_and_cov"] = epi_var - sum_st

        epi_var_train = None
        if model._data is not None:
            r_tr, b_tr, z_tr = refit._design_rows(model._data, "average")
            _, se_tr = refit._core.prediction(r_tr, b_tr, z_tr, corrected=bool(corrected))
            epi_var_train = np.maximum(np.asarray(se_tr, dtype=np.float64), 0.0) ** 2

    # Estimate aleatoric variance strictly from judged OOF residuals (minus epistemic variance)
    if oof_resid is not None and judged is not None and np.any(judged):
        r_j = oof_resid[judged]
        ev_j = None if epi_var_train is None else epi_var_train[judged]
        raw_mse = float(np.mean(r_j**2))
        if ev_j is not None:
            mean_ale = max(float(np.mean(r_j**2 - ev_j)), 0.0)
        else:
            mean_ale = max(raw_mse, 0.0)
        if aleatoric == "homoscedastic":
            ale_var = np.full(n_new, mean_ale, dtype=np.float64)
            ale_var_train = np.full(r_j.size, mean_ale, dtype=np.float64)
        else:
            tr_j = model._data.filter(pl.Series(judged))
            cols = [c for c in tr_j.columns if c != model.target]
            vm, sf, fb = fit_heteroscedastic_aleatoric(
                tr_j, r_j, epi_var_train=ev_j, columns=cols, folds=min(5, max(2, model.folds)), seed=model.seed
            )
            ale_var = predict_heteroscedastic_aleatoric(vm, sf, fb, df_clean)
            ale_var_train = predict_heteroscedastic_aleatoric(vm, sf, fb, tr_j)
    else:
        # Fallback if frozen without OOF residuals: use cv_risk minus mean epistemic
        fallback_ale = max(float(model.cv_risk) - float(np.mean(epi_var)), 0.0)
        ale_var = np.full(n_new, fallback_ale, dtype=np.float64)
        ale_var_train = None

    if check_misspecification and oof_resid is not None and judged is not None and np.any(judged):
        tr_j = model._data.filter(pl.Series(judged))
        cols = [c for c in tr_j.columns if c != model.target]
        flagged, resid_r2 = check_aleatoric_misspecification(
            tr_j, oof_resid[judged], columns=cols, seed=model.seed
        )
        if flagged:
            warnings.warn(
                f"Residual structure detected (3-fold tree CV R^2 = {resid_r2:.1%} on OOF residuals): "
                "reported aleatoric uncertainty may include unmodeled interactions or nonlinearities.",
                UserWarning,
                stacklevel=2,
            )

    epi_sd = np.sqrt(np.maximum(epi_var, 0.0))
    ale_sd = np.sqrt(np.maximum(ale_var, 0.0))
    tot_var = np.maximum(epi_var, 0.0) + np.maximum(ale_var, 0.0)
    tot_sd = np.sqrt(tot_var)

    # Critical values (studentized conformal on OOF judged rows, or Student-t / Normal)
    p_hi = 0.5 + 0.5 * float(level)
    crit_mean = (
        student_t_quantile(p_hi, rdf)
        if (distribution == "t" and rdf is not None and rdf > 0.0)
        else float(_NORM.inv_cdf(p_hi))
    )
    if conformal and oof_resid is not None and judged is not None and ale_var_train is not None:
        ev_j = np.zeros(int(np.sum(judged)), dtype=np.float64) if epi_var_train is None else epi_var_train[judged]
        tot_sd_tr = np.sqrt(np.maximum(ev_j, 0.0) + np.maximum(ale_var_train, 0.0))
        crit_pred = _conformal_scale(oof_resid[judged], tot_sd_tr, level)
    else:
        crit_pred = crit_mean

    warp = getattr(model, "copula_warp", None)
    if warp is not None:
        # Exact Law of Total Variance on the original response scale + monotone conformal quantiles
        dec = warp.predictive_decomposition(
            mu_link, epi_sd, ale_sd, level=level, df=(rdf if distribution == "t" else None)
        )
        mean_out = dec["mean"]
        std_out = dec["std"]
        epi_out = dec["epistemic"]
        ale_out = dec["aleatoric"]
        share_out = dec["epistemic_share"]
        mean_lower = warp.inverse(mu_link - crit_mean * epi_sd)
        mean_upper = warp.inverse(mu_link + crit_mean * epi_sd)
        pred_lower = warp.inverse(mu_link - crit_pred * tot_sd)
        pred_upper = warp.inverse(mu_link + crit_pred * tot_sd)
    else:
        mean_out = mu_link
        std_out = tot_sd
        epi_out = epi_sd
        ale_out = ale_sd
        share_out = np.where(tot_var > 0.0, epi_var / tot_var, 0.0)
        mean_lower = mu_link - crit_mean * epi_sd
        mean_upper = mu_link + crit_mean * epi_sd
        pred_lower = mu_link - crit_pred * tot_sd
        pred_upper = mu_link + crit_pred * tot_sd

    base_cols = [
        "mean",
        "std",
        "epistemic",
        "aleatoric",
        "epistemic_share",
        "mean_lower",
        "mean_upper",
        "pred_lower",
        "pred_upper",
        "outside_range",
    ]
    all_cols = tuple(base_cols + list(extra_cols.keys()))
    rows = []
    for i in range(n_new):
        row: dict[str, Any] = {
            "mean": float(mean_out[i]),
            "std": float(std_out[i]),
            "epistemic": float(epi_out[i]),
            "aleatoric": float(ale_out[i]),
            "epistemic_share": float(share_out[i]),
            "mean_lower": float(mean_lower[i]),
            "mean_upper": float(mean_upper[i]),
            "pred_lower": float(pred_lower[i]),
            "pred_upper": float(pred_upper[i]),
            "outside_range": bool(outside[i]),
        }
        for column, arr in extra_cols.items():
            row[column] = float(arr[i])
        rows.append(row)
    return output_frame(rows, output, columns=all_cols)

