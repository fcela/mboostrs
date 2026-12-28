"""Immutable fluent staged boosting (`mboostrs.staged`) and automatic fitting (`mboostrs.autofit`).

Component-wise boosting selects one base learner per iteration by in-sample
gradient SSE reduction, which favors high-degree-of-freedom learners (`brad`,
`btree`, tensor interactions) over smooth main effects (`bbs`, `bols`) when
mixed into a single formula. Staged boosting eliminates that selection bias by
chaining specifications sequentially on the link scale via exact fold-local
out-of-fold (OOF) offsets:

.. math::

    \\eta(X) = \\eta_0 + f_1(X) + f_2(X) + \\dots + f_S(X)

Each stage tunes its own stopping iteration ``mstop`` on fold-local
OOF residuals and defaults to ``gate="cv"`` (auto-skipping any stage that does
not improve OOF CV risk). Every ``.boost(...)`` call returns a **new**
:class:`StagedBoostModel`, so interactive branching and Jupyter cell re-runs
are safe.

Examples
--------
Interactive exploration and branching::

    import mboostrs as mb

    m1 = mb.staged(train, "charges", "bbs(age) + bbs(bmi) + bols(smoker)", folds=5)
    m2 = m1.boost("bbs(bmi, by=smoker)", name="pairs")
    m_rad  = m2.boost("brad(age, bmi, df=48, kernel='matern32', weights=ard)",
                      name="surface", env={"ard": ard})
    m_tree = m2.boost("btree(age, bmi, smoker, maxdepth=5)", name="tree")

One-line automatic staged fitting (with optional surrogate such as Kumo)::

    m = mb.autofit(train, "charges", folds=5)                # surrogate="auto" (default)
    m = mb.autofit(train, "charges", surrogate="none")       # pure mboostrs (CPU, offline)
    m = mb.autofit(train, "charges", surrogate="kumo")       # Kumo DGP spec -> 4 stages
    preds = m.predict(test)
    m.decompose(test)                                        # per-row stage attribution
"""
from __future__ import annotations

import contextvars
import functools
import importlib
import math
import os
import re
import time as _time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import polars as pl

from mboostrs._control import boost_control
from mboostrs._names import quote_name
from mboostrs.double_model import DoubleModel, lss_family_name
from mboostrs.families import (
    SURVIVAL_FAMILIES,
    Binomial,
    Expectile,
    GammaReg,
    Gaussian,
    Huber,
    Laplace,
    NBinomial,
    Poisson,
    PropOdds,
    Quantile,
    survival_refusal,
)
from mboostrs.folds import FoldScheme, grouped_folds, rolling_folds
from mboostrs.gamboost import gamboost
from mboostrs.interactions import (
    factor_by_heredity_checked_by_caller,
    warn_factor_by_without_main,
)
from mboostrs.learners import Buser
from mboostrs.transforms import collecting_missingness

_gm = importlib.import_module("mboostrs.gamboost")

# Marks a keyword argument the caller did not pass (``None`` is a valid value).
_UNSET: Any = object()

#: Issued once by every outermost ``autofit`` call, on every route (pure,
#: Kumo, a supplied ``DgpSpec``, and the distributional double model), and
#: recorded on the result as ``cv_risk_note``. The specification search reads
#: every label before the fold risks are computed, so those risks are
#: conditional on a specification the same labels chose; a supplied
#: ``DgpSpec`` warns too, because autofit cannot tell which rows it was
#: discovered on.
AUTOFIT_CV_RISK_WARNING = (
    "autofit: cv_risk is conditional on the specification discovered using all "
    "labels, so it is optimistic as an estimate of predictive performance. Do "
    "not compare it against honest cross-validation or use it to weight an "
    "ensemble. Use nested cross-validation (rerun the whole autofit search "
    "inside each outer fold) or an untouched holdout for an honest estimate."
)

# Depth of nested ``autofit`` calls. The distributional search fits its mean
# and spread (and its fold comparisons) by calling ``autofit`` internally;
# only the outermost call warns, so one user call gives one warning.
_AUTOFIT_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "mboostrs_autofit_depth", default=0)

# Setting MBOOSTRS_SLOW_STAGE_SCORING=1 makes each stage score its held-out
# folds with one `predict` call per evaluated step. The pairs and surface
# stages used to always score that way; the setting keeps the old route
# available so results can be checked against it.
_SLOW_STAGE_SCORING_ENV = "MBOOSTRS_SLOW_STAGE_SCORING"


def _slow_stage_scoring() -> bool:
    return os.environ.get(_SLOW_STAGE_SCORING_ENV, "").strip() not in ("", "0", "false", "False")

__all__ = [
    "FamilySelectionEvidence",
    "FittedStage",
    "StageSpec",
    "StagedBoostModel",
    "autofit",
    "staged",
    "stages_from_spec",
]


# ---------------------------------------------------------------------------
# Pure-Python/NumPy log-gamma helper (no SciPy dependency at import or runtime)
# ---------------------------------------------------------------------------

def _gammaln(x: float | np.ndarray) -> float | np.ndarray:
    """Compute ``log(Gamma(x))`` without requiring SciPy."""
    if np.ndim(x) == 0:
        return math.lgamma(float(x))
    arr = np.asarray(x, dtype=np.float64)
    out = np.fromiter((math.lgamma(float(v)) for v in arr.ravel()), dtype=np.float64, count=arr.size)
    return out.reshape(arr.shape)


# ---------------------------------------------------------------------------
# Pure-NumPy deterministic fold splitters (no scikit-learn dependency)
# ---------------------------------------------------------------------------

def _make_kfold_splits(
    y: np.ndarray,
    *,
    folds: int,
    stratified: bool,
    seed: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    n = y.shape[0]
    if folds < 2 or folds > n:
        raise ValueError(f"folds must satisfy 2 <= folds <= n ({n}), got {folds}")
    rng = np.random.default_rng(seed)

    if stratified:
        labels = np.unique(y)
        fold_buckets: list[list[int]] = [[] for _ in range(folds)]
        for lbl in labels:
            idx = np.flatnonzero(y == lbl)
            rng.shuffle(idx)
            for pos, row_i in enumerate(idx):
                fold_buckets[pos % folds].append(int(row_i))
        val_lists = [np.sort(np.asarray(b, dtype=np.int64)) for b in fold_buckets]
    else:
        perm = rng.permutation(n)
        chunks = np.array_split(perm, folds)
        val_lists = [np.sort(np.asarray(c, dtype=np.int64)) for c in chunks]

    all_idx = np.arange(n, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for va in val_lists:
        mask = np.ones(n, dtype=bool)
        mask[va] = False
        tr = all_idx[mask]
        splits.append((tr, va))
    return tuple(splits)


def _normalize_groups(
    groups: str | Sequence[str] | None,
    columns: Sequence[str],
    target: str,
) -> tuple[str, ...]:
    """Validate and normalize ``groups=`` to a tuple of unique column names."""
    if groups is None:
        return ()
    cols: tuple[str, ...]
    if isinstance(groups, str):
        cols = (groups,)
    elif isinstance(groups, Sequence):
        cols = tuple(groups)
    else:
        raise TypeError(
            f"groups must be a column name, sequence of column names, or None; "
            f"got {type(groups).__name__}"
        )
    out: list[str] = []
    col_set = set(columns)
    for g in cols:
        if not isinstance(g, str) or not g:
            raise ValueError(f"Each group entry must be a non-empty column name string, got {g!r}")
        if g == target:
            raise ValueError(f"groups must not include the target column {target!r}")
        if g not in col_set:
            raise KeyError(f"Group column {g!r} not found in data.")
        if g not in out:
            out.append(g)
    return tuple(out)


def _validate_time_col(
    time_col: str | None,
    columns: Sequence[str],
    target: str,
) -> str | None:
    if time_col is None:
        return None
    if not isinstance(time_col, str) or not time_col:
        raise ValueError(f"time must be a column name string or None, got {type(time_col).__name__}")
    if time_col == target:
        raise ValueError("time must not name the target column")
    if time_col not in set(columns):
        raise KeyError(f"Time column {time_col!r} not found in data.")
    return time_col


def _extract_splits_from_scheme(
    scheme: FoldScheme,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    scored = scheme.judge if scheme.judge is not None else scheme.held_out
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for b in range(scheme.weights.shape[1]):
        tr = np.flatnonzero(scheme.weights[:, b] > 0.0).astype(np.int64)
        va = np.flatnonzero(scored[:, b]).astype(np.int64)
        splits.append((tr, va))
    return tuple(splits)


def _parse_time_series(series: pl.Series) -> tuple[np.ndarray, bool]:
    """Return ``(time_array_for_rolling_folds, parsed_from_string)``."""
    if series.null_count() > 0:
        raise ValueError(
            f"Time column {series.name!r} contains null values; drop or impute them first."
        )
    dt = series.dtype
    if dt in (pl.Date, pl.Datetime):
        return series.to_numpy(), False
    if dt.is_numeric():
        return series.cast(pl.Float64).to_numpy(), False
    if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
        s_utf = series.cast(pl.Utf8)
        for fn in (
            lambda s: s.str.to_date(strict=False),
            lambda s: s.str.to_datetime(strict=False),
        ):
            parsed = fn(s_utf)
            if parsed.null_count() == 0:
                return parsed.to_numpy(), True
        # Fall back to numpy datetime64 parser for ISO-like strings
        try:
            return np.asarray(s_utf.to_list(), dtype="datetime64[ns]"), True
        except Exception as exc:
            raise ValueError(
                f"Time column {series.name!r} has string values that cannot be parsed as dates "
                f"or numbers (e.g. {s_utf[0]!r})."
            ) from exc
    return series.cast(pl.Float64).to_numpy(), False


def _resolve_fold_splits(
    raw_df: pl.DataFrame,
    y: np.ndarray,
    *,
    folds: int | FoldScheme,
    groups: tuple[str, ...],
    time_col: str | None,
    stratified: bool,
    seed: int,
    weights: np.ndarray | None,
) -> tuple[tuple[tuple[np.ndarray, np.ndarray], ...], FoldScheme | None, int, str]:
    """Build exact (train_idx, val_idx) fold tuples honoring FoldScheme, time, and groups."""
    n = y.shape[0]
    if isinstance(folds, FoldScheme):
        if folds.weights.shape[0] != n:
            raise ValueError(
                f"FoldScheme has {folds.weights.shape[0]} rows, expected {n} to match data."
            )
        splits = _extract_splits_from_scheme(folds)
        return splits, folds, len(splits), folds.scheme

    if not isinstance(folds, (int, np.integer)) or isinstance(folds, bool):
        raise TypeError(
            f"folds must be an int or FoldScheme, got {type(folds).__name__}"
        )
    n_folds = int(folds)

    if time_col is not None:
        t_vals, _ = _parse_time_series(raw_df[time_col])
        n_splits = min(n_folds, max(2, n // 2)) if n < 10 else n_folds
        scheme = rolling_folds(n, B=n_splits, time=t_vals, weights=weights)
        splits = _extract_splits_from_scheme(scheme)
        return splits, scheme, len(splits), f"rolling {len(splits)}-fold ({time_col})"

    if groups:
        if len(groups) == 1:
            g_labels = raw_df[groups[0]].cast(pl.Utf8).fill_null("__MISSING__").to_numpy()
        else:
            joined = pl.concat_str(
                [pl.col(g).cast(pl.Utf8).fill_null("__MISSING__") for g in groups],
                separator="\x1f",
            )
            g_labels = raw_df.select(joined.alias("_g"))["_g"].to_numpy()
        n_unique_groups = int(np.unique(g_labels).size)
        if n_unique_groups < 2:
            raise ValueError(
                f"groups={groups!r} has only {n_unique_groups} distinct group; need at least 2."
            )
        n_splits = min(n_folds, n_unique_groups)
        scheme = grouped_folds(g_labels, B=n_splits, seed=seed, weights=weights)
        splits = _extract_splits_from_scheme(scheme)
        grp_lbl = ",".join(groups)
        return splits, scheme, len(splits), f"grouped {len(splits)}-fold ({grp_lbl})"

    splits = _make_kfold_splits(y, folds=n_folds, stratified=stratified, seed=seed)
    lbl = f"{'stratified ' if stratified else ''}{n_folds}-fold"
    return splits, None, n_folds, lbl


def _eval_splits_loss(
    y: np.ndarray,
    fold_eta: np.ndarray,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    family: Any,
    weights: np.ndarray | None = None,
    models: Sequence[Any] | None = None,
    position: int | None = None,
) -> float:
    """Weighted mean family loss over every judged ``(fold, val_idx)`` entry.

    ``y`` is one target vector shared by every fold, or a ``(folds, n)`` array
    holding each fold's own target (the copula warp fitted on that fold's
    training rows). ``models`` and ``position`` are as in :func:`_held_out_loss`.
    """
    ys = [_fold_target(y, k)[va] for k, (_, va) in enumerate(splits)]
    etas = [fold_eta[k, va] for k, (_, va) in enumerate(splits)]
    ws = None if weights is None else [weights[va] for _, va in splits]
    return _held_out_loss(ys, etas, ws, family, models, position)


def _saturated_eta(family: Any, y: np.ndarray) -> np.ndarray | None:
    """The link-scale prediction equal to each observation, or None when the
    family's loss is already zero at a perfect prediction (Binomial) or its
    link is not one of the identity or log links handled here."""
    name = type(family).__name__
    if name in ("Gaussian", "GaussReg", "Laplace", "Huber", "Quantile", "Expectile"):
        return np.asarray(y, dtype=np.float64)
    if name in ("Poisson", "NBinomial", "GammaReg"):
        return np.log(np.maximum(np.asarray(y, dtype=np.float64), 1e-300))
    return None


def _eval_splits_floor(
    y: np.ndarray,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    family: Any,
    weights: np.ndarray | None,
    models: Sequence[Any] | None,
    position: int | None,
) -> float:
    """Held-out loss at a perfect prediction, scored like `_eval_splits_loss`:
    the floor that a stage's gain is measured against."""
    ys = [_fold_target(y, k)[va] for k, (_, va) in enumerate(splits)]
    etas = []
    for yk in ys:
        eta = _saturated_eta(family, yk)
        if eta is None:
            return 0.0
        etas.append(eta)
    ws = None if weights is None else [weights[va] for _, va in splits]
    return _held_out_loss(ys, etas, ws, family, models, position)


def _held_out_loss(
    ys: Sequence[np.ndarray],
    etas: Sequence[np.ndarray],
    ws: Sequence[np.ndarray] | None,
    family: Any,
    models: Sequence[Any] | None = None,
    position: int | None = None,
) -> float:
    """Weighted mean held-out loss pooled over folds, computed by the family's
    own Rust risk.

    A family with a nuisance parameter estimates it on each fold's training
    rows while boosting: NBinomial's size, GammaReg's shape, adaptive Huber's
    ``delta``. With ``models`` (one fitted fold model per fold), each fold's
    rows are scored at that model's nuisance value at step ``position``
    (default: its own step count); step 0 is the value estimated at the
    stage's starting predictor. Without models the family's constructor
    values are used, which is exact for families without a nuisance.
    """
    from mboostrs.explore import _fitted_family_score, _score

    total, weight_sum = 0.0, 0.0
    for k, (yk, ek) in enumerate(zip(ys, etas, strict=True)):
        if len(yk) == 0:
            continue
        wk = np.ones(len(yk)) if ws is None else np.asarray(ws[k], dtype=np.float64)
        sw = float(np.sum(wk))
        if sw <= 0.0:
            continue
        if models is not None:
            score = _fitted_family_score(models[k], family, yk, ek, wk, mstop=position)
        else:
            score = _score(family, yk, ek, wk)
        total += score * sw
        weight_sum += sw
    return total / max(weight_sum, 1e-12)


def _fold_target(y: np.ndarray, k: int) -> np.ndarray:
    """Fold ``k``'s target vector from a shared ``(n,)`` or per-fold ``(folds, n)`` array."""
    return y if y.ndim == 1 else y[k]


def _fit_target_warp(y_raw: np.ndarray) -> Any:
    """Fit the rank-Gaussian copula warp on the finite values of ``y_raw``.

    The warp keeps a lower bound of 0 when every value is non-negative, so
    predictions stay in the target's support.
    """
    from mboostrs.uncertainty import EmpiricalCopulaWarp

    fin = y_raw[np.isfinite(y_raw)]
    lower = 0.0 if fin.size and float(np.min(fin)) >= 0.0 else None
    return EmpiricalCopulaWarp.fit(fin, lower_bound=lower)


def _check_copula_inputs(df: pl.DataFrame, target: str, family: str | Any) -> None:
    """Refuse a copula warp on a non-Gaussian family or a non-continuous target."""
    if isinstance(family, str):
        if family.strip().lower() not in ("auto", "gaussian"):
            raise ValueError(
                f"copula=True fits in standard-normal latent space and requires "
                f"family='auto' or 'gaussian'; got {family!r}."
            )
    elif type(family).__name__ != "Gaussian":
        raise ValueError(
            f"copula=True fits in standard-normal latent space and requires "
            f"Gaussian family; got {type(family).__name__}."
        )
    if not df[target].dtype.is_numeric():
        raise ValueError("copula=True requires a continuous numeric target column.")
    vals = df[target].cast(pl.Float64).to_numpy()
    if np.unique(vals[np.isfinite(vals)]).size <= 2:
        raise ValueError("copula=True is for continuous targets, not binary responses.")


def _oof_eta_from_splits(
    fold_eta: np.ndarray,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
    n: int,
) -> np.ndarray:
    """Aggregate fold-local OOF link predictions; rows never judged (rolling initial) are NaN."""
    sums = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)
    for k, (_, va) in enumerate(splits):
        sums[va] += fold_eta[k, va]
        counts[va] += 1
    out = np.full(n, np.nan, dtype=np.float64)
    scored = counts > 0
    out[scored] = sums[scored] / counts[scored]
    return out


# ---------------------------------------------------------------------------
# Frame normalization, column sanitization, and family resolution
# ---------------------------------------------------------------------------

def _to_polars(data: Any) -> pl.DataFrame:
    if isinstance(data, pl.DataFrame):
        return data
    if hasattr(data, "to_dict") and not isinstance(data, dict):
        # pandas DataFrame or compatible
        return pl.from_pandas(data)
    return pl.DataFrame(data)


def _build_col_sanitizer(columns: list[str]) -> dict[str, str]:
    used: set[str] = set()
    mapping: dict[str, str] = {}
    for c in columns:
        s = re.sub(r"[^0-9A-Za-z_]", "_", c)
        if not s or s[0].isdigit():
            s = "f_" + s
        base = s
        k = 2
        while s in used:
            s = f"{base}_{k}"
            k += 1
        used.add(s)
        mapping[c] = s
    return mapping


def _prepare_clean_frame(df: pl.DataFrame, target: str | None) -> pl.DataFrame:
    """Cast categoricals/booleans/dates cleanly and map non-finite floats to null."""
    exprs = []
    for c in df.columns:
        if c == target:
            continue
        dt = df[c].dtype
        if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
            exprs.append(pl.col(c).cast(pl.Utf8).fill_null("__MISSING__"))
        elif dt == pl.Boolean:
            exprs.append(pl.col(c).cast(pl.Int8))
        elif dt in (pl.Date, pl.Datetime, pl.Duration, pl.Time, pl.Decimal):
            exprs.append(pl.col(c).cast(pl.Float64))
        elif dt.is_float():
            exprs.append(
                pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
            )
    return df.with_columns(exprs) if exprs else df


_FAMILY_ALIASES: dict[str, Callable[[], Any]] = {
    "gaussian": Gaussian,
    "normal": Gaussian,
    "binomial": Binomial,
    "bernoulli": Binomial,
    "poisson": Poisson,
    "gamma": GammaReg,
    "gammareg": GammaReg,
    "laplace": Laplace,
    "lad": Laplace,
    "huber": Huber,
    "quantile": Quantile,
    "expectile": Expectile,
    "nbinomial": NBinomial,
    "propodds": PropOdds,
}

_UNSUPPORTED_FAMILIES = ("Multinomial", "LSS")


def _resolve_family(family: str | Any) -> Any:
    if isinstance(family, str):
        key = family.strip().lower()
        if key not in _FAMILY_ALIASES:
            raise ValueError(
                f"Unknown family {family!r}; expected one of {sorted(_FAMILY_ALIASES)} "
                f"or an mboostrs scalar-link family object."
            )
        fam = _FAMILY_ALIASES[key]()
    else:
        fam = family
    cname = type(fam).__name__
    if isinstance(fam, SURVIVAL_FAMILIES) or getattr(fam, "_survival", False):
        raise ValueError(survival_refusal("staged() and autofit()", cname))
    if any(tok in cname for tok in _UNSUPPORTED_FAMILIES):
        raise ValueError(
            f"staged() supports scalar-link families only; {cname} requires "
            f"matrix or multi-parameter offsets."
        )
    return fam


def _check_stage_options(*, radial_kernel: str, tree_maxdepth: int, max_pairs: int = 0,
                         max_mstop: int = 1, nu: float = 0.1) -> None:
    """Refuse an automatic-stage option before any fit, so a typo raises
    instead of failing inside an optional stage."""
    from mboostrs._validate import check_int_at_least
    from mboostrs.learners import _BRAD_KERNELS

    if radial_kernel not in _BRAD_KERNELS:
        raise ValueError(f"radial_kernel must be one of {_BRAD_KERNELS}, got {radial_kernel!r}")
    check_int_at_least("tree_maxdepth", tree_maxdepth, 1)
    check_int_at_least("max_pairs", max_pairs, 0)
    check_int_at_least("max_mstop", max_mstop, 1)
    if not (isinstance(nu, (int, float)) and 0.0 < float(nu) <= 1.0):
        raise ValueError(f"nu must be in (0, 1], got {nu!r}")


def _validate_target_values(df: pl.DataFrame, target: str, caller: str) -> None:
    """Reject missing or non-finite target values before family probing or CV."""
    col = df[target]
    n_null = int(col.null_count())
    n_non_finite = (
        int((~col.is_finite()).fill_null(False).sum()) if col.dtype.is_float() else 0
    )
    n_bad = n_null + n_non_finite
    if n_bad > 0:
        raise ValueError(
            f"{caller}: target column {target!r} contains {n_bad} missing/non-finite "
            f"value(s) out of {df.height} rows (expected a finite response); drop or "
            f"filter rows with missing targets before fitting."
        )


def _refuse_survival_target(target: str, columns: Sequence[str]) -> None:
    """A `Surv(time, event)` target names two columns; say so instead of
    reporting a missing column."""
    if target not in columns and target.replace(" ", "").startswith("Surv("):
        raise ValueError(survival_refusal("staged() and autofit()"))


def _infer_family_and_target(
    df: pl.DataFrame, target: str, family: str | Any
) -> tuple[Any, str | None, Callable[[pl.DataFrame], pl.DataFrame] | None]:
    """Resolve `family='auto'` and optional binary label recoding to 0/1."""
    _refuse_survival_target(target, df.columns)
    col = df[target]
    dt = col.dtype
    fam: Any
    if isinstance(family, str) and family.strip().lower() == "auto":
        non_null = col.drop_nulls()
        n_uniq = non_null.n_unique()
        if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum, pl.Boolean):
            if n_uniq == 2:
                fam = Binomial()
            else:
                raise ValueError(
                    f"Target {target!r} has {n_uniq} categorical levels; "
                    f"staged()/autofit() supports numeric, binary and ordered targets. For "
                    f"ordered categories pass family=PropOdds(levels=[...]) with the lowest first; "
                    f"for unordered ones use gamboost with Multinomial()."
                )
        elif n_uniq == 2:
            fam = Binomial()
        else:
            fam = Gaussian()
    else:
        fam = _resolve_family(family)

    # For Binomial, ensure 0/1 Int64 target (preserving positive label for metadata)
    pos_label: str | None = None
    target_fn: Callable[[pl.DataFrame], pl.DataFrame] | None = None
    if type(fam).__name__ == "Binomial":
        if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
            levels = sorted(col.drop_nulls().cast(pl.Utf8).unique().to_list())
            if len(levels) != 2:
                raise ValueError(f"Binomial family requires 2 target levels, found {len(levels)}: {levels[:5]}")
            pos_label = str(levels[1])
            target_fn = _RecodeBinaryTarget(target, "string", pos_label)
        elif dt == pl.Boolean:
            pos_label = "True"
            target_fn = _RecodeBinaryTarget(target, "boolean", None)
        else:
            vals = sorted(col.drop_nulls().cast(pl.Float64).unique().to_list())
            if vals != [0.0, 1.0] and len(vals) == 2:
                pos_val = vals[1]
                pos_label = str(pos_val)
                target_fn = _RecodeBinaryTarget(target, "number", pos_val)
            elif len(vals) <= 2:
                pos_label = "1"
            # More than two values in [0, 1] are proportions: the binomial
            # likelihood takes them as they are, and there is no event label.
    elif isinstance(fam, PropOdds):
        ordered = _ordered_levels(col, target, fam)
        fam = PropOdds(levels=ordered)
        target_fn = _RecodeOrderedTarget(target, ordered)
    return fam, pos_label, target_fn


def _ordered_levels(col: pl.Series, target: str, family: PropOdds) -> tuple[Any, ...]:
    """The categories of an ordered target, lowest first, checked against the data.

    They come from ``levels=``, from an Enum column's order, or from
    ``n_levels=K`` for whole numbers 1..K.
    """
    if family.levels is not None:
        levels = family.levels
    elif isinstance(col.dtype, pl.Enum):
        levels = tuple(col.dtype.categories.to_list())
        if family.n_levels not in (None, len(levels)):
            raise ValueError(f"n_levels={family.n_levels} but target {target!r} has "
                             f"{len(levels)} ordered categories")
    elif family.n_levels is not None and col.dtype.is_numeric():
        levels = tuple(range(1, family.n_levels + 1))
    else:
        raise ValueError(
            f"the order of the categories of target {target!r} is not known; pass "
            f"PropOdds(levels=[...]) with the categories lowest first")
    PropOdds(levels=levels)  # at least three, all distinct
    known = set(levels)
    unknown = sorted({str(v) for v in col.drop_nulls().unique().to_list() if v not in known})
    if unknown:
        raise ValueError(f"target {target!r} has value(s) {unknown[:5]} not among the "
                         f"PropOdds levels {list(levels)}")
    return tuple(levels)


def _level_scores(levels: Sequence[Any]) -> np.ndarray:
    """The number each ordered level stands for: its own value when the levels
    are numbers, else its position 1..K."""
    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in levels):
        return np.asarray(levels, dtype=np.float64)
    return np.arange(1.0, len(levels) + 1.0)


def _marginal_thresholds(y: np.ndarray, n_levels: int, w: np.ndarray | None,
                         offset: float) -> np.ndarray:
    """Proportional-odds thresholds of the observed level shares, for a constant
    predictor ``offset``. Half a row is added to each level, so a level absent
    from ``y`` keeps a small probability."""
    share = np.bincount(y.astype(np.int64) - 1, weights=w, minlength=n_levels) + 0.5
    cum = np.cumsum(share)[:-1] / np.sum(share)
    return offset + np.log(cum / (1.0 - cum))


def _levels_missing_in_training(
    y: np.ndarray, splits: tuple[tuple[np.ndarray, np.ndarray], ...], w: np.ndarray | None,
) -> list[float]:
    """The values of ``y`` that some fold's training rows do not contain."""
    used = np.ones(y.shape[0], dtype=bool) if w is None else w > 0.0
    values = np.unique(y[used])
    return [float(v) for v in values
            if any(not np.any((y[tr] == v) & used[tr]) for tr, _ in splits)]


def _ordered_probabilities(eta: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """``(n, K)`` level probabilities of a proportional-odds model."""
    from mboostrs._rust import propodds_response

    eta = np.asarray(eta, dtype=np.float64)
    flat = propodds_response(eta.tolist(), np.asarray(thresholds, dtype=np.float64).tolist())
    return np.asarray(flat, dtype=np.float64).reshape(eta.size, len(thresholds) + 1)


def _ordered_null_risk(y: np.ndarray, fold_eta: np.ndarray, thresholds: np.ndarray,
                       splits: tuple[tuple[np.ndarray, np.ndarray], ...],
                       w: np.ndarray | None) -> float:
    """Held-out log loss of each fold's constant level shares."""
    losses, weights = [], []
    for k, (_, va) in enumerate(splits):
        prob = _ordered_probabilities(fold_eta[k, va], thresholds[k])
        losses.append(-np.log(prob[np.arange(va.size), y[va].astype(np.int64) - 1]))
        weights.append(np.ones(va.size) if w is None else w[va])
    return _wmean(np.concatenate(losses), np.concatenate(weights))


def _null_offset(
    y: np.ndarray,
    family: Any,
    weights: np.ndarray | None = None,
) -> float:
    """Stage-0 intercept on the family's link scale.

    Uses the family's own offset rule in the Rust core (``Family::offset``),
    the rule an explicit ``gamboost`` fit uses: weighted, and honouring
    family parameters such as ``Quantile(qoffset=...)``.
    """
    from mboostrs._rust import family_offset
    from mboostrs.families import _family_params, _family_rust_name

    y = np.ascontiguousarray(y, dtype=np.float64)
    w = (np.ones_like(y) if weights is None
         else np.ascontiguousarray(weights, dtype=np.float64))
    return float(family_offset(_family_rust_name(family), _family_params(family), y, w))


# ---------------------------------------------------------------------------
# Fast single-pass path prediction with arbitrary vector offset
# ---------------------------------------------------------------------------

def _predict_path_with_offset(
    model: Any,
    newdata: pl.DataFrame,
    positions: list[int],
    offset: np.ndarray,
    *,
    extrapolation: str,
    unseen_levels: str,
) -> np.ndarray:
    """Return `(len(positions), n_new)` link predictions for `positions` with `offset`."""
    n_new = newdata.height
    off = np.asarray(offset, dtype=np.float64)
    if off.shape != (n_new,):
        raise ValueError(f"offset shape {off.shape} != ({n_new},)")

    store = model._replay_store() if getattr(model, "_learners_spec", None) is not None else None
    if store is not None and not _slow_stage_scoring():
        try:
            # The same preparation `GAMBoostModel.predict` runs for new rows,
            # done once for every position: the `%X%` designs from the raw
            # columns, the recipe, then the designs over encoded columns.
            clamp = _gm._tensor_margin_clamp(model, newdata, extrapolation)
            prepared, buser_newdata = _gm._replay_interactions(
                model, newdata, None, stage="raw", unseen_levels=unseen_levels, clamp=clamp
            )
            prepared = _gm._replay_transforms(model, prepared, unseen_levels)
            prepared, buser_newdata = _gm._replay_interactions(
                model, prepared, buser_newdata, stage="encoded", unseen_levels=unseen_levels, clamp=clamp
            )
            x_data, by_data = model._replay_slices(prepared, buser_newdata)
            x_data, by_data = model._apply_extrapolation_policy(
                x_data, extrapolation, by_data
            )
            etas = store.predict_newdata_grid(
                off,
                model._selected_rust(),
                model._coefs_rust(),
                x_data,
                positions,
                by_data,
                unseen_levels=unseen_levels,
            )
            return np.vstack([np.asarray(e, dtype=np.float64) for e in etas])
        except Exception:
            pass

    rows = []
    for pos in positions:
        if pos == 0:
            rows.append(off.copy())
        else:
            p = model.predict(
                newdata,
                type="link",
                mstop=pos,
                offset=off,
                extrapolation=extrapolation,
                unseen_levels=unseen_levels,
            )
            rows.append(np.asarray(p, dtype=np.float64))
    return np.vstack(rows)


def _eval_grid_positions(max_m: int, *, fast_store: bool) -> list[int]:
    if max_m <= 0:
        return [0]
    if fast_store:
        step = 1 if max_m <= 200 else (2 if max_m <= 600 else (5 if max_m <= 1500 else 10))
        pts = list(range(0, max_m + 1, step))
        if pts[-1] != max_m:
            pts.append(max_m)
        return pts
    pts_set = {0, 1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, max_m}
    if max_m > 200:
        step = max(25, max_m // 20)
        pts_set.update(range(200, max_m + 1, step))
    return sorted(p for p in pts_set if 0 <= p <= max_m)


def _stage_extrapolation(rhs: str, default_extrapolation: str) -> str:
    """Always clip 2D tensor-product splines (``%X%``) at training boundaries.

    1D B-splines extrapolate linearly, which is appropriate for smooth trends and
    regression tails; tensor products multiply two edge slopes and can explode
    quadratically on a single out-of-range test row.
    """
    if "%X%" in rhs and default_extrapolation == "allow":
        return "clip"
    return default_extrapolation


def _normalize_rhs(formula: str) -> str:
    s = formula.strip()
    if "~" in s:
        _, rhs = s.split("~", 1)
        return rhs.strip()
    return s


def _split_top_level_terms(rhs: str) -> list[str]:
    terms: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in rhs:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "+" and depth == 0:
            t = "".join(buf).strip()
            if t:
                terms.append(t)
            buf = []
        else:
            buf.append(ch)
    t = "".join(buf).strip()
    if t:
        terms.append(t)
    return terms


# ---------------------------------------------------------------------------
# Transforms a fitted model replays on new data
# ---------------------------------------------------------------------------
# A model keeps its `transform` and pickles it with everything else, so each
# one is a module-level class rather than a closure: pickle stores a closure
# by name and cannot find a function defined inside `autofit`.

_MISSING_LEVEL = "__MISSING__"


@dataclass(frozen=True, eq=False)
class _SanitizeColumns:
    """Rename raw columns to their sanitized names and parse a string time
    column to days, so a raw frame can be passed to `predict`."""

    col_map: dict[str, str]
    needs_rename: bool
    time_col: str | None

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        out = frame
        if self.needs_rename:
            present = {k: v for k, v in self.col_map.items() if k in out.columns}
            if present:
                out = out.rename(present)
        tc = self.time_col
        if tc is not None and tc in out.columns and out[tc].dtype in (
            pl.Utf8,
            pl.String,
            pl.Categorical,
            pl.Enum,
        ):
            t_arr, parsed_str = _parse_time_series(out[tc])
            if parsed_str:
                t_num = t_arr.astype("datetime64[s]").astype(np.float64) / 86400.0
                out = out.with_columns(pl.Series(tc, t_num))
        return out


@dataclass(frozen=True, eq=False)
class _RecodeBinaryTarget:
    """Recode a two-level target to 0/1, leaving a frame without it alone.

    `kind` is "string" (1 where the value equals `positive`), "boolean"
    (True is 1) or "number" (1 where the value equals `positive`)."""

    target: str
    kind: str
    positive: Any

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        t = self.target
        if t not in frame.columns:
            return frame
        if self.kind == "string":
            expr = pl.col(t).cast(pl.Utf8) == self.positive
        elif self.kind == "number":
            expr = pl.col(t).cast(pl.Float64) == self.positive
        else:
            expr = pl.col(t)
        return frame.with_columns(expr.cast(pl.Int64).alias(t))


@dataclass(frozen=True, eq=False)
class _RecodeOrderedTarget:
    """Recode an ordered target to its level numbers 1..K, leaving a frame
    without it alone. A value that is not a level becomes null."""

    target: str
    levels: tuple[Any, ...]

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        if self.target not in frame.columns:
            return frame
        code = {level: k for k, level in enumerate(self.levels, 1)}
        codes = [code.get(v) for v in frame[self.target].to_list()]
        return frame.with_columns(pl.Series(self.target, codes, dtype=pl.Int64))


@dataclass(frozen=True, eq=False)
class _Then:
    """Apply `pre` (if any), then `then`."""

    pre: Callable[[pl.DataFrame], pl.DataFrame] | None
    then: Callable[[pl.DataFrame], pl.DataFrame]

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        out = self.pre(frame) if self.pre is not None else frame
        return self.then(out)


@dataclass(frozen=True, eq=False)
class _ParseTimeColumn:
    """Apply `pre` (if any), then parse a string `time_col` to days."""

    pre: Callable[[pl.DataFrame], pl.DataFrame] | None
    time_col: str

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        out = self.pre(frame) if self.pre is not None else frame
        tc = self.time_col
        if tc in out.columns and out[tc].dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
            t_arr, _ = _parse_time_series(out[tc])
            t_num = t_arr.astype("datetime64[s]").astype(np.float64) / 86400.0
            out = out.with_columns(pl.Series(tc, t_num))
        return out


def _as_levels(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Cast `columns` to strings, with a missing value as its own level."""
    exprs = [pl.col(c).cast(pl.Utf8).fill_null(_MISSING_LEVEL) for c in columns if c in frame.columns]
    return frame.with_columns(exprs) if exprs else frame


@dataclass(frozen=True, eq=False)
class _ThenAsLevels:
    """Apply `pre`, then cast `columns` to string levels."""

    pre: Callable[[pl.DataFrame], pl.DataFrame] | None
    columns: tuple[str, ...]

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        out = self.pre(frame) if self.pre is not None else frame
        return _as_levels(out, self.columns)


@dataclass(frozen=True)
class _RecordedSpec:
    """The contents of a Kumo ``DgpSpec`` in plain Python, as kept in a saved model.

    The compiled ``DgpSpec`` cannot be pickled. A model loaded from a file
    predicts from this record, so ``onceover_kumo`` need not be installed.
    """

    target: str | None
    fidelity: dict[str, Any]
    record: dict[str, Any]

    @classmethod
    def of(cls, spec):
        """`spec` as a record; None, a record or an object without one unchanged."""
        if spec is None or isinstance(spec, cls) or not hasattr(spec, "to_dict"):
            return spec
        return cls(getattr(spec, "target", None), dict(getattr(spec, "fidelity", {}) or {}),
                   dict(spec.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return dict(self.record)

    def apply_transforms(self, frame: pl.DataFrame, include_indices: bool = True) -> pl.DataFrame:
        """`frame` with the ``log_``, label-pair and index columns that
        ``DgpSpec.apply_transforms`` adds."""
        def log(values):
            return values.fill_nan(1e-9).clip(lower_bound=1e-9).log()

        added = [log(pl.col(f["feature"]).cast(pl.Float64)).alias(f"log_{f['feature']}")
                 for f in self.record.get("features", ())
                 if f["transform"] == "log" and f["feature"] in frame.columns]
        for pair in self.record.get("interactions", ()):
            names = (pair["var1"], pair["var2"])
            if pair["kind"] == "cat_cat" and all(c in frame.columns for c in names):
                added.append(pl.concat_str(
                    [pl.col(c).cast(pl.String).fill_null("(missing)") for c in names],
                    separator=":").alias("_x_".join(names)))
        for index in self.record.get("indices", ()) if include_indices else ():
            parts = index["components"]
            if any(c["feature"] not in frame.columns for c in parts):
                continue
            total = pl.lit(0.0)
            for c in parts:
                raw = pl.col(c["feature"]).cast(pl.Float64)
                raw = pl.when(raw.is_finite()).then(raw).otherwise(pl.lit(float(c["center"])))
                value = log(raw) if c["scale_mode"] == "log" else raw
                total = total + c["weight"] * (value - c["center"]) / max(c["scale"], 1e-9)
            added.append(total.alias(index["name"]))
        return frame.with_columns(added) if added else frame


@dataclass(frozen=True, eq=False)
class _SpecTransform:
    """Apply `pre`, the specification's own transforms, then cast the group
    columns to string levels."""

    pre: Callable[[pl.DataFrame], pl.DataFrame] | None
    spec: Any
    groups: tuple[str, ...]

    def __call__(self, frame: pl.DataFrame) -> pl.DataFrame:
        out = self.pre(frame) if self.pre is not None else frame
        out = self.spec.apply_transforms(out, include_indices=True)
        return _as_levels(out, self.groups)

    def __reduce__(self):
        return type(self), (self.pre, _RecordedSpec.of(self.spec), self.groups)


# ---------------------------------------------------------------------------
# Stage records, family-selection evidence & immutable StagedBoostModel
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FamilySelectionEvidence:
    """Audit record of automatic family selection inside :func:`autofit`."""

    chosen: str
    candidates: tuple[str, ...]
    n_scored: int
    dispersion: float = float("nan")
    spread_tracks_mean: float = float("nan")
    metric_name: str = ""
    chosen_score: float = float("nan")
    baseline_score: float = float("nan")
    sentence: str = ""
    #: What the chosen family cannot represent about this response, and the
    #: family to fit instead. ``autofit`` warns with it. Empty when nothing
    #: was detected.
    limitation: str = ""


@dataclass(frozen=True)
class StageSpec:
    """Declarative specification of one boosting stage."""

    name: str
    rhs: str
    mstop: int | None = None
    start_mstop: int = 200
    max_mstop: int = 2000
    nu: float = 0.1
    gate: str | float | None = "cv"
    env: dict[str, Any] | None = None
    #: An optional stage that fails while fitting is recorded with status
    #: "failed" instead of raising; see `StagedBoostModel.boost`.
    optional: bool = False


#: Errors from fitting a stage's models that an optional stage records as a
#: failed stage: the engine and the linear algebra report a design they cannot
#: fit (collinear columns, too few distinct values, a non-finite step) with
#: these. Any other exception is a defect or a caller error and is raised.
_RECOVERABLE_STAGE_ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class FittedStage:
    """Immutable record of one completed boosting stage."""

    spec: StageSpec
    #: "kept"; "skipped" when the CV gate rejected it; "failed" when an
    #: optional stage could not be fitted (``note`` gives the error).
    status: str
    mstop: int
    cv_risk: float
    prev_cv_risk: float
    delta_cv_pct: float
    seconds: float
    model: Any | None = None
    equidistant_fallback: bool = False
    note: str = ""
    fold_models: tuple[Any, ...] = field(default=(), repr=False, compare=False)



class _StageBudget:
    """``autofit``'s cooperative time budget and progress reporting.

    The budget is checked between stages, never inside one: a stage that has
    started runs to completion, and the main stage and the family-selection
    probes always run, as ``discover`` always fits its final model. An
    optional stage (pairs, surface, tree) that would start after the budget
    is spent is recorded as ``"skipped"`` with the budget in its note, the
    model returned so far is the partial result, and a ``RuntimeWarning``
    names what was skipped. Without this, a wide table could spend many
    minutes in optional stages with no progress, no partial result and no
    disclosure of which stage was consuming the time.

    ``progress`` is a callable receiving one dict per event:
    ``{"stage": name, "status": "started" | "kept" | "skipped" | "failed",
    "elapsed_seconds": float, "budget_seconds": float | None}``, with
    ``seconds`` and ``cv_risk`` on a finished stage and ``note`` on a
    skipped one. A ``"setup"`` event carries ``n`` and ``p``.
    """

    def __init__(self, budget_seconds=None, progress=None):
        if budget_seconds is not None:
            if not isinstance(budget_seconds, (int, float)) or budget_seconds < 0:
                raise ValueError(
                    "budget_seconds must be zero or positive; pass None for "
                    f"no budget, got {budget_seconds!r}")
            budget_seconds = float(budget_seconds)
        if progress is not None and not callable(progress):
            raise ValueError(
                "progress must be a callable receiving one event dict, or "
                f"None, got {type(progress).__name__}")
        self.budget_seconds = budget_seconds
        self.progress = progress
        self.started = _time.perf_counter()
        self.skipped: list[str] = []
        self.phase_seconds: dict[str, float] = {}
        self._phase_started: dict[str, float] = {}

    @property
    def active(self) -> bool:
        return self.budget_seconds is not None or self.progress is not None

    def elapsed(self) -> float:
        return _time.perf_counter() - self.started

    def expired(self) -> bool:
        return (self.budget_seconds is not None
                and self.elapsed() >= self.budget_seconds)

    def event(self, stage: str, status: str, **fields) -> None:
        # Phase timing is recorded whether or not anyone is listening:
        # the summary must account for the whole call, surrogate discovery
        # included, not only the stages.
        if status == "started" and stage in (
                "setup", "family_selection", "surrogate_discovery"):
            self._phase_started[stage] = self.elapsed()
        elif stage == "screening" and status == "finished":
            start = self._phase_started.pop("setup", 0.0)
            self.phase_seconds["screening"] = round(self.elapsed() - start, 3)
        elif status in ("finished", "kept") and stage in self._phase_started:
            start = self._phase_started.pop(stage)
            self.phase_seconds[stage] = round(self.elapsed() - start, 3)
        if self.progress is not None:
            self.progress({"stage": stage, "status": status,
                           "elapsed_seconds": round(self.elapsed(), 3),
                           "budget_seconds": self.budget_seconds, **fields})

    def boost(self, model, rhs, *, name, optional=False, **kwargs):
        """``model.boost(rhs, name=name, ...)``, or a recorded skip when the
        budget is already spent and the stage is optional."""
        if optional and self.expired():
            note = (f"skipped: budget_seconds={self.budget_seconds:g} spent "
                    f"({self.elapsed():.1f} s elapsed) before this stage started")
            self.skipped.append(name)
            self.event(name, "skipped", note=note)
            spec = StageSpec(name=name, rhs=_normalize_rhs(rhs),
                             max_mstop=kwargs.get("max_mstop", 2000),
                             nu=kwargs.get("nu", 0.1),
                             gate=kwargs.get("gate", "cv"),
                             env=kwargs.get("env"), optional=True)
            skipped = FittedStage(spec=spec, status="skipped", mstop=0,
                                  cv_risk=model.cv_risk,
                                  prev_cv_risk=model.cv_risk,
                                  delta_cv_pct=0.0, seconds=0.0, model=None,
                                  note=note)
            return model._with_stage(skipped, model._eta_full, model._fold_eta)
        self.event(name, "started")
        grown = model.boost(rhs, name=name, optional=optional, **kwargs)
        stage = grown.stages[-1]
        self.phase_seconds[name] = round(stage.seconds, 3)
        self.event(name, stage.status, seconds=stage.seconds,
                   cv_risk=stage.cv_risk, mstop=stage.mstop)
        return grown

    def finish(self, model):
        """Record the budget outcome on ``model`` and warn about skips.""" 
        total = self.elapsed()
        accounted = sum(self.phase_seconds.values())
        model.phase_seconds = {
            **self.phase_seconds,
            "other": round(max(total - accounted, 0.0), 3),
            "total": round(total, 3),
        }
        if self.skipped:
            names = ", ".join(self.skipped)
            model.budget_note = (
                f"budget_seconds={self.budget_seconds:g} spent after "
                f"{self.elapsed():.1f} s; optional stage(s) skipped: {names}. "
                f"The returned model is the partial result fitted within "
                f"the budget; raise budget_seconds to search further.")
            warnings.warn(f"autofit: {model.budget_note}",
                          RuntimeWarning, stacklevel=3)
        self.event("autofit", "finished",
                   skipped_stages=list(self.skipped))
        return model


class _ArrayCall:
    """A bound method that returns an array and says so when it is used as one.

    ``np.asarray`` turns an ordinary bound method into a 0-dimensional object
    array, so ``np.asarray(fit.oof_predictions)`` fails only later, at the
    first index.
    """

    def __init__(self, function, instance):
        self.__self__ = instance
        self.__func__ = function
        functools.update_wrapper(self, function)

    def __call__(self, *args, **kwargs):
        return self.__func__(self.__self__, *args, **kwargs)

    def __reduce__(self):
        return getattr, (self.__self__, self.__name__)

    def _refuse(self, *_args, **_kwargs):
        raise TypeError(f"{self.__name__} is a method; call it: {self.__name__}()")

    __array__ = __getitem__ = __len__ = __iter__ = _refuse


class _array_method:
    """Decorator for a method that callers tend to read as an array attribute."""

    def __init__(self, function):
        self._function = function
        functools.update_wrapper(self, function)

    def __get__(self, instance, owner=None):
        return self._function if instance is None else _ArrayCall(self._function, instance)


class StagedBoostModel:
    """Immutable multi-stage boosted model with exact fold-local OOF CV.

    Every :meth:`boost` call returns a new :class:`StagedBoostModel` leaving the
    receiver unchanged, so branching and notebook re-runs are safe.
    """

    #: Why ``autofit`` did not use Kumo when ``surrogate`` asked for it or
    #: allowed it, or None.
    surrogate_note: str | None = None
    #: What ``autofit`` chose from the rows its CV risk is computed on, besides
    #: the stopping iterations and gates every staged fit chooses there: the
    #: family, the later stage formulas, the Kumo specification. Empty for a
    #: ``staged()`` chain, whose formulas the caller wrote, and after
    #: ``refit``, which keeps the formulas fixed. A ``DgpSpec`` passed as
    #: ``surrogate=`` is not listed, because autofit cannot tell which rows it
    #: was fitted on.
    selection_choices: tuple[str, ...] = ()
    search_constraints: dict[str, Any] | None = None
    #: Residual-shape diagnostic when ``autofit(family="auto")`` kept a
    #: Gaussian family on strongly skewed or heteroscedastic out-of-fold
    #: residuals, or None. The family probe keys on the response's support;
    #: this note is where shape is reported.
    shape_note: str | None = None
    #: Set by `autofit` when the target is computable from predictor columns.
    leakage_note: str | None = None
    #: Set by `autofit` with ``groups=`` when a predictor strongly associated
    #: with the target is associated with it to a different degree in
    #: different groups, so that held-out groups do not show how it will
    #: behave in a new one.
    stability_note: str | None = None
    #: Interaction pairs and main effects the interaction radar added to a
    #: surrogate specification that named neither column (``from_spec``):
    #: ``("pair", left, right)`` and ``("main", column, "")`` entries.
    spec_rescue: tuple[tuple[str, str, str], ...] = ()
    #: What ``autofit(budget_seconds=...)`` skipped to stay within its
    #: budget, or None. The skipped stages are also in ``stages`` with
    #: status ``"skipped"`` and the budget in their note.
    budget_note: str | None = None
    #: Wall seconds by phase of the ``autofit`` call that fitted this model
    #: (setup/screening, family selection, surrogate discovery, each stage,
    #: and the total), so the summary's times account for the call instead
    #: of only the stages. Empty for a hand-built ``staged()`` chain.
    phase_seconds: dict[str, float] = {}

    def __init__(
        self,
        *,
        target: str,
        family: Any,
        folds: int,
        seed: int,
        na_action: str,
        extrapolation: str,
        unseen_levels: str,
        null_offset: float,
        null_cv_risk: float,
        stages: tuple[FittedStage, ...],
        transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
        positive_label: str | None = None,
        surrogate_used: str | None = None,
        surrogate_spec: Any = None,
        groups: tuple[str, ...] = (),
        time: str | None = None,
        fold_scheme: FoldScheme | None = None,
        fold_label: str | None = None,
        family_evidence: FamilySelectionEvidence | None = None,
        retain_fold_models: bool = False,
        copula_warp: Any | None = None,
        copula: bool = False,
        folds_supplied: bool = False,
        weighted: bool | None = None,
        _raw_data: pl.DataFrame | None = None,
        _data: pl.DataFrame | None = None,
        _y: np.ndarray | None = None,
        _y_raw: np.ndarray | None = None,
        _fold_y: np.ndarray | None = None,
        _fold_warps: tuple[Any, ...] | None = None,
        _weights: np.ndarray | None = None,
        _fold_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
        _eta_full: np.ndarray | None = None,
        _fold_eta: np.ndarray | None = None,
        _fold_null_offsets: np.ndarray | None = None,
        levels: tuple[Any, ...] | None = None,
        _null_thresholds: np.ndarray | None = None,
        _fold_thresholds: np.ndarray | None = None,
        _frozen: bool = False,
    ) -> None:
        self.target = target
        self.family = family
        self.folds = folds
        self.seed = seed
        self.na_action = na_action
        self.extrapolation = extrapolation
        self.unseen_levels = unseen_levels
        self.null_offset = float(null_offset)
        self.null_cv_risk = float(null_cv_risk)
        self.stages: tuple[FittedStage, ...] = stages
        self.transform = transform
        self.positive_label = positive_label
        self.surrogate_used = surrogate_used
        self.surrogate_spec = surrogate_spec
        self.groups: tuple[str, ...] = tuple(groups)
        self.time: str | None = time
        self.fold_scheme: FoldScheme | None = fold_scheme
        self.fold_label: str = fold_label or f"{folds}-fold"
        self.family_evidence: FamilySelectionEvidence | None = family_evidence
        self.retain_fold_models: bool = bool(retain_fold_models)
        self.copula_warp: Any | None = copula_warp
        # The recipe: refit and drop fit a fresh warp on their own training rows.
        self.copula: bool = bool(copula) or copula_warp is not None
        # A supplied FoldScheme is tied to the rows it was built for; refit
        # needs a replacement. Generated folds (k-fold, groups=, time=) are
        # rebuilt from the new rows.
        self.folds_supplied: bool = bool(folds_supplied)
        # Kept through freeze(), which drops the weights themselves.
        self.weighted: bool = bool(weighted) if weighted is not None else _weights is not None

        self._raw_data = _raw_data
        self._data = _data
        # With a copula warp, ``_y`` is the latent target under the warp fitted on
        # all rows, ``_y_raw`` the observed target, and ``_fold_y[k]`` the latent
        # target under the warp fitted on fold k's training rows only.
        self._y = _y
        self._y_raw = _y_raw
        self._fold_y = _fold_y
        self._fold_warps = _fold_warps
        self._weights = _weights
        self._fold_splits = _fold_splits
        self._eta_full = _eta_full
        self._fold_eta = _fold_eta
        self._fold_null_offsets = _fold_null_offsets
        #: The categories of an ordered target (``PropOdds``), lowest first;
        #: None for every other family. ``_y`` holds their numbers 1..K.
        self.levels: tuple[Any, ...] | None = levels
        self._null_thresholds = _null_thresholds
        # One row of thresholds per fold, from its latest kept stage.
        self._fold_thresholds = _fold_thresholds
        self._frozen = _frozen

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models pickled by 0.3.0 predate the copula recipe and per-fold targets.
        state.setdefault("copula", state.get("copula_warp") is not None)
        state.setdefault("folds_supplied", False)
        state.setdefault("weighted", state.get("_weights") is not None)
        state.setdefault("_y_raw", None)
        state.setdefault("_fold_y", None)
        state.setdefault("_fold_warps", None)
        for name in ("levels", "_null_thresholds", "_fold_thresholds"):
            state.setdefault(name, None)
        self.__dict__.update(state)

    @property
    def stage_names(self) -> list[str]:
        return [s.spec.name for s in self.stages]

    @property
    def active_stages(self) -> list[FittedStage]:
        return [s for s in self.stages if s.status == "kept"]

    @property
    def cv_risk(self) -> float:
        for s in reversed(self.stages):
            if s.status == "kept":
                return s.cv_risk
        return self.null_cv_risk

    @property
    def cv_risk_note(self) -> str | None:
        """What the rows behind ``cv_risk`` also chose, or None.

        Every stage's CV risk is computed on the same held-out fold rows
        that chose its stopping iteration and its gate decision, and in
        ``autofit`` also the choices in ``selection_choices``. Each such
        choice favours what scores well on those rows, so ``cv_risk``,
        ``oof_predictions()`` and ``residuals(oof=True)`` are optimistic and
        are selection diagnostics: they must not be compared against honest
        cross-validation or used to weight an ensemble. For an honest
        estimate, rerun the whole fitting procedure inside each outer fold
        (nested cross-validation) or score an untouched holdout.
        """
        choices = []
        if any(s.spec.mstop is None and s.status != "failed" for s in self.stages):
            choices.append("the stopping iterations")
        if any(s.spec.gate is not None and s.status != "failed" for s in self.stages):
            choices.append("which stages to keep")
        choices += list(self.selection_choices)
        if not choices:
            return None
        listed = choices[0] if len(choices) == 1 else ", ".join(choices[:-1]) + " and " + choices[-1]
        return (
            f"CV risk is a selection diagnostic, conditional on {listed} chosen using "
            f"all labels, so it is optimistic as an estimate of predictive performance. "
            f"Do not compare it against honest cross-validation or use it to weight an "
            f"ensemble. Use nested cross-validation (rerun the whole fitting procedure "
            f"inside each outer fold) or an untouched holdout for an honest estimate."
        )

    def _carry_notes(self, m: StagedBoostModel) -> StagedBoostModel:
        """Copy the notes that describe these rows to a model fitted on them."""
        m.surrogate_note = self.surrogate_note
        m.selection_choices = self.selection_choices
        m.search_constraints = self.search_constraints
        m.shape_note = self.shape_note
        m.leakage_note = self.leakage_note
        m.stability_note = self.stability_note
        m.spec_rescue = self.spec_rescue
        m.budget_note = self.budget_note
        m.phase_seconds = dict(self.phase_seconds)
        return m

    @property
    def recipe(self) -> list[StageSpec]:
        """Pure declarative stage specs reusable across datasets or CV splits."""
        return [s.spec for s in self.stages]

    def refit_recipe(self):
        """Export the fitted stages, preprocessing, weights and fold design.

        Call ``recipe.build(data=train)`` with the original rows in order.
        The stage formulas and their fitted step counts are editable.
        """
        from dataclasses import replace

        from mboostrs._refit import RefitSpec

        if self._raw_data is None:
            raise ValueError("Export a refit recipe before freezing or slicing the model.")
        specs = tuple(replace(s.spec, mstop=s.mstop, gate=None) for s in self.active_stages)
        arguments = dict(target=self.target, family=self.family, seed=self.seed,
                         folds=self.fold_scheme if self.folds_supplied else self.folds,
                         groups=self.groups or None, time=self.time, weights=self._weights,
                         na_action=self.na_action, extrapolation=self.extrapolation,
                         unseen_levels=self.unseen_levels, transform=self.transform,
                         copula=self.copula, retain_fold_models=self.retain_fold_models)
        return RefitSpec("staged", specs, None, arguments,
                         metadata={"positive_label": self.positive_label, "levels": self.levels,
                                   "constraints": self.search_constraints,
                                   "surrogate": self.surrogate_used})

    def __len__(self) -> int:
        return len(self.stages)

    def __getitem__(self, key: int | str | slice) -> Any:
        """Index by stage name/int for the stage's ``GAMBoostModel``, or slice ``m[:k]``."""
        if isinstance(key, slice):
            if key.step not in (None, 1) or key.start not in (None, 0):
                raise ValueError("StagedBoostModel slicing supports prefixes like m[:k] only.")
            stop = len(self.stages) if key.stop is None else key.stop
            return self._rebuild_prefix(self.stages[:stop])
        if isinstance(key, str):
            for s in self.stages:
                if s.spec.name == key:
                    return s.model
            raise KeyError(f"No stage named {key!r}; available: {self.stage_names}")
        if isinstance(key, int):
            return self.stages[key].model
        raise TypeError(f"Unsupported index type: {type(key).__name__}")

    def drop(self, name: str) -> StagedBoostModel:
        """Return a model with the named stage removed."""
        names = self.stage_names
        if name not in names:
            raise KeyError(f"No stage named {name!r}; available: {names}")
        idx = names.index(name)
        if idx == len(names) - 1:
            return self[:idx]
        if self._frozen or self._raw_data is None:
            raise RuntimeError(
                "Cannot drop an interior stage on a frozen model; slice a prefix m[:k] instead."
            )
        # Refit remaining stages cleanly starting from a fresh prefix on raw data
        m = staged(
            self._raw_data,
            self.target,
            family=self.family,
            folds=self.fold_scheme if self.fold_scheme is not None else self.folds,
            groups=self.groups or None,
            time=self.time,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            weights=self._weights,
            transform=self.transform,
            retain_fold_models=self.retain_fold_models,
            copula=self.copula,
        )
        m.positive_label = self.positive_label
        m.levels = self.levels
        m.surrogate_used = self.surrogate_used
        m.surrogate_spec = self.surrogate_spec
        m.family_evidence = self.family_evidence
        # The same rows: what they chose still describes this chain.
        self._carry_notes(m)
        for s in self.stages[:idx] + self.stages[idx + 1 :]:
            sp = s.spec
            m = m.boost(
                sp.rhs,
                name=sp.name,
                mstop=sp.mstop,
                start_mstop=sp.start_mstop,
                max_mstop=sp.max_mstop,
                nu=sp.nu,
                gate=sp.gate,
                env=sp.env,
                optional=getattr(sp, "optional", False),
            )
        return m

    def _rebuild_prefix(self, prefix_stages: tuple[FittedStage, ...]) -> StagedBoostModel:
        eta_full = None
        if self._data is not None:
            eta_full = np.full(self._data.height, self.null_offset, dtype=np.float64)
            for s in prefix_stages:
                if s.status == "kept" and s.model is not None:
                    eta_full = np.asarray(
                        s.model.predict(
                            self._data,
                            type="link",
                            offset=eta_full,
                            extrapolation=_stage_extrapolation(s.spec.rhs, self.extrapolation),
                            unseen_levels=self.unseen_levels,
                        ),
                        dtype=np.float64,
                    )
        sliced = StagedBoostModel(
            target=self.target,
            family=self.family,
            folds=self.folds,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            null_offset=self.null_offset,
            null_cv_risk=self.null_cv_risk,
            stages=prefix_stages,
            transform=self.transform,
            positive_label=self.positive_label,
            surrogate_used=self.surrogate_used,
            surrogate_spec=self.surrogate_spec,
            groups=self.groups,
            time=self.time,
            fold_scheme=self.fold_scheme,
            fold_label=self.fold_label,
            family_evidence=self.family_evidence,
            retain_fold_models=self.retain_fold_models,
            copula_warp=self.copula_warp,
            copula=self.copula,
            folds_supplied=self.folds_supplied,
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _y_raw=self._y_raw,
            _fold_y=self._fold_y,
            _fold_warps=self._fold_warps,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=None,
            _fold_null_offsets=self._fold_null_offsets,
            levels=self.levels,
            _null_thresholds=self._null_thresholds,
            _frozen=True if len(prefix_stages) < len(self.stages) else self._frozen,
        )
        return self._carry_notes(sliced)

    def freeze(self) -> StagedBoostModel:
        """Return a copy for prediction that leaves out the training response.

        The copy drops the training frame, the response, the weights, the
        out-of-fold predictions and the fold models. Each stage model is
        reduced to what ``mb.save_model(..., scoring_only=True)`` keeps: the
        response leaves its stored columns, and its refit record is removed,
        so ``frozen["main"].continue_to(...)``, ``cvrisk()`` and the other
        refits raise the retention error.
        ``frozen.refit(new_data)`` still works, because it fits the stage
        formulas again on the rows it is given. Predictions on new rows are
        the same as the original model's.

        Row-level training information remains. Each stage model keeps the
        training predictor columns its learners are rebuilt from, its
        observation weights and its in-sample fitted values, and a model
        fitted with ``copula=True`` keeps the sorted distinct training
        response values its warp inverts. A model frozen by mboostrs 0.3.0 or
        earlier also kept the response in every stage model. Treat a frozen
        model as containing training data when deciding where to share it.
        """
        from mboostrs.serialize import _scoring_only_copy

        clean_stages = tuple(
            FittedStage(
                spec=s.spec,
                status=s.status,
                mstop=s.mstop,
                cv_risk=s.cv_risk,
                prev_cv_risk=s.prev_cv_risk,
                delta_cv_pct=s.delta_cv_pct,
                seconds=s.seconds,
                model=None if s.model is None else _scoring_only_copy(s.model),
                equidistant_fallback=s.equidistant_fallback,
                note=s.note,
                fold_models=(),
            )
            for s in self.stages
        )
        frozen = StagedBoostModel(
            target=self.target,
            family=self.family,
            folds=self.folds,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            null_offset=self.null_offset,
            null_cv_risk=self.null_cv_risk,
            stages=clean_stages,
            transform=self.transform,
            positive_label=self.positive_label,
            surrogate_used=self.surrogate_used,
            surrogate_spec=self.surrogate_spec,
            groups=self.groups,
            time=self.time,
            fold_scheme=None,
            fold_label=self.fold_label,
            family_evidence=self.family_evidence,
            retain_fold_models=False,
            copula_warp=self.copula_warp,
            copula=self.copula,
            folds_supplied=self.folds_supplied,
            weighted=self.weighted,
            levels=self.levels,
            _null_thresholds=self._null_thresholds,
            _frozen=True,
        )
        return self._carry_notes(frozen)

    def refit(
        self,
        new_data: Any,
        *,
        weights: np.ndarray | None = _UNSET,
        folds: int | FoldScheme = _UNSET,
    ) -> StagedBoostModel:
        """Replay this model's stage recipe cleanly on a new training dataset.

        Folds built by the model (k-fold, ``groups=``, ``time=``) are rebuilt
        from ``new_data``'s rows and columns. A ``FoldScheme`` supplied at fit
        time and row weights are tied to the original rows, so a model fitted
        with either needs ``folds=`` or ``weights=`` for the new rows; pass
        ``weights=None`` to refit unweighted.
        """
        if folds is _UNSET:
            if self.folds_supplied:
                raise ValueError(
                    f"This model was fitted with a supplied FoldScheme ({self.fold_label!r}), "
                    f"which belongs to its original rows. Pass folds= with a FoldScheme "
                    f"built for new_data, or an int for ordinary k-fold."
                )
            folds = self.folds
        if weights is _UNSET:
            if self.weighted:
                raise ValueError(
                    "This model was fitted with row weights, which belong to its original "
                    "rows. Pass weights= for new_data, or weights=None to refit unweighted."
                )
            weights = None
        return self._refit_stages(new_data, self.recipe, weights=weights, folds=folds)

    def _refit_stages(
        self,
        new_data: Any,
        specs: Sequence[StageSpec],
        *,
        weights: np.ndarray | None,
        folds: int | FoldScheme,
    ) -> StagedBoostModel:
        m = staged(
            new_data,
            self.target,
            family=self.family,
            folds=folds,
            groups=self.groups or None,
            time=self.time,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            weights=weights,
            transform=self.transform,
            retain_fold_models=self.retain_fold_models,
            copula=self.copula,
        )
        m.positive_label = self.positive_label
        m.levels = self.levels
        m.surrogate_used = self.surrogate_used
        m.surrogate_note = self.surrogate_note
        m.surrogate_spec = self.surrogate_spec
        m.family_evidence = self.family_evidence
        for sp in specs:
            m = m.boost(
                sp.rhs,
                name=sp.name,
                mstop=sp.mstop,
                start_mstop=sp.start_mstop,
                max_mstop=sp.max_mstop,
                nu=sp.nu,
                gate=sp.gate,
                env=sp.env,
                optional=getattr(sp, "optional", False),
            )
        return m

    def _fold_frame(self, k: int, tr_idx: np.ndarray) -> pl.DataFrame:
        """Fold ``k``'s training rows, with its own latent target under a copula warp."""
        assert self._data is not None
        frame = self._data[tr_idx.tolist()]
        if self._fold_y is None:
            return frame
        return frame.with_columns(pl.Series(self.target, self._fold_y[k, tr_idx]))

    def boost(
        self,
        formula: str,
        *,
        name: str | None = None,
        mstop: int | None = None,
        start_mstop: int = 200,
        max_mstop: int = 2000,
        nu: float = 0.1,
        gate: str | float | None = "cv",
        env: dict[str, Any] | None = None,
        optional: bool = False,
    ) -> StagedBoostModel:
        """Add one boosting stage on top of the current model's fold-local OOF offsets.

        Returns a new :class:`StagedBoostModel`; the receiver is not mutated.

        With ``optional=True``, a stage whose models cannot be fitted (the
        engine raises ``ValueError``, ``RuntimeError``, an arithmetic or a
        linear-algebra error) is recorded with status ``"failed"`` and the
        error in its note, and the chain continues without it. A stage the CV
        gate rejects is ``"skipped"``. Any other exception is raised, with a
        note naming the stage.
        """
        if (
            self._frozen
            or self._data is None
            or self._y is None
            or self._eta_full is None
            or self._fold_eta is None
            or self._fold_splits is None
        ):
            raise RuntimeError(
                "Cannot call .boost() on a frozen or sliced StagedBoostModel; "
                "call .refit(train) first or branch off an interactive model."
            )

        t0 = _time.perf_counter()
        rhs = _normalize_rhs(formula)
        stage_name = name or f"stage_{len(self.stages) + 1}"
        if stage_name in self.stage_names:
            raise ValueError(f"Duplicate stage name {stage_name!r}; pass a unique name=.")

        if not (gate in ("cv", None, False) or isinstance(gate, (int, float))):
            raise ValueError(f"gate must be 'cv', a float min_gain, or None; got {gate!r}")
        spec = StageSpec(
            name=stage_name,
            rhs=rhs,
            mstop=mstop,
            start_mstop=start_mstop,
            max_mstop=max_mstop,
            nu=nu,
            gate=gate,
            env=dict(env) if env is not None else None,
            optional=bool(optional),
        )
        # The stage is boosted on the earlier stages' fit, so a main term for a
        # factor `by=` term here may sit in an earlier stage: check against
        # those, then fit without the per-formula check in `gamboost`.
        warn_factor_by_without_main(
            rhs, self._data, earlier=" + ".join(s.spec.rhs for s in self.active_stages))
        try:
            with factor_by_heredity_checked_by_caller():
                return self._fit_stage(spec, t0)
        except Exception as exc:
            if optional and isinstance(exc, _RECOVERABLE_STAGE_ERRORS):
                failed = FittedStage(
                    spec=spec,
                    status="failed",
                    mstop=0,
                    cv_risk=self.cv_risk,
                    prev_cv_risk=self.cv_risk,
                    delta_cv_pct=0.0,
                    seconds=round(_time.perf_counter() - t0, 2),
                    model=None,
                    note=f"failed: {type(exc).__name__}: {exc}",
                )
                return self._with_stage(failed, self._eta_full, self._fold_eta)
            exc.add_note(f"raised while fitting stage {stage_name!r} ({rhs})")
            raise

    def _fit_stage(self, spec: StageSpec, t0: float) -> StagedBoostModel:
        """Fit one stage's fold and full models; `boost` records the outcome."""
        rhs, mstop, start_mstop, max_mstop = spec.rhs, spec.mstop, spec.start_mstop, spec.max_mstop
        nu, gate, env = spec.nu, spec.gate, spec.env
        data = self._data
        # Each fold scores against its own target (copula: warp fitted on its rows).
        y = self._fold_y if self._fold_y is not None else self._y
        weights = self._weights
        splits = self._fold_splits
        fold_eta = self._fold_eta
        eta_full = self._eta_full
        assert data is not None and y is not None and splits is not None
        assert fold_eta is not None and eta_full is not None

        st_extrap = _stage_extrapolation(rhs, self.extrapolation)

        full_formula = f"{self.target} ~ {rhs}"
        attempts = [full_formula]
        if "knot_placement='quantile'" in full_formula:
            attempts.append(full_formula.replace(", knot_placement='quantile'", ""))

        if mstop is not None:
            chosen_m = max(1, int(mstop))
            eq_fb = False
            used_formula = attempts[0]
            full_model = None
            for idx, form in enumerate(attempts):
                try:
                    full_model = gamboost(
                        form,
                        data,
                        family=self.family,
                        control=boost_control(chosen_m, nu),
                        offset=eta_full,
                        weights=weights,
                        na_action=self.na_action,
                        env=env,
                    )
                    eq_fb = idx > 0
                    used_formula = form
                    break
                except Exception as exc:
                    msg = str(exc).lower()
                    if idx == 0 and ("linearly dependent" in msg or "knot" in msg):
                        continue
                    raise
            assert full_model is not None

            new_fold_eta = fold_eta.copy()
            fixed_models: list[Any] = []
            for k, (tr_idx, _) in enumerate(splits):
                w_tr = None if weights is None else weights[tr_idx]
                mk = gamboost(
                    used_formula,
                    self._fold_frame(k, tr_idx),
                    family=self.family,
                    control=boost_control(chosen_m, nu),
                    offset=fold_eta[k, tr_idx],
                    weights=w_tr,
                    na_action=self.na_action,
                    env=env,
                )
                new_fold_eta[k] = np.asarray(
                    mk.predict(
                        data,
                        type="link",
                        offset=fold_eta[k],
                        extrapolation=st_extrap,
                        unseen_levels=self.unseen_levels,
                    ),
                    dtype=np.float64,
                )
                fixed_models.append(mk)
            prev_cv_risk = _eval_splits_loss(y, fold_eta, splits, self.family, weights,
                                             fixed_models, 0)
            cur_cv_risk = _eval_splits_loss(y, new_fold_eta, splits, self.family, weights,
                                            fixed_models)
            floor = _eval_splits_floor(y, splits, self.family, weights, fixed_models, 0)
            delta_pct = (cur_cv_risk - prev_cv_risk) / max(prev_cv_risk - floor, 1e-12) * 100.0
            new_eta_full = np.asarray(
                full_model.predict(
                    data,
                    type="link",
                    offset=eta_full,
                    extrapolation=st_extrap,
                    unseen_levels=self.unseen_levels,
                ),
                dtype=np.float64,
            )
            fs = FittedStage(
                spec=spec,
                status="kept",
                mstop=chosen_m,
                cv_risk=cur_cv_risk,
                prev_cv_risk=prev_cv_risk,
                delta_cv_pct=delta_pct,
                seconds=round(_time.perf_counter() - t0, 2),
                model=full_model,
                equidistant_fallback=eq_fb,
                note="fixed mstop",
                fold_models=tuple(fixed_models) if self.retain_fold_models else (),
            )
            return self._with_stage(fs, new_eta_full, new_fold_eta,
                                    self._thresholds_of(fixed_models, None))

        # CV-tuned stage with exact fold-local OOF offsets & warm horizon doubling
        min_gain = 0.002
        use_gate = gate is not None and gate is not False
        if isinstance(gate, (int, float)):
            min_gain = float(gate)

        eq_fb = False
        used_formula = attempts[0]
        cur_max = min(max(20, int(start_mstop)), int(max_mstop))
        fold_models: list[Any] = []

        for idx, form in enumerate(attempts):
            try:
                fold_models = []
                for k, (tr_idx, _) in enumerate(splits):
                    w_tr = None if weights is None else weights[tr_idx]
                    mk = gamboost(
                        form,
                        self._fold_frame(k, tr_idx),
                        family=self.family,
                        control=boost_control(cur_max, nu),
                        offset=fold_eta[k, tr_idx],
                        weights=w_tr,
                        na_action=self.na_action,
                        env=env,
                    )
                    fold_models.append(mk)
                eq_fb = idx > 0
                used_formula = form
                break
            except Exception as exc:
                if idx == 0 and ("linearly dependent" in str(exc) or "knot" in str(exc).lower()):
                    continue
                raise

        def score_horizon(models: list[Any], horizon: int) -> tuple[int, float]:
            fast_store = all(
                getattr(mk, "_learners_spec", None) is not None
                and mk._replay_store() is not None
                and not any(isinstance(sp, Buser) for sp in mk._learners_spec)
                for mk in models
            )
            positions = _eval_grid_positions(horizon, fast_store=fast_store)
            y_chunks = [_fold_target(y, k)[va_idx] for k, (_, va_idx) in enumerate(splits)]
            w_chunks = None if weights is None else [weights[va_idx] for _, va_idx in splits]
            eta_chunks: list[np.ndarray] = []
            for k, (_, va_idx) in enumerate(splits):
                va_df = data[va_idx.tolist()]
                off_va = fold_eta[k, va_idx]
                eta_chunks.append(
                    _predict_path_with_offset(
                        models[k],
                        va_df,
                        positions,
                        off_va,
                        extrapolation=st_extrap,
                        unseen_levels=self.unseen_levels,
                    )
                )
            risks = np.array(
                [_held_out_loss(y_chunks, [chunk[i] for chunk in eta_chunks], w_chunks,
                                self.family, models, int(positions[i]))
                 for i in range(len(positions))],
                dtype=np.float64,
            )
            best_pos_idx = int(np.argmin(risks[1:])) + 1
            return int(positions[best_pos_idx]), float(risks[best_pos_idx])

        # The stage's baseline is scored with the same fold models at step 0,
        # so a nuisance parameter is estimated the same way for both sides of
        # the comparison.
        prev_cv_risk = _eval_splits_loss(y, fold_eta, splits, self.family, weights, fold_models, 0)
        # Gains are shares of the held-out deviance left after the previous
        # stages: the loss above its floor at a perfect prediction. A share
        # does not depend on additive constants in the loss or on the units
        # of y; for squared error the floor is 0.
        floor = _eval_splits_floor(y, splits, self.family, weights, fold_models, 0)
        best_m, best_risk = score_horizon(fold_models, cur_max)

        while cur_max < max_mstop and best_m >= int(0.85 * cur_max):
            if best_risk >= prev_cv_risk:
                break
            prev_best_risk = best_risk
            next_max = min(cur_max * 2, int(max_mstop))
            fold_models = [mk.continue_to(next_max) for mk in fold_models]
            cur_max = next_max
            cand_m, cand_risk = score_horizon(fold_models, cur_max)
            rel_imp = (prev_best_risk - cand_risk) / max(prev_best_risk - floor, 1e-12)
            best_m, best_risk = cand_m, cand_risk
            min_double_imp = 1e-3 if cur_max >= 800 else 1e-4
            if rel_imp < min_double_imp:
                break

        rel_gain = (prev_cv_risk - best_risk) / max(prev_cv_risk - floor, 1e-12)
        delta_pct = -rel_gain * 100.0

        if use_gate and rel_gain <= min_gain:
            note = (
                "gated: no CV gain"
                if min_gain == 0.0
                else f"gated: gain {rel_gain*100:.2f}% <= {min_gain*100:.2f}%"
            )
            fs = FittedStage(
                spec=spec,
                status="skipped",
                mstop=0,
                cv_risk=best_risk,
                prev_cv_risk=prev_cv_risk,
                delta_cv_pct=delta_pct,
                seconds=round(_time.perf_counter() - t0, 2),
                model=None,
                equidistant_fallback=eq_fb,
                note=note,
            )
            return self._with_stage(fs, eta_full, fold_eta)

        new_fold_eta = np.empty_like(fold_eta)
        for k in range(len(splits)):
            new_fold_eta[k] = np.asarray(
                fold_models[k].predict(
                    data,
                    type="link",
                    mstop=best_m,
                    offset=fold_eta[k],
                    extrapolation=st_extrap,
                    unseen_levels=self.unseen_levels,
                ),
                dtype=np.float64,
            )

        full_model = gamboost(
            used_formula,
            data,
            family=self.family,
            control=boost_control(best_m, nu),
            offset=eta_full,
            weights=weights,
            na_action=self.na_action,
            env=env,
        )
        new_eta_full = np.asarray(
            full_model.predict(
                data,
                type="link",
                offset=eta_full,
                extrapolation=st_extrap,
                unseen_levels=self.unseen_levels,
            ),
            dtype=np.float64,
        )

        retained_fms = tuple(fold_models) if self.retain_fold_models else ()
        fs = FittedStage(
            spec=spec,
            status="kept",
            mstop=best_m,
            cv_risk=best_risk,
            prev_cv_risk=prev_cv_risk,
            delta_cv_pct=delta_pct,
            seconds=round(_time.perf_counter() - t0, 2),
            model=full_model,
            equidistant_fallback=eq_fb,
            note="equidistant knots" if eq_fb else "",
            fold_models=retained_fms,
        )
        return self._with_stage(fs, new_eta_full, new_fold_eta,
                                self._thresholds_of(fold_models, best_m))

    def _with_stage(
        self,
        stage: FittedStage,
        eta_full: np.ndarray,
        fold_eta: np.ndarray,
        fold_thresholds: np.ndarray | None = None,
    ) -> StagedBoostModel:
        grown = StagedBoostModel(
            target=self.target,
            family=self.family,
            folds=self.folds,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            null_offset=self.null_offset,
            null_cv_risk=self.null_cv_risk,
            stages=self.stages + (stage,),
            transform=self.transform,
            positive_label=self.positive_label,
            surrogate_used=self.surrogate_used,
            surrogate_spec=self.surrogate_spec,
            groups=self.groups,
            time=self.time,
            fold_scheme=self.fold_scheme,
            fold_label=self.fold_label,
            family_evidence=self.family_evidence,
            retain_fold_models=self.retain_fold_models,
            copula_warp=self.copula_warp,
            copula=self.copula,
            folds_supplied=self.folds_supplied,
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _y_raw=self._y_raw,
            _fold_y=self._fold_y,
            _fold_warps=self._fold_warps,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
            _fold_null_offsets=self._fold_null_offsets,
            levels=self.levels,
            _null_thresholds=self._null_thresholds,
            _fold_thresholds=(self._fold_thresholds if fold_thresholds is None
                              else fold_thresholds),
            _frozen=False,
        )
        return self._carry_notes(grown)

    # ----- Inference, decomposition, residuals & summary -----

    def _thresholds_of(self, models: Sequence[Any], position: int | None) -> np.ndarray | None:
        """Each fold model's thresholds at step ``position``; None unless ordered."""
        if self.levels is None:
            return None
        from mboostrs.explore import _fitted_nuisance

        return np.vstack([_fitted_nuisance(mk, position)[1] for mk in models])

    @property
    def thresholds(self) -> np.ndarray | None:
        """The ``K - 1`` thresholds of a ``PropOdds`` model on the link scale, or None.

        ``P(target <= level k) = 1 / (1 + exp(eta - thresholds[k]))``. They
        belong to the last kept stage, and so to the full predictor ``eta``.
        """
        if self.levels is None:
            return None
        for s in reversed(self.stages):
            if s.status == "kept" and s.model is not None:
                return np.asarray(s.model.nuisance(), dtype=np.float64).ravel()
        return self._null_thresholds

    def _response(self, eta: np.ndarray) -> np.ndarray:
        """The mean response at link-scale predictions of the full-data fit."""
        if self.copula_warp is not None:
            return np.asarray(self.copula_warp.inverse(eta), dtype=np.float64)
        if self.levels is not None:
            thresholds = self.thresholds
            assert thresholds is not None
            return _ordered_probabilities(eta, thresholds) @ _level_scores(self.levels)
        return np.asarray(_gm._inverse_link(eta, self.family), dtype=np.float64)

    def _on_level_scale(self, codes: np.ndarray) -> np.ndarray:
        """Level numbers 1..K of an ordered target as the levels' own values."""
        if self.levels is None:
            return codes
        out = np.full(codes.shape, np.nan)
        fin = np.isfinite(codes)
        out[fin] = _level_scores(self.levels)[codes[fin].astype(np.int64) - 1]
        return out

    def _prepare_newdata(self, newdata: Any) -> pl.DataFrame:
        df = _to_polars(newdata)
        if self.transform is not None:
            df = self.transform(df)
        return _prepare_clean_frame(df, self.target if self.target in df.columns else None)

    @collecting_missingness()
    def decompose(self, newdata: Any) -> pl.DataFrame:
        """Per-row link contribution of intercept and each stage, plus total eta & response."""
        df = self._prepare_newdata(newdata)
        n = df.height
        zeros = np.zeros(n, dtype=np.float64)
        cols: dict[str, np.ndarray] = {
            "intercept": np.full(n, self.null_offset, dtype=np.float64)
        }
        eta = cols["intercept"].copy()

        for s in self.stages:
            if s.status == "kept" and s.model is not None:
                delta = np.asarray(
                    s.model.predict(
                        df,
                        type="link",
                        offset=zeros,
                        extrapolation=_stage_extrapolation(s.spec.rhs, self.extrapolation),
                        unseen_levels=self.unseen_levels,
                    ),
                    dtype=np.float64,
                )
            else:
                delta = zeros.copy()
            cols[s.spec.name] = delta
            eta = eta + delta

        cols["eta"] = eta
        cols["prediction"] = self._response(eta)
        return pl.DataFrame(cols)

    def predict(self, newdata: Any, *, type: str = "response") -> np.ndarray:
        """Predict on ``newdata`` (automatically replaying ``transform=`` if attached).

        A Gaussian model's response-scale predictions are compared with the
        range of the training response. One
        :class:`~mboostrs._extrapolation.ExtrapolationWarning` gives the number
        of rows beyond it by more than 5% of its width and the largest
        excess. The predictions are returned unchanged.

        For an ordered target (``PropOdds``), ``type="probability"`` returns an
        ``(n, K)`` matrix with one column per entry of ``levels``, and
        ``"response"`` the mean level when the levels are numbers.
        """
        if type == "probability":
            thresholds = self.thresholds
            if thresholds is None:
                raise ValueError("type='probability' needs an ordered target (family=PropOdds(...))")
            return _ordered_probabilities(self.decompose(newdata)["eta"].to_numpy(), thresholds)
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response', 'link' or 'probability', got {type!r}")
        if type == "response":
            self._require_numeric_levels()
        dec = self.decompose(newdata)
        out = dec["prediction" if type == "response" else "eta"].to_numpy()
        if type == "response":
            self._warn_outside_response_range(out)
        return out

    def _require_numeric_levels(self) -> None:
        if self.levels is not None and any(isinstance(v, (str, bool)) for v in self.levels):
            raise ValueError(
                f"the levels of {self.target!r} are labels, which have no mean; use "
                f"type='probability' for the probability of each level")

    def _warn_outside_response_range(self, predicted: np.ndarray) -> None:
        """Warn when a Gaussian prediction leaves the training response's range.

        The stages are checked one covariate at a time, and a sum of terms can
        leave the range at a row where no covariate leaves its own.
        """
        observed = self._y_raw if self._y_raw is not None else self._y
        if self.family.__class__.__name__ != "Gaussian" or observed is None:
            return
        low, high = float(np.nanmin(observed)), float(np.nanmax(observed))
        margin = 0.05 * (high - low)
        excess = np.maximum(low - predicted, predicted - high)
        outside = excess > margin
        if not outside.any():
            return
        from mboostrs._extrapolation import ExtrapolationWarning

        row = int(np.nanargmax(excess))
        warnings.warn(
            f"{int(outside.sum())} of {predicted.size} predictions lie outside the range of "
            f"the training response, [{low:.4g}, {high:.4g}], by more than 5% of its width; "
            f"the farthest is {predicted[row]:.4g} at row {row}. They are returned as "
            "computed. If the response cannot leave that range, clip them with np.clip.",
            ExtrapolationWarning, stacklevel=3)

    def predict_uncertainty(
        self,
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
        """Separate epistemic (reducible) and aleatoric (irreducible) predictive uncertainty.

        Returns a frame with ``mean``, ``std``, ``epistemic``, ``aleatoric``,
        ``epistemic_share``, ``mean_lower``, ``mean_upper``, ``pred_lower``,
        ``pred_upper``, and ``outside_range``, satisfying the exact variance
        identity ``std**2 == epistemic**2 + aleatoric**2``.

        - ``method="reml"`` computes the Bayesian penalized-spline / ``brad``
          GP posterior covariance over active smooth stages.
        - ``method="fold_ensemble"`` (requires ``retain_fold_models=True``)
          computes the jackknife-corrected epistemic variance across the ``K``
          retained fold models, capturing variable-selection and tree-split
          uncertainty when Stage-4 ``btree`` is active.
        - ``method="auto"`` picks ``"fold_ensemble"`` when fold models are
          retained and a tree stage is active, and ``"reml"`` otherwise.
        - ``aleatoric="heteroscedastic"`` (default) lets the noise variance
          depend on the predictors, including ones the mean does not use: a
          smooth gamma model of the squared out-of-fold residuals, kept only
          when it improves the held-out likelihood. Otherwise the variance is
          constant. ``"homoscedastic"`` always uses a constant variance, and
          its intervals are too wide where the noise is small and too narrow
          where it is large.
        - ``conformal=True`` (default) applies locally weighted (studentized)
          OOF conformal calibration to ``pred_lower`` / ``pred_upper``.
        - ``decompose_epistemic=True`` appends per-stage epistemic variance
          columns (``epi_var::stage_<name>``).
        """
        from mboostrs.uncertainty import staged_predict_uncertainty

        return staged_predict_uncertainty(
            self,
            newdata,
            level=level,
            method=method,
            aleatoric=aleatoric,
            corrected=corrected,
            distribution=distribution,
            conformal=conformal,
            decompose_epistemic=decompose_epistemic,
            check_misspecification=check_misspecification,
            output=output,
        )

    def prediction_interval(self, newdata: Any, level: float = 0.9) -> pl.DataFrame:
        """Central ``level`` prediction interval per row, as ``DoubleModel`` gives it.

        Delegates to :meth:`predict_uncertainty` with its conformal
        calibration, so the interval is the staged Gaussian model's
        interval scaled to its out-of-fold coverage. Its width follows the
        noise level, and it is symmetric around the mean: on strongly skewed
        residuals (see ``shape_note``) a distributional fit
        (``autofit(..., family="auto_lss")`` or ``gamboostLSS`` with
        ``JSULSS()``) models the shape.
        Columns are ``index``, ``lower``, ``mean``, ``upper``, ``level``,
        ``lower_prob`` and ``upper_prob``.
        """
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        unc = self.predict_uncertainty(newdata, level=level, output="polars")
        alpha = (1.0 - level) / 2.0
        return pl.DataFrame({
            "index": np.arange(unc.height),
            "lower": unc["pred_lower"].to_numpy(),
            "mean": unc["mean"].to_numpy(),
            "upper": unc["pred_upper"].to_numpy(),
            "level": np.full(unc.height, level),
            "lower_prob": np.full(unc.height, alpha),
            "upper_prob": np.full(unc.height, 1.0 - alpha),
        })

    def predict_cov(
        self,
        newdata: Any,
        *,
        method: str = "auto",
        corrected: bool = True,
        include_aleatoric: bool = False,
        aleatoric: str = "heteroscedastic",
    ) -> np.ndarray:
        """Joint ``(n_new, n_new)`` link/latent predictive covariance matrix."""
        from mboostrs.uncertainty import staged_predict_cov

        return staged_predict_cov(
            self,
            newdata,
            method=method,
            corrected=corrected,
            include_aleatoric=include_aleatoric,
            aleatoric=aleatoric,
        )

    @_array_method
    def oof_predictions(self, *, type: str = "response") -> np.ndarray:
        """Out-of-fold training predictions from the active stage chain.

        For rolling-origin folds (``time=``), rows in the initial training
        window that were never held out carry ``NaN``. The held-out rows also
        chose the stopping iterations and gates (and, in ``autofit``, the
        choices in ``selection_choices``), so these predictions are a
        selection diagnostic; see ``cv_risk_note``.
        """
        if self._fold_eta is None or self._fold_splits is None or self._y is None:
            raise RuntimeError("OOF predictions unavailable on a frozen or sliced model.")
        n = self._y.shape[0]
        if type == "probability" or (type == "response" and self.levels is not None):
            if self.levels is None or self._fold_thresholds is None:
                raise ValueError("type='probability' needs an ordered target (family=PropOdds(...))")
            if type == "response":
                self._require_numeric_levels()
            prob = self._oof_probabilities()
            return prob if type == "probability" else prob @ _level_scores(self.levels)
        oof_eta = _oof_eta_from_splits(self._fold_eta, self._fold_splits, n)
        if type == "link":
            return oof_eta
        if type == "response":
            if self._fold_warps is not None:
                # Each held-out row maps back through its own fold's warp.
                sums = np.zeros(n, dtype=np.float64)
                counts = np.zeros(n, dtype=np.int64)
                for k, (_, va) in enumerate(self._fold_splits):
                    sums[va] += np.asarray(
                        self._fold_warps[k].inverse(self._fold_eta[k, va]), dtype=np.float64
                    )
                    counts[va] += 1
                out = np.full(n, np.nan, dtype=np.float64)
                out[counts > 0] = sums[counts > 0] / counts[counts > 0]
                return out
            out = np.full_like(oof_eta, np.nan)
            fin = np.isfinite(oof_eta)
            if np.any(fin):
                out[fin] = np.asarray(_gm._inverse_link(oof_eta[fin], self.family), dtype=np.float64)
            return out
        raise ValueError(f"type must be 'response', 'link' or 'probability', got {type!r}")

    def _oof_probabilities(self) -> np.ndarray:
        """Held-out level probabilities, each row from its own fold's thresholds."""
        assert self._fold_eta is not None and self._fold_splits is not None
        assert self._fold_thresholds is not None and self._y is not None
        n, n_levels = self._y.shape[0], self._fold_thresholds.shape[1] + 1
        sums, counts = np.zeros((n, n_levels)), np.zeros(n)
        for k, (_, va) in enumerate(self._fold_splits):
            sums[va] += _ordered_probabilities(self._fold_eta[k, va], self._fold_thresholds[k])
            counts[va] += 1
        out = np.full((n, n_levels), np.nan)
        out[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
        return out

    def _oof_link_residuals(self) -> np.ndarray:
        """Held-out link-scale residuals, each against its own fold's target.

        Under a copula warp this is the latent residual in the fold's own warp,
        so no held-out label enters the scale its residual is measured on.
        Rows never held out are NaN.
        """
        if self._fold_eta is None or self._fold_splits is None or self._y is None:
            raise RuntimeError("OOF residuals unavailable on a frozen or sliced model.")
        y = self._fold_y if self._fold_y is not None else self._y
        n = self._y.shape[0]
        sums = np.zeros(n, dtype=np.float64)
        counts = np.zeros(n, dtype=np.int64)
        for k, (_, va) in enumerate(self._fold_splits):
            sums[va] += _fold_target(y, k)[va] - self._fold_eta[k, va]
            counts[va] += 1
        out = np.full(n, np.nan, dtype=np.float64)
        out[counts > 0] = sums[counts > 0] / counts[counts > 0]
        return out

    def residuals(
        self,
        newdata: Any | None = None,
        *,
        type: str = "response",
        oof: bool = False,
    ) -> np.ndarray:
        """Residuals ``y - pred`` on training data (in-sample or OOF) or ``newdata``.

        ``type="response"`` subtracts the prediction from the observed target.
        ``type="link"`` subtracts the linear predictor; under a copula warp it
        is the residual in latent normal space (for out-of-fold rows, the
        latent space of the warp fitted on that fold's training rows). For an
        ordered target the observed value and the mean are on the scale of the
        levels, or of their positions 1..K when the levels are labels.
        """
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response' or 'link', got {type!r}")
        if type == "link" and self.levels is not None:
            raise ValueError("an ordered target has no link-scale residual; use type='response'")
        if newdata is None:
            if self._y is None or self._eta_full is None:
                raise RuntimeError("Training data was dropped by .freeze(); pass newdata= explicitly.")
            if type == "link" and oof:
                return self._oof_link_residuals()
            if type == "link":
                return self._y - self._eta_full
            y = self._on_level_scale(self._y_raw if self._y_raw is not None else self._y)
            if oof and self.levels is not None:
                mu = self._oof_probabilities() @ _level_scores(self.levels)
            elif oof:
                mu = self.oof_predictions(type="response")
            else:
                mu = self._response(self._eta_full)
            eta = self._eta_full
        else:
            df = self._prepare_newdata(newdata)
            y = self._on_level_scale(df[self.target].cast(pl.Float64).to_numpy())
            dec = self.decompose(newdata)
            mu = dec["prediction"].to_numpy()
            eta = dec["eta"].to_numpy()
            if type == "link" and self.copula_warp is not None:
                return np.asarray(self.copula_warp.forward(y), dtype=np.float64) - eta
        if type == "response":
            return y - mu
        return y - eta

    def stage_shares(self, newdata: Any | None = None) -> dict[str, float]:
        """Each stage's share of the sum of the stage-wise link variances."""
        df = self._raw_data if newdata is None else newdata
        if df is None:
            return {s.spec.name: 0.0 for s in self.stages}
        dec = self.decompose(df)
        vars_map = {s.spec.name: float(np.var(dec[s.spec.name].to_numpy())) for s in self.stages}
        total = sum(vars_map.values())
        if total <= 1e-15:
            return {k: 0.0 for k in vars_map}
        return {k: v / total for k, v in vars_map.items()}

    def __getstate__(self) -> dict[str, Any]:
        """The state pickle writes: a Kumo specification is stored as its plain record,
        because the compiled ``DgpSpec`` object cannot be pickled."""
        state = dict(self.__dict__)
        state["surrogate_spec"] = _RecordedSpec.of(state.get("surrogate_spec"))
        return state

    def fidelity(self) -> dict[str, Any]:
        """Kumo's specification fidelity or the staged search's fitted and CV gains."""
        if self.surrogate_spec is not None:
            return {"source": "kumo", **dict(getattr(self.surrogate_spec, "fidelity", {}) or {})}
        additive = self.null_cv_risk
        flexible = {}
        for stage in self.active_stages:
            if stage.spec.name in ("surface", "tree"):
                flexible[stage.spec.name] = stage.prev_cv_risk - stage.cv_risk
            elif stage.spec.name in ("main", "pairs"):
                additive = stage.cv_risk
        return {"source": "staged", "main_and_pairs_cv_risk": additive, "full_cv_risk": self.cv_risk,
                "flexible_stage_cv_gain": flexible, "link_variance_share": self.stage_shares(),
                "cv_note": self.cv_risk_note}

    def summary_frame(self) -> pl.DataFrame:
        shares = self.stage_shares() if self._raw_data is not None else {}
        rows = []
        for idx, s in enumerate(self.stages, 1):
            rows.append(
                {
                    "step": idx,
                    "stage": s.spec.name,
                    "status": s.status,
                    "mstop": s.mstop,
                    "nu": s.spec.nu,
                    "cv_risk": s.cv_risk,
                    "delta_cv_pct": s.delta_cv_pct,
                    "share_pct": round(shares.get(s.spec.name, 0.0) * 100.0, 1),
                    "seconds": s.seconds,
                    "note": s.note,
                }
            )
        return pl.DataFrame(rows)

    def summary(self) -> str:
        fam_name = type(self.family).__name__
        n_str = f", n={self._data.height}" if self._data is not None else ", frozen"
        sur_str = f", surrogate={self.surrogate_used!r}" if self.surrogate_used else ""
        grp_str = f", groups={list(self.groups)}" if self.groups else ""
        time_str = f", time={self.time!r}" if self.time else ""
        header = (
            f"StagedBoostModel(target={self.target!r}, family={fam_name}, "
            f"folds={self.fold_label!r}{n_str}{grp_str}{time_str}{sur_str})"
        )
        lines = [header]
        if self.surrogate_note:
            lines.append(f"Surrogate: {self.surrogate_note}")
        if self.budget_note:
            lines.append(f"Budget: {self.budget_note}")
        if self.phase_seconds:
            phases = ", ".join(
                f"{name} {seconds:.1f}s"
                for name, seconds in self.phase_seconds.items()
                if name != "total")
            lines.append(
                f"Phase seconds: {phases}; total "
                f"{self.phase_seconds.get('total', 0.0):.1f}s")
        lines += [
            f"  0  {'null':14s} {'base':7s} {'0':>5s} {'—':>5s}  {self.null_cv_risk:10.4g} {'—':>8s} {'—':>6s}",
        ]
        shares = self.stage_shares() if self._raw_data is not None else {}
        for idx, s in enumerate(self.stages, 1):
            sh = f"{shares.get(s.spec.name, 0.0) * 100:5.1f}%" if s.status == "kept" else "  0.0%"
            dlt = f"{s.delta_cv_pct:+7.2f}%"
            note = f"  ({s.note})" if s.note else ""
            lines.append(
                f"  {idx}  {s.spec.name:14s} {s.status:7s} {s.mstop:5d} {s.spec.nu:5.2f}  "
                f"{s.cv_risk:10.4g} {dlt:>8s} {sh:>6s}  [{s.seconds:.1f}s]{note}"
            )
        # The label carries the caveat next to the number itself; the
        # ``cv_risk`` attribute keeps its name and value. A fit that selected
        # nothing on these rows (fixed stopping, no gate, caller-written
        # formulas) has no note and keeps the plain label.
        conditional = " (conditional, selection diagnostic)" if self.cv_risk_note else ""
        extra = ""
        if fam_name in ("Gaussian", "GaussReg"):
            extra = f" | CV RMSE{conditional}: {math.sqrt(max(self.cv_risk, 0.0)):.4g}"
        lines.append(
            f"Active stages: {len(self.active_stages)}/{len(self.stages)} | "
            f"Final CV risk{conditional}: {self.cv_risk:.4g}{extra}"
        )
        if self.groups:
            lines.append(
                f"The folds hold out whole groups of {', '.join(self.groups)}, so the CV risk "
                f"is the error on new groups; rows from groups in the training data "
                f"are usually predicted better."
            )
        if self.cv_risk_note:
            lines.append(self.cv_risk_note)
        if self.leakage_note:
            lines.append(f"Leakage: {self.leakage_note}")
        if self.stability_note:
            lines.append(f"Stability across groups: {self.stability_note}")
        if self.shape_note:
            lines.append(f"Residual shape: {self.shape_note}")
        if self.spec_rescue:
            rescued = ", ".join(
                f"{a} x {b}" if kind == "pair" else a for kind, a, b in self.spec_rescue
            )
            lines.append(
                f"Specification rescue: the interaction radar added {rescued}, "
                f"which the surrogate specification did not name in any stage."
            )
        if self.surrogate_spec is not None and self._data is not None:
            from mboostrs.formula import _formula_columns

            used = set(_formula_columns(" + ".join(s.spec.rhs for s in self.active_stages), self._data))
            unused = [c for c in self._data.columns if c != self.target and c not in used]
            if unused:
                shown = ", ".join(unused[:12]) + (f" and {len(unused) - 12} more" if len(unused) > 12 else "")
                lines.append(f"Predictors in no kept stage: {shown}")
        if self.levels is not None:
            lines.append(
                f"Ordered levels, lowest first: {', '.join(map(str, self.levels))}. "
                f"predict(..., type='probability') gives the probability of each."
            )
        if self.family_evidence is not None and self.family_evidence.sentence:
            lines.append(f"Family selection: {self.family_evidence.sentence}")
        return "\n".join(lines)

    def digest(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# Surrogate-spec decomposition (`onceover_kumo.DgpSpec` duck-typed)
# ---------------------------------------------------------------------------

def stages_from_spec(
    spec: Any,
    *,
    radial_kernel: str = "matern32",
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_tree_features: int = 24,
    is_binary: bool = False,  # noqa: ARG001
    seed: int = 0,
) -> tuple[list[tuple[str, str, dict[str, Any] | None]], dict[str, float]]:
    """Decompose a DGP specification (e.g. ``onceover_kumo.DgpSpec``) into stages."""
    _check_stage_options(radial_kernel=radial_kernel, tree_maxdepth=tree_maxdepth)
    ard_raw: dict[str, float] = dict(spec.ard_weights)
    ard_full = {**ard_raw, **{f"log_{k}": v for k, v in ard_raw.items()}}

    # Prefer native `spec.to_mboostrs_stages(...)` when available
    if hasattr(spec, "to_mboostrs_stages"):
        raw_map: dict[str, str] = dict(
            spec.to_mboostrs_stages(
                radial_kernel=radial_kernel,
                include_radial=include_radial,
                include_tree=include_tree,
                tree_maxdepth=tree_maxdepth,
                max_tree_features=max_tree_features,
            )
        )
        stages: list[tuple[str, str, dict[str, Any] | None]] = []
        for key in ("main", "pairs", "surface", "tree"):
            if key in raw_map and raw_map[key].strip():
                rhs = _normalize_rhs(raw_map[key])
                if key == "pairs":
                    rhs = _uncenter_tensors(rhs)
                if key == "tree" and rhs.startswith("btree(") and rhs.endswith(")"):
                    if "random_seed=" not in rhs:
                        rhs = rhs[:-1] + f", random_seed={int(seed)})"
                env = {"ard": ard_full} if key == "surface" else None
                stages.append((key, rhs, env))
        return stages, ard_full

    f_main = _normalize_rhs(
        spec.to_mboostrs_formula(
            include_interactions=False,
            include_indices=False,
            include_radial=False,
            include_residual_tree=False,
        )
    )
    main_terms = _split_top_level_terms(f_main)
    main_set = set(main_terms)

    f_ga2m = _normalize_rhs(
        spec.to_mboostrs_formula(
            include_interactions=True,
            include_indices=True,
            include_radial=False,
            include_residual_tree=False,
        )
    )
    pair_terms = [_uncenter_tensors(t) for t in _split_top_level_terms(f_ga2m) if t not in main_set]

    rad_terms: list[str] = []
    if include_radial:
        f_rad = _normalize_rhs(
            spec.to_mboostrs_formula(
                include_interactions=False,
                include_indices=False,
                include_radial=True,
                radial_kernel=radial_kernel,
                radial_weights="ard",
                include_residual_tree=False,
            )
        )
        rad_terms = [t for t in _split_top_level_terms(f_rad) if t.startswith("brad(")]

    stages = []
    if main_terms:
        stages.append(("main", " + ".join(main_terms), None))
    if pair_terms:
        stages.append(("pairs", " + ".join(pair_terms), None))
    if rad_terms:
        stages.append(("surface", " + ".join(rad_terms), {"ard": ard_full}))

    if include_tree:
        feats_df = getattr(spec, "features", None)
        feat_order = (
            feats_df.sort("ard_weight", descending=True)["feature"].to_list()
            if feats_df is not None and hasattr(feats_df, "sort")
            else list(spec.selected_features)
        )
        transform_map: dict[str, str] = {}
        if feats_df is not None and hasattr(feats_df, "iter_rows"):
            for row in feats_df.iter_rows(named=True):
                if row.get("transform") == "log":
                    transform_map[row["feature"]] = f"log_{row['feature']}"
        ho = list((getattr(spec, "fidelity", None) or {}).get("higher_order_features") or [])
        tree_cols: list[str] = []
        for c in ho + feat_order:
            mapped = transform_map.get(c, c)
            if mapped not in tree_cols:
                tree_cols.append(mapped)
            if len(tree_cols) >= max_tree_features:
                break
        if len(tree_cols) >= 2:
            stages.append(
                (
                    "tree",
                    f"btree({', '.join(tree_cols)}, maxdepth={tree_maxdepth}, random_seed={int(seed)})",
                    None,
                )
            )
    return stages, ard_full


def _tensor_pair(left: str, right: str, k_left: int, k_right: int) -> str:
    """The surface of two numeric columns for the pairs stage.

    The margins are not centered. ``center=TRUE`` removes the unpenalized
    functions of the tensor, and the product of the two columns is one of them,
    so a centered surface cannot fit the most common interaction.
    """
    return (f"bbs({left}, knots={k_left}, knot_placement='quantile') "
            f"%X% bbs({right}, knots={k_right}, knot_placement='quantile')")


def _uncenter_tensors(rhs: str) -> str:
    """``rhs`` with ``center=TRUE`` removed from its ``%X%`` terms (see `_tensor_pair`)."""
    return " + ".join(re.sub(r",\s*center\s*=\s*(TRUE|True)", "", term) if "%X%" in term else term
                      for term in _split_top_level_terms(rhs))


def _rescue_pair_term(
    left: str, right: str, col_kinds: dict[str, str], col_nunique: dict[str, int]
) -> str | None:
    """The tensor or varying-coefficient term for a rescued pair, or None."""
    k_left, k_right = col_kinds[left], col_kinds[right]
    if k_left == "num" and k_right == "num":
        k_1 = min(7, max(4, col_nunique[left] // 4))
        k_2 = min(7, max(4, col_nunique[right] // 4))
        return (
            _tensor_pair(left, right, k_1, k_2)
        )
    if (k_left == "num" and k_right == "cat") or (k_left == "cat" and k_right == "num"):
        num_col, cat_col = (left, right) if k_left == "num" else (right, left)
        n_lvl = col_nunique[cat_col]
        if not 2 <= n_lvl <= 8:
            return None
        min_df = max(6, 2 * (n_lvl - 1) + 2)
        k_n = min(10, max(4, col_nunique[num_col] // 4))
        return f"bbs({num_col}, by={cat_col}, df={min_df}, knots={k_n}, knot_placement='quantile')"
    return None


def _insert_rescue_terms(stage_defs, main_terms, pair_terms):
    """Stage definitions with rescued main and pair terms inserted."""
    out: list[tuple[str, str, dict[str, Any] | None]] = []
    inserted_pairs = False
    for name, rhs, env in stage_defs:
        if name == "main" and main_terms:
            rhs = " + ".join([rhs, *main_terms]) if rhs.strip() else " + ".join(main_terms)
        if name == "pairs" and pair_terms:
            rhs = " + ".join([rhs, *pair_terms]) if rhs.strip() else " + ".join(pair_terms)
            inserted_pairs = True
        out.append((name, rhs, env))
        if name == "main" and pair_terms and not any(n == "pairs" for n, _, _ in stage_defs):
            out.append(("pairs", " + ".join(pair_terms), None))
            inserted_pairs = True
    if pair_terms and not inserted_pairs:
        out.insert(0, ("pairs", " + ".join(pair_terms), None))
    if main_terms and not any(n == "main" for n, _, _ in stage_defs):
        out.insert(0, ("main", " + ".join(main_terms), None))
    return out


def _spec_rescue_terms(
    pre_df: pl.DataFrame,
    target: str,
    stage_defs: list[tuple[str, str, dict[str, Any] | None]],
    *,
    groups: tuple[str, ...],
    time_col: str | None,
    is_binary: bool,
    seed: int,
    weights: np.ndarray | None,
    search_rules: dict[str, Any] | None,
    max_pairs: int | None,
) -> tuple[list[tuple[str, str, dict[str, Any] | None]], tuple[tuple[str, str, str], ...]]:
    """Add radar-found terms for columns a surrogate specification dropped.

    Specification discovery screens on marginal signal, so a variable that
    acts only through a product interaction, or through a symmetric main
    effect with no linear correlation, can be absent from every stage
    formula; no later stage can then represent it. The pure-mboostrs route
    already runs the interaction radar before proposing pairs. Run the same
    held-out-validated radar here and add, for columns the specification
    names in no stage, the interaction pairs it validates and any main
    effect it keeps with a large held-out score. The added terms still face
    the stage CV gates. Search rules (candidates, forbidden pairs, heredity)
    and an explicit ``max_pairs`` cap bind the rescue as they bind the
    specification's own pairs.
    """
    from types import SimpleNamespace

    from mboostrs._fast_screen import fast_radar

    if target not in pre_df.columns:
        return stage_defs, ()
    clean = _prepare_clean_frame(pre_df, target)
    _, term_by_col, col_kinds, col_nunique = _build_pure_main_terms(
        clean, target, n_folds=5, group_cols=groups
    )
    excluded = set(groups) | ({time_col} if time_col else set())
    radar_cols = [
        SimpleNamespace(
            name=c,
            kind=(
                "categorical"
                if col_kinds[c] == "cat"
                else ("boolean" if col_kinds[c] == "binary_num" else "numeric")
            ),
        )
        for c in term_by_col
        if col_kinds[c] != "group" and c not in excluded
    ]
    if len(radar_cols) < 2:
        return stage_defs, ()
    try:
        radar = fast_radar(
            clean if weights is None else clean.filter(pl.Series(weights > 0.0)),
            target,
            radar_cols,
            is_binary=is_binary,
            seed=seed,
            max_rows=2000,
        )
    except _RECOVERABLE_STAGE_ERRORS as exc:
        warnings.warn(
            f"autofit: the interaction radar failed ({type(exc).__name__}: {exc}); "
            f"the surrogate specification is fitted without a rescue screen",
            RuntimeWarning, stacklevel=3)
        return stage_defs, ()
    if radar is None:
        return stage_defs, ()

    used: set[str] = set()
    for _, rhs, _ in stage_defs:
        used.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rhs))
    used |= {c[4:] for c in list(used) if c.startswith("log_")}

    def admits(term: str) -> bool:
        if search_rules is None:
            return True
        from mboostrs._constraints import autofit_term_allowed, main_columns

        mains = set()
        for name, rhs, _ in stage_defs:
            if name == "main":
                mains = main_columns(_split_top_level_terms(rhs))
        return autofit_term_allowed(term, mains, search_rules)

    rescue: list[tuple[str, str, str]] = []
    pair_terms: list[str] = []
    existing_pairs = sum(
        len(_split_top_level_terms(rhs)) for name, rhs, _ in stage_defs if name == "pairs"
    )
    for left, right in radar.interaction_pairs:
        if max_pairs is not None and existing_pairs + len(pair_terms) >= max_pairs:
            break
        if left in used and right in used:
            continue
        if left not in col_kinds or right not in col_kinds:
            continue
        if left in excluded or right in excluded:
            continue
        term = _rescue_pair_term(left, right, col_kinds, col_nunique)
        if term is None:
            continue
        if admits(term):
            pair_terms.append(term)
            rescue.append(("pair", left, right))

    main_terms: list[str] = []
    # A symmetric main effect has no linear correlation for a marginal screen
    # to see. The radar's held-out permutation score does see it; rescue only
    # a large score, and only where its weeding was active (wide table), so
    # a narrow table's dropped noise columns stay dropped.
    if len(radar_cols) > 8 and clean.height >= 250:
        absent_scores = [
            radar.column_scores.get(col, 0.0)
            for col in radar.kept_columns
            if col not in used and col not in excluded and col in term_by_col
        ]
        # Permutation scores on a small validation slice are noisy: a noise
        # column can reach a few percent. Require a large absolute score and
        # one comparable with the strongest absent column, so the rescue
        # adds the missed effect and not the noise around it.
        floor = max(0.05, 0.4 * max(absent_scores, default=0.0))
        for col in radar.kept_columns:
            if col in used or col in excluded or col not in term_by_col:
                continue
            if radar.column_scores.get(col, 0.0) < floor:
                continue
            if any(col in (a, b) for _, a, b in rescue):
                continue
            term = term_by_col[col]
            if admits(term):
                main_terms.append(term)
                rescue.append(("main", col, ""))

    if not pair_terms and not main_terms:
        return stage_defs, ()
    return _insert_rescue_terms(stage_defs, main_terms, pair_terms), tuple(rescue)


# ---------------------------------------------------------------------------
# Entry point `staged(...)` and `staged.from_spec(...)`
# ---------------------------------------------------------------------------

class _StagedEntryPoint:
    """Immutable fluent entry point ``mboostrs.staged(...)``."""

    def __call__(
        self,
        data: Any,
        target: str,
        formula: str | None = None,
        *,
        family: str | Any = "auto",
        folds: int | FoldScheme = 5,
        groups: str | Sequence[str] | None = None,
        time: str | None = None,
        seed: int = 0,
        na_action: str = "impute",
        extrapolation: str = "allow",
        unseen_levels: str = "average",
        weights: np.ndarray | None = None,
        transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
        name: str | None = None,
        mstop: int | None = None,
        start_mstop: int = 200,
        max_mstop: int = 2000,
        nu: float = 0.1,
        gate: str | float | None = "cv",
        env: dict[str, Any] | None = None,
        retain_fold_models: bool = False,
        copula: bool = False,
    ) -> StagedBoostModel:
        """Start a staged model; with ``formula``, fit it as the first stage.

        ``copula=True`` fits a Gaussian model to a rank-Gaussian warp of a
        continuous target and maps predictions back to the target's scale. The
        final model uses the warp fitted on all rows; each cross-validation
        fold uses a warp fitted on its own training rows, so held-out labels
        never shape the scale their own predictions are made on. ``refit`` and
        ``drop`` fit fresh warps on their training rows. This option is deprecated.
        Use ``autofit(data, target, family="auto_lss")`` to search for a
        distributional fit with its own spread formula.
        """
        raw_df = _to_polars(data)
        df_t = transform(raw_df) if transform is not None else raw_df
        if target in df_t.columns:
            _validate_target_values(df_t, target, "staged()")
        if copula:
            _check_copula_inputs(df_t, target, family)
            warnings.warn(
                "copula=True is deprecated in staged() and autofit(). Use "
                "autofit(data, target, family='auto_lss') for predictive distributions.",
                FutureWarning, stacklevel=2,
            )
            family = Gaussian()
        fam, pos_label, target_fn = _infer_family_and_target(df_t, target, family)
        norm_groups = _normalize_groups(groups, df_t.columns, target)
        time_col = _validate_time_col(time, df_t.columns, target)

        if target_fn is not None:
            transform = _Then(transform, target_fn)
            df_t = target_fn(df_t)

        if time_col is not None:
            _, parsed_str_time = _parse_time_series(df_t[time_col])
            if parsed_str_time:
                transform = _ParseTimeColumn(transform, time_col)
                df_t = transform(raw_df)

        clean = _prepare_clean_frame(df_t, target)
        y = clean[target].cast(pl.Float64).to_numpy()
        n = clean.height
        w = None if weights is None else np.asarray(weights, dtype=np.float64)
        # The target now holds the numbers 1..K of its ordered levels.
        levels = fam.levels if isinstance(fam, PropOdds) else None
        if levels is not None:
            fam = PropOdds(n_levels=len(levels))

        fold_splits, fold_scheme, n_folds, fold_label = _resolve_fold_splits(
            df_t,
            y,
            folds=folds,
            groups=norm_groups,
            time_col=time_col,
            stratified=levels is not None or (
                type(fam).__name__ == "Binomial" and np.unique(y).size <= 2),
            seed=seed,
            weights=w,
        )

        y_raw: np.ndarray | None = None
        fold_y: np.ndarray | None = None
        fold_warps: tuple[Any, ...] | None = None
        copula_warp: Any | None = None
        if copula:
            y_raw = y
            copula_warp = _fit_target_warp(y_raw)
            y = np.asarray(copula_warp.forward(y_raw), dtype=np.float64)
            clean = clean.with_columns(pl.Series(target, y))
            fold_warps = tuple(_fit_target_warp(y_raw[tr_idx]) for tr_idx, _ in fold_splits)
            fold_y = np.vstack([np.asarray(wk.forward(y_raw), dtype=np.float64) for wk in fold_warps])
        y_folds = fold_y if fold_y is not None else y

        null_off = _null_offset(y, fam, w)
        eta_full = np.full(n, null_off, dtype=np.float64)
        fold_eta = np.empty((n_folds, n), dtype=np.float64)
        fold_nulls = np.empty(n_folds, dtype=np.float64)
        for k, (tr_idx, _) in enumerate(fold_splits):
            w_tr = None if w is None else w[tr_idx]
            c_k = _null_offset(_fold_target(y_folds, k)[tr_idx], fam, w_tr)
            fold_eta[k, :] = c_k
            fold_nulls[k] = c_k
        null_thresholds = fold_thresholds = None
        if levels is not None:
            missing = _levels_missing_in_training(y, fold_splits, w)
            if missing:
                names = ", ".join(repr(levels[int(v) - 1]) for v in missing)
                warnings.warn(
                    f"staged: some folds have no training row with level {names} of "
                    f"{target!r}, so they give it a probability near zero and cv_risk is too "
                    f"large. Merge rare levels with a neighbour, or use fewer folds.",
                    RuntimeWarning, stacklevel=2)
            null_thresholds = _marginal_thresholds(y, len(levels), w, null_off)
            fold_thresholds = np.vstack([
                _marginal_thresholds(y[tr], len(levels), None if w is None else w[tr], fold_nulls[k])
                for k, (tr, _) in enumerate(fold_splits)])
            null_cv_risk = _ordered_null_risk(y, fold_eta, fold_thresholds, fold_splits, w)
        else:
            null_cv_risk = _eval_splits_loss(y_folds, fold_eta, fold_splits, fam, w)

        m0 = StagedBoostModel(
            target=target,
            family=fam,
            folds=n_folds,
            seed=seed,
            na_action=na_action,
            extrapolation=extrapolation,
            unseen_levels=unseen_levels,
            null_offset=null_off,
            null_cv_risk=null_cv_risk,
            stages=(),
            transform=transform,
            positive_label=pos_label,
            groups=norm_groups,
            time=time_col,
            fold_scheme=fold_scheme,
            fold_label=fold_label,
            retain_fold_models=retain_fold_models,
            copula_warp=copula_warp,
            copula=copula,
            folds_supplied=isinstance(folds, FoldScheme),
            _raw_data=raw_df,
            _data=clean,
            _y=y,
            _y_raw=y_raw,
            _fold_y=fold_y,
            _fold_warps=fold_warps,
            _weights=w,
            _fold_splits=fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
            _fold_null_offsets=fold_nulls,
            levels=levels,
            _null_thresholds=null_thresholds,
            _fold_thresholds=fold_thresholds,
            _frozen=False,
        )
        if formula is not None:
            return m0.boost(
                formula,
                name=name or "main",
                mstop=mstop,
                start_mstop=start_mstop,
                max_mstop=max_mstop,
                nu=nu,
                gate=gate,
                env=env,
            )
        return m0

    def from_spec(
        self,
        data: Any,
        spec: Any,
        *,
        family: str | Any = "auto",
        folds: int | FoldScheme = 5,
        groups: str | Sequence[str] | None = None,
        time: str | None = None,
        seed: int = 0,
        radial_kernel: str = "matern32",
        include_radial: bool = True,
        include_tree: bool = True,
        tree_maxdepth: int = 6,
        max_mstop: int = 4000,
        nu: float = 0.1,
        gate: str | float | None = "cv",
        pre_transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
        surrogate_used: str = "spec",
        family_evidence: FamilySelectionEvidence | None = None,
        retain_fold_models: bool = False,
        copula: bool = False,
        weights: np.ndarray | None = None,
        _search_rules: dict[str, Any] | None = None,
        _max_pairs: int | None = None,
        _budget: _StageBudget | None = None,
    ) -> StagedBoostModel:
        """Build and fit a CV-gated multi-stage model from a DGP specification.

        ``weights`` are row weights for every stage fit, as in ``staged()``.
        """
        raw_df = _to_polars(data)
        pre_df = pre_transform(raw_df) if pre_transform is not None else raw_df
        norm_groups = _normalize_groups(groups, pre_df.columns, spec.target)
        time_col = _validate_time_col(time, pre_df.columns, spec.target)

        _spec_tf = _SpecTransform(pre_transform, spec, tuple(norm_groups or ()))

        m = self(
            data,
            spec.target,
            family=family,
            folds=folds,
            groups=norm_groups or None,
            time=time_col,
            seed=seed,
            extrapolation="allow",
            unseen_levels="zero_effect" if norm_groups else "average",
            transform=_spec_tf,
            weights=weights,
            retain_fold_models=retain_fold_models,
            copula=copula,
        )
        fam_name = type(m.family).__name__
        is_binary = fam_name == "Binomial"
        is_log_link = fam_name in ("Poisson", "NBinomial", "GammaReg")
        logit_link = is_binary or fam_name == "PropOdds"
        if logit_link or is_log_link:
            m.extrapolation = "clip"
        if m.levels is not None:
            pre_df = _RecodeOrderedTarget(spec.target, m.levels)(pre_df)
        stage_defs, _ = stages_from_spec(
            spec,
            radial_kernel=radial_kernel,
            include_radial=include_radial,
            include_tree=include_tree,
            tree_maxdepth=tree_maxdepth,
            is_binary=is_binary,
            seed=seed,
        )
        if norm_groups:
            stage_defs = _enforce_group_terms_in_stages(stage_defs, norm_groups)
        if _search_rules is not None:
            stage_defs = _constrained_spec_stages(m, spec, stage_defs, _search_rules, _max_pairs)
        elif _max_pairs is not None:
            stage_defs = [(name, " + ".join(_split_top_level_terms(rhs)[:_max_pairs]) if name == "pairs" else rhs, env)
                          for name, rhs, env in stage_defs if name != "pairs" or _max_pairs > 0]
        stage_defs, rescue = _spec_rescue_terms(
            pre_df,
            spec.target,
            stage_defs,
            groups=norm_groups,
            time_col=time_col,
            is_binary=is_binary,
            seed=seed,
            weights=weights,
            search_rules=_search_rules,
            max_pairs=_max_pairs,
        )
        m.surrogate_used = surrogate_used
        m.surrogate_spec = spec
        m.family_evidence = family_evidence
        m.spec_rescue = rescue

        n = raw_df.height
        base_nu = _effective_family_nu(fam_name, nu)
        eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

        budget = _budget if _budget is not None else _StageBudget()
        budget.event("screening", "finished", n=n, p=raw_df.width - 1,
                     route="spec")
        for st_name, st_rhs, st_env in stage_defs:
            if st_name == "surface":
                if is_log_link:
                    st_nu = base_nu
                    st_max = min(eff_max, 1600)
                else:
                    # Single-learner brad smoother: larger nu with proportionally fewer
                    # iterations traces the identical shrinkage path 2.5x faster.
                    st_nu = min(0.15, base_nu * 1.5) if logit_link else min(0.25, base_nu * 2.5)
                    st_max = max(200, int(round(eff_max * (base_nu / st_nu))))
            elif st_name == "tree":
                st_nu = base_nu
                st_max = min(tree_max, 1000) if (logit_link or is_log_link) else tree_max
            else:
                st_nu = base_nu
                st_max = eff_max
            m = budget.boost(
                m, st_rhs,
                name=st_name,
                max_mstop=st_max,
                nu=st_nu,
                gate=None if st_name == "main" and _search_rules and _search_rules["mandatory_terms"] else gate,
                env=st_env,
                optional=st_name != "main",
            )
        return m


staged = _StagedEntryPoint()


def _constrained_spec_stages(model, spec, stage_defs, rules, max_pairs):
    from mboostrs._constraints import autofit_term_allowed, main_columns

    frame = model._data
    raw_columns = set(getattr(spec, "all_features", ()) or ())
    raw_columns |= set(model.transform.pre(model._raw_data).columns)
    lineage = {f"log_{column}": (column,) for column in raw_columns if f"log_{column}" in frame.columns}
    if rules["candidates"] is None:
        rules = {**rules, "candidates": raw_columns}
    _, draft, _, _ = _build_pure_main_terms(frame, model.target, n_folds=model.folds, group_cols=model.groups)
    mains = set()
    output = []
    for name, rhs, env in stage_defs:
        terms = [term for term in _split_top_level_terms(rhs)
                 if autofit_term_allowed(term, mains, rules, lineage)]
        if name == "main":
            mains = {source for col in main_columns(terms) for source in lineage.get(col, (col,))}
            for column in sorted(set(rules["mandatory_terms"]) - mains):
                if column not in draft:
                    raise ValueError(f"mandatory_terms column {column!r} has no usable main-effect term")
                terms.append(draft[column])
                mains.add(column)
            if not terms:
                terms = [term for col, term in draft.items() if col in rules["candidates"]]
                mains = main_columns(terms)
        elif name == "pairs" and max_pairs is not None:
            terms = terms[:max_pairs]
        if terms:
            output.append((name, " + ".join(terms), env))
    if not output:
        raise ValueError("No usable terms remain under the requested autofit constraints.")
    return output


# ---------------------------------------------------------------------------
# Family helpers, group enforcement, and integral statistical family selection
# ---------------------------------------------------------------------------

def _effective_family_nu(fam_name: str, nu: float) -> float:
    """Gentle step-size cap on log-link families to prevent curvature overshoot."""
    if fam_name == "GammaReg":
        return min(float(nu), 0.02)
    if fam_name in ("Poisson", "NBinomial"):
        return min(float(nu), 0.05)
    return float(nu)


def _enforce_group_terms_in_stages(
    stage_defs: list[tuple[str, str, dict[str, Any] | None]],
    groups: tuple[str, ...],
) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Ensure declared groups use ``brandom`` in Stage 1 and stay out of ``brad``/``btree``."""
    grp_set = set(groups)
    out: list[tuple[str, str, dict[str, Any] | None]] = []
    for st_name, st_rhs, st_env in stage_defs:
        if st_name == "main":
            terms = _split_top_level_terms(st_rhs)
            kept: list[str] = []
            for t in terms:
                # Drop any non-brandom learner referencing a declared group column
                m_arg = re.match(r"^[A-Za-z_][A-Za-z0-9_]*\(\s*([A-Za-z_][A-Za-z0-9_]*)", t)
                if m_arg and m_arg.group(1) in grp_set:
                    continue
                kept.append(t)
            for g in groups:
                kept.append(f"brandom({g}, df=4)")
            out.append((st_name, " + ".join(kept), st_env))
        elif st_name in ("surface", "tree"):
            # Strip declared group IDs from brad(...) / btree(...) arguments
            m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", st_rhs.strip())
            if not m_call:
                out.append((st_name, st_rhs, st_env))
                continue
            fn_name, inner = m_call.group(1), m_call.group(2)
            parts = [p.strip() for p in inner.split(",") if p.strip()]
            pos_cols = [p for p in parts if "=" not in p and p not in grp_set]
            kw_parts = [p for p in parts if "=" in p]
            if len(pos_cols) >= 2:
                new_env = st_env
                if st_name == "surface" and st_env and "ard" in st_env:
                    new_env = {
                        **st_env,
                        "ard": {k: v for k, v in st_env["ard"].items() if k not in grp_set},
                    }
                out.append((st_name, f"{fn_name}({', '.join(pos_cols + kw_parts)})", new_env))
        else:
            out.append((st_name, st_rhs, st_env))
    return out


def _wmean(x: np.ndarray | Sequence[float], w: np.ndarray | None) -> float:
    """Mean of ``x``, weighted by the row weights ``w`` when given."""
    x = np.asarray(x, dtype=np.float64)
    if w is None:
        return float(np.mean(x))
    return float(np.sum(w * x) / np.sum(w))


def _wcorr(a: np.ndarray, b: np.ndarray, w: np.ndarray | None) -> float:
    """Pearson correlation of ``a`` and ``b`` under row weights ``w``; 0 when
    either is constant."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ww = np.ones_like(a) if w is None else np.asarray(w, dtype=np.float64)
    total = float(np.sum(ww))
    if total <= 0.0:
        return 0.0
    da = a - float(np.sum(ww * a)) / total
    db = b - float(np.sum(ww * b)) / total
    va = float(np.sum(ww * da * da))
    vb = float(np.sum(ww * db * db))
    if va <= 1e-24 * total or vb <= 1e-24 * total:
        return 0.0
    return float(np.sum(ww * da * db) / math.sqrt(va * vb))


def _effective_rows(w: np.ndarray | None, n: int) -> float:
    """Kish's effective number of rows, ``(sum w)^2 / sum w^2``; ``n`` unweighted."""
    if w is None:
        return float(n)
    return float(np.sum(w)) ** 2 / max(float(np.sum(w * w)), 1e-300)


def _gaussian_nll(y: np.ndarray, mu: np.ndarray, w: np.ndarray | None = None) -> float:
    resid = y - mu
    var = max(_wmean(resid * resid, w), 1e-12)
    return 0.5 * (math.log(2.0 * math.pi * var) + 1.0)


def _gaussian_crps(y: np.ndarray, mu: np.ndarray, w: np.ndarray | None = None) -> float:
    """Mean CRPS of normal predictive distributions with the residual spread."""
    from mboostrs._rust import crps_normal

    sigma = max(math.sqrt(_wmean((y - mu) ** 2, w)), 1e-12)
    return _wmean(crps_normal(np.ascontiguousarray(y, dtype=np.float64),
                              np.ascontiguousarray(mu, dtype=np.float64),
                              np.full(len(y), sigma)), w)


def _count_crps(y: np.ndarray, mu: np.ndarray, size: float | None = None,
                w: np.ndarray | None = None) -> float:
    """Mean CRPS of Poisson (``size=None``) or negative binomial predictive
    distributions, summed over count thresholds in Rust."""
    from mboostrs.distribution_evaluation import _crps_count
    from mboostrs.gamlss import NBinomialLSS, PoissonLSS

    mu = np.ascontiguousarray(mu, dtype=np.float64)
    family: PoissonLSS | NBinomialLSS
    if size is None:
        family, params = PoissonLSS(), {"mu": mu}
    else:
        family, params = NBinomialLSS(), {"mu": mu, "sigma": np.full(len(mu), float(size))}
    rows = _crps_count(family, np.ascontiguousarray(y, dtype=np.float64), params)
    return float("nan") if rows is None else _wmean(rows, w)


def _gamma_nll(y: np.ndarray, mu: np.ndarray, w: np.ndarray | None = None) -> float:
    y_c = np.maximum(y, 1e-12)
    mu_c = np.maximum(mu, 1e-12)
    # Profile Gamma shape from deviance D = 2 * mean(log(mu/y) + (y - mu)/mu)
    dev = _wmean(np.log(mu_c / y_c) + (y_c - mu_c) / mu_c, w)
    dev = max(dev, 1e-6)
    shape = float(np.clip((1.0 + math.sqrt(1.0 + 4.0 * dev / 3.0)) / (4.0 * dev), 0.1, 1e4))
    rows = (-shape * math.log(shape) + float(_gammaln(shape)) + shape * np.log(mu_c)
            - (shape - 1.0) * np.log(y_c) + shape * (y_c / mu_c))
    return _wmean(rows, w)


#: Share of exact zeros from which a continuous non-negative response is
#: offered a log-link mean model in the family selection.
_ZERO_MASS_SHARE = 0.05
#: Likelihood ratio above which counts are reported as zero-inflated; the
#: chance of passing it without inflation is below 0.001.
_ZERO_INFLATION_RATIO = 10.0
#: Share by which a proportional-odds model must lower the held-out CRPS of the
#: best other family before whole numbers are treated as ordered levels. On
#: simulated ratings the gain was 2.5% to 14%; on small counts at most 1.7%.
_RATING_MIN_GAIN = 0.02


def _rating_levels(obs: np.ndarray) -> tuple[int, ...] | None:
    """The levels when whole numbers look like a rating scale: 3 to 10
    consecutive values, all present."""
    levels = np.unique(obs)
    if not (3 <= levels.size <= 10 and np.all(levels == np.round(levels))
            and levels[-1] - levels[0] == levels.size - 1):
        return None
    return tuple(int(v) for v in levels)


def _ordered_crps(y: np.ndarray, prob: np.ndarray, levels: Sequence[int],
                  w: np.ndarray | None = None) -> float:
    """Mean CRPS of level probabilities on consecutive whole numbers: the summed
    squared errors of the cumulative probabilities."""
    below = np.cumsum(prob, axis=1)[:, :-1]
    reached = y[:, None] <= np.asarray(levels, dtype=np.float64)[None, :-1]
    return _wmean(np.sum((below - reached) ** 2, axis=1), w)


def _excess_zero_limitation(
    y: np.ndarray, mu: np.ndarray, w: np.ndarray | None, n_eff: float, seed: int
) -> str:
    """Names the zero-inflated family when the counts carry a separate zero component.

    Given the held-out means ``mu``, compares two likelihoods of the counts: a
    negative binomial, and the same with a constant share of extra zeros and the
    mean kept at ``mu``. Both are maximised over a grid of sizes, whose upper end
    is close to a Poisson. The comparison reads at most 5,000 rows.
    """
    from mboostrs.gamlss import NBinomialLSS

    if not np.any(y == 0.0):
        return ""
    if len(y) > 5000:
        rows = np.sort(np.random.default_rng(seed).choice(len(y), 5000, replace=False))
        y, mu = y[rows], mu[rows]
        w = None if w is None else w[rows]
        n_eff = _effective_rows(w, 5000)
    y = np.ascontiguousarray(y, dtype=np.float64)
    zero = y == 0.0
    family = NBinomialLSS()
    best, best_share = {False: -math.inf, True: -math.inf}, 0.0
    for size in np.geomspace(0.05, 200.0, 25):
        for share in np.arange(0.0, 0.95, 0.05):
            params = {"mu": np.ascontiguousarray(mu / (1.0 - share), dtype=np.float64),
                      "sigma": np.full(len(y), size)}
            mass = (1.0 - share) * np.asarray(family.pmf(y, params)) + share * zero
            score = n_eff * _wmean(np.log(np.maximum(mass, 1e-300)), w)
            inflated = bool(share > 0.0)
            if score > best[inflated]:
                best[inflated] = score
                if inflated:
                    best_share = float(share)
    ratio = 2.0 * (best[True] - best[False])
    if not ratio > _ZERO_INFLATION_RATIO:
        return ""
    return (
        f"the counts have more zeros than a negative binomial with the same means "
        f"({100.0 * _wmean(zero, w):.0f}% are zero; about {100.0 * best_share:.0f}% look like a "
        f"separate zero component, likelihood ratio {ratio:.0f}), and no zero-inflated "
        f"family was a candidate. For the probability of zero, use gamboostLSS with "
        f"ZINBLSS() or ZIPoLSS()"
    )


def _rare_level_note(
    levels: tuple[int, ...] | None, obs: np.ndarray, probe: StagedBoostModel,
    folds: int | FoldScheme, weights: np.ndarray | None,
) -> str:
    """Says why a rating with a very rare level is not offered ``PropOdds``.

    A level absent from a fold's training rows gets a probability near zero
    there. Without ``groups=`` or ``time=`` the folds are stratified by level,
    so two rows put a level in every training part.
    """
    if levels is None:
        return ""
    if isinstance(folds, FoldScheme) or probe.groups or probe.time is not None:
        assert probe._y is not None and probe._fold_splits is not None
        rare = [int(v) for v in _levels_missing_in_training(probe._y, probe._fold_splits, weights)]
    else:
        rare = [v for v in levels if np.sum(obs == v) < 2]
    if not rare:
        return ""
    return (
        f"the target takes {len(levels)} consecutive whole numbers and may be an "
        f"ordered rating, but {rare[0]} is too rare to be in every fold, so PropOdds "
        f"was not tried. If it is a rating, merge that level with its neighbour")


def _ordered_over(
    levels: tuple[int, ...] | None, y: np.ndarray, scored: np.ndarray, w: np.ndarray | None,
    rival: str, rival_crps: float, rival_rmse: float, tried: Sequence[str], dispersion: float,
    *, start: dict[str, Any], boost: dict[str, Any],
) -> tuple[Any, FamilySelectionEvidence, StagedBoostModel] | None:
    """The proportional-odds fit when it predicts better than ``rival``, else None.

    ``y`` holds the ``scored`` rows; ``start`` and ``boost`` are the arguments
    of the staged model and of its main stage.
    """
    if levels is None:
        return None
    try:
        model = staged(family=PropOdds(levels=levels), **start).boost(**boost)
        prob = model.oof_predictions(type="probability")[scored]
    except _RECOVERABLE_STAGE_ERRORS:
        return None
    crps = _ordered_crps(y, prob, levels, w)
    rmse = math.sqrt(_wmean((y - prob @ np.asarray(levels, dtype=np.float64)) ** 2, w))
    if not (crps < (1.0 - _RATING_MIN_GAIN) * rival_crps
            and rmse <= 1.02 * max(rival_rmse, 1e-12)):
        return None
    return PropOdds(levels=levels), FamilySelectionEvidence(
        chosen="PropOdds",
        candidates=(*tried, "PropOdds"),
        n_scored=y.size,
        dispersion=dispersion,
        metric_name="oof_crps",
        chosen_score=round(crps, 4),
        baseline_score=round(rival_crps, 4),
        sentence=(
            f"{len(levels)} consecutive whole numbers, {levels[0]} to {levels[-1]}: selected "
            f"PropOdds, which treats them as ordered levels (OOF CRPS {crps:.4f} vs {rival} "
            f"{rival_crps:.4f}; RMSE {rmse:.4g} vs {rival_rmse:.4g})"
        ),
    ), model


def _link_mean_choice(
    link_family: Any, link_reason: str, link_advice: str, m_gauss: StagedBoostModel,
    y_s: np.ndarray, mu_gs: np.ndarray, scored: np.ndarray, w_s: np.ndarray | None,
    main_rhs: str, probe_max_mstop: int, nu: float, start: dict[str, Any],
) -> tuple[Any, FamilySelectionEvidence, StagedBoostModel]:
    """Gaussian, or the family whose link keeps the mean inside the response's bounds.

    ``y_s`` and ``mu_gs`` hold the ``scored`` rows and Gaussian's held-out means;
    ``start`` is the arguments of the staged model.
    """
    n_scored = y_s.size
    gauss_rmse = math.sqrt(_wmean((y_s - mu_gs) ** 2, w_s))
    # The candidates' likelihoods are not on one scale, and only the mean of
    # the bounded family is used, so held-out squared error decides.
    link_name = type(link_family).__name__
    names = ("Gaussian", link_name)
    try:
        m_link = staged(family=link_family, **start).boost(
            main_rhs, name="main", max_mstop=min(probe_max_mstop, 2000),
            nu=_effective_family_nu(link_name, nu), gate=None)
        mu_l = m_link.oof_predictions(type="response")[scored]
        if not np.all(np.isfinite(mu_l)):
            raise ValueError(f"Non-finite {link_name} OOF predictions")
    except _RECOVERABLE_STAGE_ERRORS:
        return Gaussian(), FamilySelectionEvidence(
            chosen="Gaussian", candidates=names, n_scored=n_scored,
            sentence=f"{link_reason}: {link_name} probe failed; kept Gaussian. {link_advice}",
        ), m_gauss
    link_rmse = math.sqrt(_wmean((y_s - mu_l) ** 2, w_s))
    outside = _wmean((mu_gs < 0.0) | ((mu_gs > 1.0) & (link_name == "Binomial")), w_s)
    wins = link_rmse <= 1.02 * max(gauss_rmse, 1e-12)
    ev = FamilySelectionEvidence(
        chosen=link_name if wins else "Gaussian",
        candidates=names,
        n_scored=n_scored,
        metric_name="oof_rmse",
        chosen_score=round(link_rmse if wins else gauss_rmse, 4),
        baseline_score=round(gauss_rmse if wins else link_rmse, 4),
        sentence=(
            f"{link_reason}: {'selected' if wins else 'kept Gaussian over'} {link_name} "
            f"(OOF RMSE {link_rmse:.4g} vs Gaussian {gauss_rmse:.4g}; "
            f"{100.0 * outside:.1f}% of Gaussian OOF predictions fall outside the "
            f"response's bounds). {link_advice}"
        ),
    )
    return (link_family, ev, m_link) if wins else (Gaussian(), ev, m_gauss)


def _positive_choice(
    m_gauss: StagedBoostModel, y_s: np.ndarray, mu_gs: np.ndarray, scored: np.ndarray,
    w_s: np.ndarray | None, n_eff: float, main_rhs: str, probe_max_mstop: int, nu: float,
    start: dict[str, Any],
) -> tuple[Any, FamilySelectionEvidence, StagedBoostModel]:
    """Gaussian or ``GammaReg`` for a positive continuous response.

    The arguments are those of :func:`_link_mean_choice`; ``n_eff`` is the
    effective number of rows.
    """
    n_scored = y_s.size
    resid = y_s - mu_gs
    gauss_rmse = math.sqrt(_wmean(resid * resid, w_s))
    gauss_nll = _gaussian_nll(y_s, mu_gs, w_s)
    # Wide positive continuous response: test whether spread grows with fitted mean -> GammaReg
    abs_r = np.abs(resid)
    tracks = _wcorr(abs_r, mu_gs, w_s)
    se = 1.0 / math.sqrt(n_eff)
    if tracks <= 0.25 + 2.0 * se:
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=("Gaussian",),
            n_scored=n_scored,
            spread_tracks_mean=round(tracks, 3),
            sentence=(
                f"positive response (spread-mean corr {tracks:+.2f}, SE {se:.2f}): "
                f"spread does not track mean strongly; kept Gaussian"
            ),
        )
        return Gaussian(), ev, m_gauss

    cand_nu = _effective_family_nu("GammaReg", nu)
    try:
        m_gam = staged(family=GammaReg(), **start).boost(
            main_rhs, name="main", max_mstop=min(probe_max_mstop, 2000), nu=cand_nu, gate=None)
        mu_c = m_gam.oof_predictions(type="response")
        mu_cs = mu_c[scored]
        if not np.all(np.isfinite(mu_cs)) or not np.all(mu_cs > 0.0):
            raise ValueError("Non-finite or non-positive GammaReg OOF predictions")
        cand_rmse = math.sqrt(_wmean((y_s - mu_cs) ** 2, w_s))
        # Both are densities of y, so their log-likelihoods are on one scale
        # (comparable_measures accepts the pair).
        cand_nll = _gamma_nll(y_s, mu_cs, w_s)
        if math.isfinite(cand_nll) and cand_nll < gauss_nll and cand_rmse <= 1.02 * max(gauss_rmse, 1e-12):
            ev = FamilySelectionEvidence(
                chosen="GammaReg",
                candidates=("Gaussian", "GammaReg"),
                n_scored=n_scored,
                spread_tracks_mean=round(tracks, 3),
                metric_name="oof_nll",
                chosen_score=round(cand_nll, 4),
                baseline_score=round(gauss_nll, 4),
                sentence=(
                    f"positive response with spread tracking mean (r={tracks:+.2f}): "
                    f"selected GammaReg (OOF NLL {cand_nll:.4f} vs Gaussian {gauss_nll:.4f}; "
                    f"RMSE {cand_rmse:.4g} vs {gauss_rmse:.4g})"
                ),
            )
            return GammaReg(), ev, m_gam
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=("Gaussian", "GammaReg"),
            n_scored=n_scored,
            spread_tracks_mean=round(tracks, 3),
            metric_name="oof_nll",
            chosen_score=round(gauss_nll, 4),
            baseline_score=round(cand_nll, 4),
            sentence=(
                f"positive response (r={tracks:+.2f}): kept Gaussian over GammaReg "
                f"(OOF NLL {gauss_nll:.4f} vs {cand_nll:.4f}; "
                f"RMSE {gauss_rmse:.4g} vs {cand_rmse:.4g})"
            ),
        )
        return Gaussian(), ev, m_gauss
    except _RECOVERABLE_STAGE_ERRORS:
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=("Gaussian", "GammaReg"),
            n_scored=n_scored,
            spread_tracks_mean=round(tracks, 3),
            sentence="positive response: GammaReg probe failed; kept Gaussian",
        )
        return Gaussian(), ev, m_gauss


def _select_family_auto(
    raw_df: pl.DataFrame,
    s_target: str,
    main_rhs: str,
    *,
    folds: int | FoldScheme,
    groups: tuple[str, ...],
    time_col: str | None,
    seed: int,
    nu: float,
    probe_max_mstop: int,
    transform: Callable[[pl.DataFrame], pl.DataFrame],
    weights: np.ndarray | None = None,
) -> tuple[Any, FamilySelectionEvidence | None, StagedBoostModel | None]:
    """Select the family on shared folds from the candidates the response's values allow.

    Returns ``(chosen_family, evidence, reusable_stage1_model)`` so pure ``autofit``
    never wastes a Stage-1 fit. With row ``weights`` every candidate is fitted
    with them and every held-out score is a weighted mean; the standard errors
    of the dispersion and spread screens use Kish's effective number of rows.
    """
    from mboostrs._screen import NARROW_POSITIVE_CV, _large_whole_numbers

    san_df = transform(raw_df)
    y_all = san_df[s_target].cast(pl.Float64).to_numpy()
    in_fit = np.isfinite(y_all) if weights is None else np.isfinite(y_all) & (weights > 0.0)
    obs = y_all[in_fit]
    if obs.size < 20:
        return Gaussian(), None, None

    is_count = bool(
        np.all(obs >= 0.0)
        and np.all(obs == np.round(obs))
        and not _large_whole_numbers(obs)
    )
    is_positive = bool(np.all(obs > 0.0))
    w_obs = None if weights is None else weights[in_fit]
    mean_obs = _wmean(obs, w_obs)
    cv_obs = (math.sqrt(_wmean((obs - mean_obs) ** 2, w_obs)) / mean_obs
              if mean_obs > 1e-12 else 0.0)
    is_wide_pos = bool(
        is_positive and not is_count and not np.all(obs <= 1.0) and cv_obs >= NARROW_POSITIVE_CV
    )

    # A response that cannot leave a half-line or an interval, with a mean model
    # whose link keeps the prediction inside it.
    zero_share = _wmean(obs == 0.0, w_obs)
    link_family: Any = None
    if not is_count and np.all(obs >= 0.0) and np.unique(obs).size > 2:
        if np.all(obs <= 1.0):
            link_family = Binomial()
            link_reason = "proportion in [0, 1]"
            link_advice = (
                "The fit models the mean only; for the spread and intervals of a "
                "proportion strictly inside (0, 1), use gamboostLSS with BetaLSS()"
            )
        elif zero_share >= _ZERO_MASS_SHARE and cv_obs >= NARROW_POSITIVE_CV:
            link_family = Poisson()
            link_reason = f"non-negative amounts, {100.0 * zero_share:.0f}% exact zeros"
            link_advice = (
                "The Poisson likelihood is used for its log-linear mean only; for "
                "the probability of zero and quantiles, use gamboostLSS with "
                "ZeroAdjustedGammaLSS()"
            )

    levels = _rating_levels(obs)
    if not (is_count or is_wide_pos or link_family is not None or levels is not None):
        return (
            Gaussian(),
            FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian",),
                n_scored=int(obs.size),
                sentence=(
                    "unbounded or narrow-spread response: Gaussian "
                    "(support screen only; residual shape not probed)"
                ),
            ),
            None,
        )

    unseen_policy = "zero_effect" if groups else "average"

    # Fit shared-fold Stage-1 Gaussian baseline (reused directly if Gaussian wins)
    m_gauss = staged(
        raw_df,
        s_target,
        family=Gaussian(),
        folds=folds,
        groups=groups or None,
        time=time_col,
        seed=seed,
        extrapolation="allow",
        unseen_levels=unseen_policy,
        transform=transform,
        weights=weights,
    )
    m_gauss = m_gauss.boost(main_rhs, name="main", max_mstop=probe_max_mstop, nu=nu, gate=None)
    mu_g = m_gauss.oof_predictions(type="response")
    y_vec = m_gauss._y
    assert y_vec is not None
    fin = np.isfinite(mu_g) & np.isfinite(y_vec)
    if weights is not None:
        fin &= weights > 0.0
    n_scored = int(np.sum(fin))
    w_s = None if weights is None else weights[fin]
    n_eff = _effective_rows(w_s, n_scored)
    if n_scored < 12:
        return Gaussian(), None, m_gauss

    y_s = y_vec[fin]
    mu_gs = mu_g[fin]
    resid = y_s - mu_gs
    gauss_rmse = math.sqrt(_wmean(resid * resid, w_s))

    start = dict(
        data=raw_df, target=s_target, folds=folds, groups=groups or None, time=time_col,
        seed=seed, extrapolation="clip", unseen_levels=unseen_policy, transform=transform,
        weights=weights)
    if link_family is not None:
        return _link_mean_choice(link_family, link_reason, link_advice, m_gauss, y_s, mu_gs,
                                 fin, w_s, main_rhs, probe_max_mstop, nu, start)

    rare_level = _rare_level_note(levels, obs, m_gauss, folds, weights)

    def ordered_over(
        rival: str, rival_crps: float, rival_rmse: float, tried: Sequence[str],
        dispersion: float,
    ) -> tuple[Any, FamilySelectionEvidence, StagedBoostModel] | None:
        return _ordered_over(
            None if rare_level else levels, y_s, fin, w_s, rival, rival_crps, rival_rmse,
            tried, dispersion, boost=dict(
                formula=main_rhs, name="main", max_mstop=min(probe_max_mstop, 2000),
                nu=nu, gate=None),
            start=start)

    if levels is not None and not is_count:
        # A scale with negative values, such as -2 to 2.
        better = ordered_over("Gaussian", _gaussian_crps(y_s, mu_gs, w_s), gauss_rmse,
                              ("Gaussian",), float("nan"))
        return better or (Gaussian(), FamilySelectionEvidence(
            chosen="Gaussian", candidates=("Gaussian",) if rare_level else ("Gaussian", "PropOdds"),
            n_scored=n_scored,
            sentence="consecutive whole numbers: kept Gaussian"
                     + ("" if rare_level else " over PropOdds"),
            limitation=rare_level,
        ), m_gauss)

    if is_count:
        # Quick underdispersion screen on Gaussian residuals (e.g. bounded ratings 3..9)
        safe_g = np.maximum(mu_gs, max(1e-3 * _wmean(y_s, w_s), 1e-8))
        disp_g = _wmean((resid * resid) / safe_g, w_s)
        se = math.sqrt(2.0 / n_eff)
        if disp_g + 2.0 * se < 0.6:
            better = ordered_over("Gaussian", _gaussian_crps(y_s, mu_gs, w_s), gauss_rmse,
                                  ("Gaussian",), round(disp_g, 3))
            if better is not None:
                return better
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian",),
                n_scored=n_scored,
                dispersion=round(disp_g, 3),
                sentence=(
                    f"underdispersed whole numbers (Pearson dispersion {disp_g:.2f} < 0.60, "
                    f"SE {se:.2f} on {n_scored} OOF rows): kept Gaussian"
                ),
                limitation=rare_level,
            )
            return Gaussian(), ev, m_gauss

        # Measure overdispersion on the Poisson log-link OOF residuals (identity-link
        # Gaussian misses multiplicative exp(a+b) effects and inflates apparent dispersion).
        poi_nu = _effective_family_nu("Poisson", nu)
        try:
            m_poi = staged(
                raw_df,
                s_target,
                family=Poisson(),
                folds=folds,
                groups=groups or None,
                time=time_col,
                seed=seed,
                extrapolation="clip",
                unseen_levels=unseen_policy,
                transform=transform,
                weights=weights,
            )
            m_poi = m_poi.boost(
                main_rhs,
                name="main",
                max_mstop=min(probe_max_mstop, 2000),
                nu=poi_nu,
                gate=None,
            )
            mu_p = m_poi.oof_predictions(type="response")[fin]
            if not np.all(np.isfinite(mu_p)) or not np.all(mu_p > 0.0):
                raise ValueError("Non-finite Poisson OOF predictions")
            poi_rmse = math.sqrt(_wmean((y_s - mu_p) ** 2, w_s))
            poi_crps = _count_crps(y_s, mu_p, w=w_s)
            safe_p = np.maximum(mu_p, max(1e-3 * _wmean(y_s, w_s), 1e-8))
            disp = _wmean(((y_s - mu_p) ** 2) / safe_p, w_s)
        except _RECOVERABLE_STAGE_ERRORS:
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian", "Poisson"),
                n_scored=n_scored,
                dispersion=round(disp_g, 3),
                sentence="count response: Poisson probe failed; kept Gaussian",
            )
            return Gaussian(), ev, m_gauss

        if disp + 2.0 * se < 0.6:
            better = ordered_over("Gaussian", _gaussian_crps(y_s, mu_gs, w_s), gauss_rmse,
                                  ("Gaussian", "Poisson"), round(disp, 3))
            if better is not None:
                return better
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian", "Poisson"),
                n_scored=n_scored,
                dispersion=round(disp, 3),
                sentence=(
                    f"underdispersed counts (Poisson dispersion {disp:.2f} < 0.60, "
                    f"SE {se:.2f} on {n_scored} OOF rows): kept Gaussian"
                ),
                limitation=rare_level,
            )
            return Gaussian(), ev, m_gauss

        # A Poisson or negative binomial likelihood is a probability mass and
        # Gaussian's a density, so their log-likelihoods are not on one scale
        # (comparable_measures). Every candidate is ranked by its held-out
        # CRPS, which compares predictive distributions of either kind.
        gauss_crps = _gaussian_crps(y_s, mu_gs, w_s)
        best_fam: Any = Poisson()
        best_name = "Poisson"
        best_model = m_poi
        best_crps = poi_crps
        best_rmse = poi_rmse
        best_mu = mu_p
        cands: list[str] = ["Gaussian", "Poisson"]

        if disp > 1.5 + 2.0 * se:
            cands.append("NBinomial")
            nb_nu = _effective_family_nu("NBinomial", nu)
            try:
                m_nb = staged(
                    raw_df,
                    s_target,
                    family=NBinomial(),
                    folds=folds,
                    groups=groups or None,
                    time=time_col,
                    seed=seed,
                    extrapolation="clip",
                    unseen_levels=unseen_policy,
                    transform=transform,
                    weights=weights,
                )
                m_nb = m_nb.boost(
                    main_rhs,
                    name="main",
                    max_mstop=min(probe_max_mstop, 2000),
                    nu=nb_nu,
                    gate=None,
                )
                mu_nb = m_nb.oof_predictions(type="response")[fin]
                last_stage = m_nb.stages[-1].model
                assert last_stage is not None
                size = float(np.ravel(last_stage.nuisance())[0])
                if np.all(np.isfinite(mu_nb)) and np.all(mu_nb > 0.0):
                    nb_rmse = math.sqrt(_wmean((y_s - mu_nb) ** 2, w_s))
                    nb_crps = _count_crps(y_s, mu_nb, size=size, w=w_s)
                    if math.isfinite(nb_crps) and nb_crps < best_crps:
                        best_fam = NBinomial()
                        best_name = "NBinomial"
                        best_model = m_nb
                        best_crps = nb_crps
                        best_rmse = nb_rmse
                        best_mu = mu_nb
            except _RECOVERABLE_STAGE_ERRORS as exc:
                cands[-1] = f"NBinomial (failed: {type(exc).__name__})"

        rival = min((gauss_crps, "Gaussian", gauss_rmse), (best_crps, best_name, best_rmse))
        better = ordered_over(rival[1], rival[0], rival[2], cands, round(disp, 3))
        if better is not None:
            return better

        if math.isfinite(best_crps) and best_crps < gauss_crps and best_rmse <= 1.02 * max(gauss_rmse, 1e-12):
            ev = FamilySelectionEvidence(
                chosen=best_name,
                candidates=tuple(cands),
                n_scored=n_scored,
                dispersion=round(disp, 3),
                metric_name="oof_crps",
                chosen_score=round(best_crps, 4),
                baseline_score=round(gauss_crps, 4),
                sentence=(
                    f"count response (Poisson dispersion {disp:.2f}): selected {best_name} "
                    f"(OOF CRPS {best_crps:.4f} vs Gaussian {gauss_crps:.4f}; "
                    f"RMSE {best_rmse:.4g} vs {gauss_rmse:.4g})"
                ),
                limitation=_excess_zero_limitation(y_s, best_mu, w_s, n_eff, seed),
            )
            return best_fam, ev, best_model
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=tuple(cands),
            n_scored=n_scored,
            dispersion=round(disp, 3),
            metric_name="oof_crps",
            chosen_score=round(gauss_crps, 4),
            baseline_score=round(best_crps, 4),
            sentence=(
                f"count response (Poisson dispersion {disp:.2f}): kept Gaussian over {best_name} "
                f"(OOF CRPS {gauss_crps:.4f} vs {best_crps:.4f}; "
                f"RMSE {gauss_rmse:.4g} vs {best_rmse:.4g})"
            ),
            limitation=rare_level,
        )
        return Gaussian(), ev, m_gauss

    return _positive_choice(m_gauss, y_s, mu_gs, fin, w_s, n_eff, main_rhs,
                            probe_max_mstop, nu, start)


# ---------------------------------------------------------------------------
# Pure-mboostrs staged auto-specification (`surrogate="none"`) & `autofit()`
# ---------------------------------------------------------------------------

def _build_pure_main_terms(
    df_pre: pl.DataFrame,
    s_target: str,
    *,
    n_folds: int,
    group_cols: tuple[str, ...],
) -> tuple[list[str], dict[str, str], dict[str, str], dict[str, int]]:
    """Classify predictors into Stage-1 additive terms, honoring declared ``groups``."""
    grp_set = set(group_cols)
    feats = [c for c in df_pre.columns if c != s_target]
    cast_to_str: list[str] = []
    term_by_col: dict[str, str] = {}
    col_kinds: dict[str, str] = {}
    col_nunique: dict[str, int] = {}

    for c in feats:
        col = df_pre[c]
        nuq = col.drop_nulls().n_unique()
        if nuq <= 1:
            continue
        col_nunique[c] = nuq
        if c in grp_set:
            cast_to_str.append(c)
            term_by_col[c] = f"brandom({c}, df=4)"
            col_kinds[c] = "group"
            continue
        if col.dtype.is_numeric():
            arr_nn = col.drop_nulls().cast(pl.Float64).to_numpy()
            if arr_nn.size == 0:
                continue
            mode_val = float(np.median(arr_nn))
            n_non_mode = int(np.sum(arr_nn != mode_val))
            if nuq == 2 or n_non_mode < max(15, n_folds * 3):
                term_by_col[c] = f"bols({c})"
                col_kinds[c] = "binary_num"
            elif 3 <= nuq <= 4 and col.dtype.is_integer():
                cast_to_str.append(c)
                term_by_col[c] = f"bols({c})"
                col_kinds[c] = "cat"
            elif nuq <= 8:
                k = max(2, min(6, nuq - 2))
                df_c = min(4, nuq - 1)
                term_by_col[c] = f"bbs({c}, df={df_c}, knots={k})"
                col_kinds[c] = "num"
            else:
                k = min(12, max(4, nuq // 3))
                term_by_col[c] = f"bbs({c}, df=4, knots={k}, knot_placement='quantile')"
                col_kinds[c] = "num"
        else:
            if nuq <= 15:
                term_by_col[c] = f"bols({c})"
            else:
                term_by_col[c] = f"brandom({c}, df=4)"
            col_kinds[c] = "cat"

    return cast_to_str, term_by_col, col_kinds, col_nunique


def _pure_mboostrs_autofit(  # noqa: C901
    raw_df: pl.DataFrame,
    s_target: str,
    *,
    family: str | Any,
    folds: int | FoldScheme,
    groups: tuple[str, ...],
    time_col: str | None,
    seed: int,
    radial_kernel: str,
    include_radial: bool,
    include_tree: bool,
    tree_maxdepth: int,
    max_pairs: int,
    max_mstop: int,
    nu: float,
    gate: str | float | None,
    pre_transform: Callable[[pl.DataFrame], pl.DataFrame],
    family_evidence: FamilySelectionEvidence | None = None,
    retain_fold_models: bool = False,
    copula: bool = False,
    screen_df: pl.DataFrame | None = None,
    weights: np.ndarray | None = None,
    search_rules: dict[str, Any] | None = None,
    budget: _StageBudget | None = None,
) -> StagedBoostModel:
    """4-stage pure-mboostrs pipeline (zero GPU/Kumo dependency, works for any p).

    ``screen_df`` is the frame used for screening before the folds are built
    (the copula path passes the target warped on all rows); ``raw_df`` is the
    frame every stage is fitted on. Row ``weights`` reach every stage fit and
    the residual screens (weighted correlations); the interaction radar, which
    takes no weights, reads only the rows with a positive weight.
    """
    from types import SimpleNamespace

    from mboostrs._constraints import autofit_term_allowed, missing_mains
    from mboostrs._fast_screen import fast_radar

    budget = budget if budget is not None else _StageBudget()

    san_raw = pre_transform(screen_df if screen_df is not None else raw_df)
    is_auto_fam = isinstance(family, str) and family.strip().lower() == "auto"
    fam_inf, _, target_fn_inf = _infer_family_and_target(san_raw, s_target, family)
    is_binary_inf = (type(fam_inf).__name__ == "Binomial"
                     and san_raw[s_target].drop_nulls().n_unique() <= 2)
    df_pre_t = target_fn_inf(san_raw) if target_fn_inf is not None else san_raw
    df_pre = _prepare_clean_frame(df_pre_t, s_target)
    n = df_pre.height
    n_folds_int = folds.weights.shape[1] if isinstance(folds, FoldScheme) else int(folds)

    cast_to_str, term_by_col, col_kinds, col_nunique = _build_pure_main_terms(
        df_pre, s_target, n_folds=n_folds_int, group_cols=groups
    )
    if search_rules is not None:
        allowed = search_rules["candidates"]
        if allowed is not None:
            term_by_col = {col: term for col, term in term_by_col.items() if col in allowed}
            col_kinds = {col: kind for col, kind in col_kinds.items() if col in allowed}
        if absent := missing_mains(term_by_col.values(), search_rules["mandatory_terms"]):
            raise ValueError(f"mandatory_terms columns have no usable main-effect term: {absent}")

    if not term_by_col:
        raise ValueError(f"No non-constant predictor columns found for target {s_target!r}.")

    # Fast sub-second interaction radar: surfaces pure-interaction pairs and
    # columns for Stages 2 and 4 without pruning any Stage-1 additive terms
    # and without splitting on declared group IDs.
    radar = None
    try:
        radar_cols = [
            SimpleNamespace(
                name=c,
                kind=(
                    "categorical"
                    if col_kinds[c] == "cat"
                    else ("boolean" if col_kinds[c] == "binary_num" else "numeric")
                ),
            )
            for c in term_by_col
            if col_kinds[c] != "group"
        ]
        if len(radar_cols) >= 2:
            radar = fast_radar(
                df_pre if weights is None else df_pre.filter(pl.Series(weights > 0.0)),
                s_target,
                radar_cols,
                is_binary=is_binary_inf,
                seed=seed,
                max_rows=2000,
            )
    except _RECOVERABLE_STAGE_ERRORS as exc:
        # The radar only proposes pairs; the residual pair screen still runs.
        warnings.warn(f"autofit: the interaction radar failed ({type(exc).__name__}: {exc}); "
                      f"pairs are proposed by the residual screen alone", RuntimeWarning,
                      stacklevel=5)
        radar = None

    main_terms = list(term_by_col.values())
    main_rhs = " + ".join(main_terms)
    budget.event("screening", "finished", n=n, p=len(term_by_col),
                 route="pure")

    def admits(term: str) -> bool:
        return search_rules is None or autofit_term_allowed(term, set(term_by_col), search_rules)

    _pure_tf = _ThenAsLevels(pre_transform, tuple(cast_to_str))

    eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
    if type(fam_inf).__name__ == "Binomial":
        eff_max = min(eff_max, 2000)

    # Integral statistical family selection when family="auto" on non-binary numeric targets
    chosen_fam: Any = fam_inf
    reusable_stage1: StagedBoostModel | None = None
    if is_auto_fam and not is_binary_inf:
        budget.event("family_selection", "started")
        chosen_fam, family_evidence, reusable_stage1 = _select_family_auto(
            raw_df,
            s_target,
            main_rhs,
            folds=folds,
            groups=groups,
            time_col=time_col,
            seed=seed,
            nu=nu,
            probe_max_mstop=eff_max,
            transform=_pure_tf,
            weights=weights,
        )
        budget.event("family_selection", "finished",
                     family=type(chosen_fam).__name__)

    fam_name = type(chosen_fam).__name__
    logit_link = fam_name in ("Binomial", "PropOdds")
    is_log_link = fam_name in ("Poisson", "NBinomial", "GammaReg")
    base_nu = _effective_family_nu(fam_name, nu)
    if logit_link or is_log_link:
        eff_max = min(eff_max, 2000)
        tree_max = min(max_mstop, 600 if n >= 20000 else 1000)
    else:
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

    # Stage 1: Main effects (reuse Stage-1 fit from family selection when available).
    if reusable_stage1 is not None and not retain_fold_models:
        budget.event("main", "kept", note="reused from family selection")
        m = reusable_stage1
        m.surrogate_used = "none"
        m.family_evidence = family_evidence
    else:
        m = staged(
            raw_df,
            s_target,
            family=chosen_fam,
            folds=folds,
            groups=groups or None,
            time=time_col,
            seed=seed,
            extrapolation="clip" if (logit_link or is_log_link) else "allow",
            unseen_levels="zero_effect" if groups else "average",
            transform=_pure_tf,
            weights=weights,
            retain_fold_models=retain_fold_models,
            copula=copula,
        )
        m.surrogate_used = "none"
        m.family_evidence = family_evidence
        m = budget.boost(m, main_rhs, name="main", max_mstop=eff_max, nu=base_nu, gate=None)

    # Empirical ARD weights from Stage 1's risk-reduction importance + OOF residual correlations
    clean_df = m._data
    assert clean_df is not None
    # Latent residuals under a copula warp: the scale the stages are fitted on.
    resid = m.residuals(oof=True, type="link" if m.copula else "response")
    fin_resid = np.isfinite(resid)
    if weights is not None:
        # Rows with zero weight take no part in the fit, nor in the screens.
        fin_resid &= weights > 0.0
    w_fin = None if weights is None else weights[fin_resid]
    if int(np.sum(fin_resid)) >= 10:
        r_all = resid[fin_resid]
        resid_std = math.sqrt(_wmean((r_all - _wmean(r_all, w_fin)) ** 2, w_fin))
    else:
        resid_std = 0.0

    var_red: dict[str, float] = {}
    main_model = m["main"]
    if main_model is not None and hasattr(main_model, "varimp"):
        try:
            vi = main_model.varimp()
            raw_red = vi.get("reduction", {}) if isinstance(vi, dict) else {}
            var_red = {str(k): max(0.0, float(v)) for k, v in raw_red.items()}
        except _RECOVERABLE_STAGE_ERRORS as exc:
            # The surface weights fall back to residual correlations alone.
            warnings.warn(f"autofit: variable importance of the main stage failed "
                          f"({type(exc).__name__}: {exc}); the radial surface weights use "
                          f"residual correlations only", RuntimeWarning, stacklevel=5)
            var_red = {}

    # Score every non-group predictor by sqrt(risk reduction) + small residual correlation floor
    ard_scores: dict[str, float] = {}
    for c in col_kinds:
        if col_kinds[c] == "group":
            continue
        base_w = math.sqrt(var_red.get(c, 0.0))
        res_corr = 0.0
        if col_kinds[c] in ("num", "binary_num") and resid_std > 1e-12:
            arr = clean_df[c].cast(pl.Float64).to_numpy()
            fin = np.isfinite(arr) & fin_resid
            if np.sum(fin) > 10:
                res_corr = abs(_wcorr(arr[fin], resid[fin],
                                      None if weights is None else weights[fin]))
        ard_scores[c] = base_w + 0.15 * res_corr

    ranked_cols = sorted(ard_scores, key=lambda c: -ard_scores[c])

    # Stage 2: Fast OOF-residual pairwise interaction screen on top 10 non-group predictors
    if max_pairs > 0 and resid_std > 1e-12 and len(ranked_cols) >= 2:
        cand_cols = ranked_cols[:10]
        # Precompute standardized numeric arrays on finite OOF rows for fast product screening
        num_z: dict[str, np.ndarray] = {}
        r_fin = resid[fin_resid]
        n_fin = int(r_fin.size)
        for c in cand_cols:
            if col_kinds[c] in ("num", "binary_num"):
                arr = clean_df[c].cast(pl.Float64).to_numpy()[fin_resid]
                med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
                arr = np.where(np.isfinite(arr), arr, med)
                centre = _wmean(arr, w_fin)
                sd = math.sqrt(_wmean((arr - centre) ** 2, w_fin))
                if sd > 1e-12:
                    num_z[c] = (arr - centre) / sd

        pair_hits: list[tuple[float, str]] = []
        for i in range(len(cand_cols)):
            c1 = cand_cols[i]
            for j in range(i + 1, len(cand_cols)):
                c2 = cand_cols[j]
                k1, k2 = col_kinds[c1], col_kinds[c2]
                if k1 == "num" and k2 == "num" and c1 in num_z and c2 in num_z:
                    prod = num_z[c1] * num_z[c2]
                    sp = float(np.std(prod))
                    if sp > 1e-12:
                        corr = abs(_wcorr(prod, r_fin, w_fin))
                        if corr >= 0.04:
                            k_1 = min(7, max(4, col_nunique[c1] // 4))
                            k_2 = min(7, max(4, col_nunique[c2] // 4))
                            term = (
                                _tensor_pair(c1, c2, k_1, k_2)
                            )
                            pair_hits.append((corr, term))
                elif (k1 == "num" and k2 == "cat") or (k1 == "cat" and k2 == "num"):
                    nc, cc = (c1, c2) if k1 == "num" else (c2, c1)
                    n_lvl = col_nunique[cc]
                    if nc in num_z and 2 <= n_lvl <= 8:
                        # Residual slope heterogeneity across levels of cc
                        cats = clean_df[cc].cast(pl.Utf8).to_numpy()[fin_resid]
                        z = num_z[nc]
                        ss_gain = 0.0
                        w_total = float(n_fin) if w_fin is None else float(np.sum(w_fin))
                        for lvl in np.unique(cats):
                            mask = cats == lvl
                            if np.sum(mask) >= 10:
                                w_l = None if w_fin is None else w_fin[mask]
                                r_l = _wcorr(z[mask], r_fin[mask], w_l)
                                share = (float(np.sum(mask)) if w_l is None
                                         else float(np.sum(w_l))) / w_total
                                ss_gain += share * (r_l * r_l)
                        score = math.sqrt(ss_gain)
                        if score >= 0.05:
                            min_df = max(6, 2 * (n_lvl - 1) + 2)
                            k_n = min(10, max(4, col_nunique[nc] // 4))
                            term = f"bbs({nc}, by={cc}, df={min_df}, knots={k_n}, knot_placement='quantile')"
                            pair_hits.append((score, term))

        pair_hits.sort(key=lambda x: -x[0])
        chosen_pairs: list[str] = []
        seen_pair_keys: set[tuple[str, str]] = set()
        # Prioritize tree-detected interaction pairs from fast_radar (catches pure
        # XOR / threshold interactions invisible to linear products)
        if radar is not None and radar.interaction_pairs:
            for left, right in radar.interaction_pairs:
                if left not in col_kinds or right not in col_kinds:
                    continue
                if col_kinds[left] == "group" or col_kinds[right] == "group":
                    continue
                pk = (min(left, right), max(left, right))
                if pk in seen_pair_keys:
                    continue
                k1, k2 = col_kinds[left], col_kinds[right]
                if k1 == "num" and k2 == "num":
                    k_1 = min(7, max(4, col_nunique[left] // 4))
                    k_2 = min(7, max(4, col_nunique[right] // 4))
                    chosen_pairs.append(
                        _tensor_pair(left, right, k_1, k_2)
                    )
                    seen_pair_keys.add(pk)
                elif (k1 == "num" and k2 == "cat") or (k1 == "cat" and k2 == "num"):
                    nc, cc = (left, right) if k1 == "num" else (right, left)
                    n_lvl = col_nunique[cc]
                    if 2 <= n_lvl <= 8:
                        min_df = max(6, 2 * (n_lvl - 1) + 2)
                        k_n = min(10, max(4, col_nunique[nc] // 4))
                        chosen_pairs.append(
                            f"bbs({nc}, by={cc}, df={min_df}, knots={k_n}, knot_placement='quantile')"
                        )
                        seen_pair_keys.add(pk)
                if len(chosen_pairs) >= max_pairs:
                    break
        for _, term in pair_hits:
            if len(chosen_pairs) >= max_pairs:
                break
            if term not in chosen_pairs:
                chosen_pairs.append(term)
        chosen_pairs = [term for term in chosen_pairs if admits(term)]
        if chosen_pairs:
            m = budget.boost(m, " + ".join(chosen_pairs), name="pairs",
                             max_mstop=eff_max, nu=base_nu, gate=gate,
                             optional=True)

    # Stage 3: Empirical-ARD Matern-3/2 radial surface over top numeric features
    if include_radial:
        active_num = [
            c for c in ranked_cols
            if col_kinds[c] == "num" and col_nunique[c] >= 5 and var_red.get(c, 0.0) > 0.0
        ]
        all_num = [c for c in ranked_cols if col_kinds[c] == "num" and col_nunique[c] >= 5]
        num_cols = (active_num if len(active_num) >= 2 else all_num)[:10]
        if len(num_cols) >= 2:
            raw_w = np.array([max(ard_scores[c], 0.0) for c in num_cols], dtype=np.float64)
            mean_w = float(np.mean(raw_w))
            norm_w = (raw_w / mean_w) if mean_w > 1e-12 else np.ones_like(raw_w)
            norm_w = np.maximum(norm_w, 0.25)
            ard_dict = {c: float(w) for c, w in zip(num_cols, norm_w, strict=True)}
            knots = max(120, min(400, n // 3))
            df_r = max(16, min(48, knots // 6))
            rad_rhs = (
                f"brad({', '.join(num_cols)}, knots={knots}, df={df_r}, "
                f"scale=True, kernel='{radial_kernel}', centre_method='density', weights=ard)"
            )
            if is_log_link:
                rad_nu = base_nu
                rad_max = min(eff_max, 1600)
            else:
                # Single-learner brad smoother: scale nu up and max_mstop down proportionally
                # to trace the identical shrinkage path ~2.5x faster.
                rad_nu = min(0.15, base_nu * 1.5) if logit_link else min(0.25, base_nu * 2.5)
                rad_base = min(eff_max, 1600) if logit_link else eff_max
                rad_max = max(200, int(round(rad_base * (base_nu / rad_nu))))
            if admits(rad_rhs):
                m = budget.boost(
                    m, rad_rhs, name="surface", max_mstop=rad_max, nu=rad_nu,
                    gate=gate, env={"ard": ard_dict}, optional=True,
                )

    # Stage 4: Residual btree combining radar-detected interaction columns + top
    # Stage-1 non-group predictors with seeded subsampling.
    if include_tree:
        tree_cols: list[str] = []
        if radar is not None:
            for c in list(radar.interaction_columns):
                if c in col_kinds and col_kinds[c] != "group" and c not in tree_cols:
                    tree_cols.append(c)
        for c in ranked_cols:
            if col_kinds[c] != "group" and c not in tree_cols:
                tree_cols.append(c)
        tree_cols = tree_cols[:16]
        tree_rhs = f"btree({', '.join(tree_cols)}, maxdepth={tree_maxdepth}, random_seed={int(seed)})"
        if len(tree_cols) >= 2 and admits(tree_rhs):
            m = budget.boost(
                m, tree_rhs,
                name="tree",
                max_mstop=tree_max,
                nu=base_nu,
                gate=gate,
                optional=True,
            )

    # The later stage formulas come from the main stage's variable importance
    # and out-of-fold residuals and the radar, all computed on these rows.
    m.selection_choices = _autofit_selection_choices(
        m.family_evidence,
        [s.spec.name for s in m.stages[1:]
         if s.status != "failed" and not s.note.startswith("skipped: budget")])
    return m


def _autofit_selection_choices(family_evidence: Any, later: Sequence[str], *,
                               kumo: bool = False) -> tuple[str, ...]:
    """The choices `cv_risk_note` lists for an autofit model."""
    choices = []
    if family_evidence is not None and len(family_evidence.candidates) > 1:
        choices.append("the family")
    if kumo:
        choices.append("the Kumo specification that sets the stage formulas")
    elif later:
        names = list(later)
        stages = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        choices.append(f"the formulas of the {stages} stage{'s' if len(names) > 1 else ''}")
    return tuple(choices)


def _autofit_weights(weights: Any, n: int, copula: bool) -> np.ndarray | None:
    """autofit's row weights, checked; refused with ``copula=True``."""
    if weights is None:
        return None
    from mboostrs._weights import normalize_weights

    if copula:
        raise ValueError(
            "autofit(copula=True) does not take weights: the copula warp ranks the "
            "rows without them. Pass weights without copula=True, or copula=True "
            "without weights.")
    return normalize_weights(weights, n, policy="raw").given


def _joint_refit_method(joint_refit: str | None, lss_name: str | None) -> str:
    if joint_refit not in (None, "none", "reml", "boosting"):
        raise ValueError(f"joint_refit must be 'none', 'reml', or 'boosting', got {joint_refit!r}")
    if lss_name is None and joint_refit not in (None, "none"):
        raise ValueError("A joint refit requires a distributional family, such as GaussianLSS().")
    return joint_refit or ("reml" if lss_name is not None else "none")


def _autofit_rules_by_parameter(data, target, lss_name, **controls):
    from collections.abc import Mapping

    from mboostrs._constraints import autofit_rules

    defaults = dict(candidates=None, mandatory_terms=(), heredity="none", forbidden_pairs=())
    out = {parameter: defaults.copy() for parameter in (("mu", "sigma") if lss_name else ("mu",))}
    for key, value in controls.items():
        if isinstance(value, Mapping):
            if unknown := set(value) - set(out):
                raise ValueError(f"{key} has unknown model parameters: {sorted(unknown)}")
            for parameter, rule in value.items():
                out[parameter][key] = rule
        else:
            out["mu"][key] = value
    validated = {parameter: autofit_rules(data.columns, target, **options) for parameter, options in out.items()}
    return {parameter: rules for parameter, rules in validated.items()
            if rules["candidates"] is not None or rules["mandatory_terms"]
            or rules["forbidden_pairs"] or rules["heredity"] != "none"}


def _residual_shape_note(model: StagedBoostModel) -> str | None:
    """Skew/heteroscedasticity diagnostic on out-of-fold residuals.

    The ``family="auto"`` probe keys on the response's support (bounded,
    zero mass, counts), so an unbounded skewed, heteroscedastic response
    keeps Gaussian with no shape family ever a candidate. This diagnostic
    is the honest label for that gap: it measures the shape the probe did
    not, on held-out residuals, and names the routes that model it. It
    does not change the fit.
    """
    if type(model.family).__name__ != "Gaussian" or model._y is None:
        return None
    try:
        resid = np.asarray(model.residuals(oof=True), dtype=np.float64)
    except (RuntimeError, ValueError):
        return None
    y = np.asarray(model._y_raw if model._y_raw is not None else model._y, dtype=np.float64)
    fin = np.isfinite(resid) & np.isfinite(y)
    if model._weights is not None:
        fin &= model._weights > 0.0
    n = int(np.sum(fin))
    if n < 100:
        return None
    r = resid[fin]
    fitted = y[fin] - r
    lo_q, hi_q = np.quantile(r, [0.005, 0.995])
    rw = np.clip(r, lo_q, hi_q)
    rw_c = rw - float(np.mean(rw))
    sd = float(np.std(rw_c))
    if sd <= 1e-12:
        return None
    skew = float(np.mean((rw_c / sd) ** 3))
    findings = []
    if abs(skew) >= 0.8:
        findings.append(f"out-of-fold residual skewness {skew:+.2f}")
    log_r2 = np.log(np.maximum(r * r, (1e-3 * sd) ** 2))
    scale_floor = max(0.15, 5.0 / math.sqrt(n))
    scale_corr = abs(_wcorr(log_r2, fitted, None))
    scale_where = "the fitted value"
    if model._data is not None:
        for col in model._data.columns:
            if col == model.target or not model._data[col].dtype.is_numeric():
                continue
            arr = model._data[col].cast(pl.Float64).to_numpy()[fin]
            ok = np.isfinite(arr)
            if int(np.sum(ok)) < 100:
                continue
            corr = abs(_wcorr(log_r2[ok], arr[ok], None))
            if corr > scale_corr:
                scale_corr, scale_where = corr, col
    if scale_corr >= scale_floor:
        findings.append(
            f"residual scale moves with {scale_where} "
            f"(|corr(log residual^2, {scale_where})| = {scale_corr:.2f})"
        )
    if not findings:
        # Tails: the 1%-99% range against the interquartile range, 3.44 for a
        # normal sample. The margin is passed by about 1 normal sample in 500.
        q01, q25, q75, q99 = np.quantile(r, [0.01, 0.25, 0.75, 0.99])
        tail = float((q99 - q01) / max(q75 - q25, 1e-300))
        if tail <= 3.44 + 17.0 / math.sqrt(n):
            return None
        return (
            f"the out-of-fold residuals have heavy tails (their 1%-99% range is {tail:.1f} "
            f"times the interquartile range; a normal distribution gives 3.4), and no "
            f"heavy-tailed family was a candidate, so a few extreme rows weigh heavily in "
            f"the fit and in cv_risk. Use autofit(..., family=StudentTLSS())."
        )
    return (
        "; ".join(findings)
        + ". The family probe keys on the response's support, so no shape "
        "family was a candidate. prediction_interval() widens and narrows with the "
        "residual scale but is symmetric around the mean. For a modelled shape and "
        "spread, use autofit(..., family='auto_lss') or gamboostLSS with JSULSS()."
    )


#: Predictor columns beyond which the pairwise target check is skipped: it
#: compares every pair of numeric columns.
_IDENTITY_MAX_COLUMNS = 200


def _target_identity_note(df: pl.DataFrame, target: str, candidates=None) -> str | None:
    """The sentence naming predictors that compute the target exactly, or None.

    A rate next to its numerator and denominator, or a total next to its
    parts, lets any model reproduce the target with an error near zero. The
    check covers a rescaled copy of the target in one column, and the ratio,
    product, sum and difference of two columns, on every row where the columns
    are present.
    """
    if not df[target].dtype.is_numeric():
        return None
    y = df[target].cast(pl.Float64).to_numpy()
    names = [c for c in df.columns if c != target and df[c].dtype.is_numeric()
             and (candidates is None or c in candidates)][:_IDENTITY_MAX_COLUMNS]
    # A target with few values can be a rule of two indicators without either
    # recording the outcome.
    finite = np.isfinite(y)
    if not names or np.unique(y[finite]).size < 10:
        return None
    X = df.select([pl.col(c).cast(pl.Float64) for c in names]).to_numpy()
    operations = {"/": np.divide, "*": np.multiply, "+": np.add, "-": np.subtract}
    scale = float(np.max(np.abs(y[finite])))

    def holds(value, rows):
        ok = np.isfinite(value) & finite[rows]
        return (ok.sum() >= 0.5 * rows.size
                and bool(np.all(np.abs(value[ok] - y[rows][ok]) <= 1e-9 * scale)))

    every = np.arange(y.size)
    for j, name in enumerate(names):
        ok = np.isfinite(X[:, j]) & finite
        if ok.sum() < 10 or np.ptp(X[ok, j]) == 0:
            continue
        if abs(np.corrcoef(X[ok, j], y[ok])[0, 1]) > 1 - 1e-12:
            return (f"{target!r} is an exact linear function of the predictor {name!r}, so "
                    "the reported risk measures arithmetic, not prediction. Drop that column "
                    "unless it is known before the outcome.")
    # Most pairs fail on a few rows; only the survivors read the whole column.
    probe = np.flatnonzero(finite)
    probe = probe[np.linspace(0, probe.size - 1, min(32, probe.size)).astype(int)]
    with np.errstate(all="ignore"):
        for i in range(len(names)):
            for symbol, operation in operations.items():
                near = operation(X[probe, i][:, None], X[probe])
                fits = np.isfinite(near) & (np.abs(near - y[probe][:, None]) <= 1e-9 * scale)
                usable = np.isfinite(near).sum(axis=0) >= 0.5 * probe.size
                matches = usable & np.all(fits | ~np.isfinite(near), axis=0)
                for j in np.flatnonzero(matches).tolist():
                    if i == j or not holds(operation(X[:, i], X[:, j]), every):
                        continue
                    note = (f"{target!r} equals {names[i]} {symbol} {names[j]} on every row, and "
                            "both are predictors, so the reported risk measures arithmetic, not "
                            "prediction. Drop the columns that are recorded with the outcome.")
                    counts = X[np.isfinite(X[:, i]) & np.isfinite(X[:, j])][:, [i, j]]
                    if (symbol == "/" and np.all((counts >= 0) & (counts == np.round(counts)))
                            and np.all(counts[:, 0] <= counts[:, 1])):
                        note += (f" For {names[i]} successes out of {names[j]} trials, "
                                 f"mb.gam(\"{quote_name(target)} ~ ...\", data, family='binomial', "
                                 f"weights=data[{names[j]!r}]) weights each rate by its trials.")
                    return note
    return None


#: A predictor is reported as unstable across groups when its mean within-group
#: correlation with the target is at least this strong, and the between-group
#: standard deviation of the Fisher-transformed correlations at least that large.
_STABILITY_MIN_CORR = 0.5
_STABILITY_MIN_SPREAD = 0.15


def _corr_with_variance(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Correlation, and the sampling variance of its Fisher transform.

    The variance comes from the influence values of the correlation, because the
    usual ``1 / (n - 3)`` holds for normal data and is several times too small
    for two binary variables. It is never taken below ``1 / (n - 3)``.
    """
    zx, zy = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    corr = float(np.clip(np.mean(zx * zy), -0.9999, 0.9999))
    influence = zx * zy - 0.5 * corr * (zx**2 + zy**2)
    variance = float(np.mean(influence**2)) / (x.size - 3) / (1.0 - corr**2) ** 2
    return corr, max(variance, 1.0 / (x.size - 3))


def _group_stability_note(model: StagedBoostModel) -> str | None:
    """Names the strong predictor whose association with the target varies most by group.

    Within each group of 50 rows or more, takes the correlation of the predictor
    with the target, and compares the groups with Cochran's Q on the
    Fisher-transformed correlations.
    """
    from mboostrs.formula import _formula_columns

    data, y = model._data, model._y
    if not model.groups or data is None or y is None:
        return None
    used = _formula_columns(" + ".join(s.spec.rhs for s in model.active_stages), data)
    keep = np.isfinite(y)
    if model._weights is not None:
        keep &= model._weights > 0.0
    worst: tuple[float, str] | None = None
    for group in model.groups:
        if group not in data.columns:
            continue
        labels = data[group].cast(pl.Utf8).fill_null("missing").to_numpy()
        rows_of = {str(g): np.flatnonzero(keep & (labels == g)) for g in np.unique(labels)}
        rows_of = {g: rows for g, rows in rows_of.items() if rows.size >= 50}
        if len(rows_of) < 2:
            continue
        for col in used:
            if col == model.target or col in model.groups or not data[col].dtype.is_numeric():
                continue
            x = data[col].cast(pl.Float64).to_numpy()
            found = []
            for g, rows in rows_of.items():
                rows = rows[np.isfinite(x[rows])]
                if rows.size >= 50 and np.ptp(x[rows]) > 0.0 and np.ptp(y[rows]) > 0.0:
                    corr_g, var_g = _corr_with_variance(x[rows], y[rows])
                    found.append((corr_g, g, 1.0 / var_g))
            if len(found) < 2:
                continue
            corr = np.array([f[0] for f in found])
            info = np.array([f[2] for f in found])
            z = np.arctanh(corr)
            mean = float(np.sum(info * z) / np.sum(info))
            if abs(math.tanh(mean)) < _STABILITY_MIN_CORR:
                continue
            q, dof = float(np.sum(info * (z - mean) ** 2)), len(found) - 1
            between = max(q - dof, 0.0) / float(np.sum(info) - np.sum(info**2) / np.sum(info))
            # Q is chi-squared with `dof` degrees of freedom under equal
            # correlations; Wilson-Hilferty gives its normal score.
            cut = 2.0 / (9.0 * dof)
            score = ((q / dof) ** (1.0 / 3.0) - (1.0 - cut)) / math.sqrt(cut)
            if score < 3.5 or math.sqrt(between) < _STABILITY_MIN_SPREAD:
                continue
            low, high = min(found), max(found)
            if worst is None or between > worst[0]:
                worst = (between, (
                    f"{col!r} is strongly associated with {model.target!r}, and by a different "
                    f"amount in each {group}: the correlation runs from {low[0]:.2f} "
                    f"({group} {low[1]}) to {high[0]:.2f} ({group} {high[1]}). Held-out groups "
                    f"cannot show how it behaves in a new {group}, so cv_risk may be far too "
                    f"optimistic there. If {col!r} is recorded with or after the outcome, or "
                    f"depends on how each {group} records data, refit without it"
                ))
    return None if worst is None else worst[1]


def _attach_shape_note(model: StagedBoostModel, family: Any) -> StagedBoostModel:
    """Record and warn on what the fit's own numbers do not show: residual shape
    and family limits under ``family="auto"``, and stability across ``groups=``."""
    model.stability_note = _group_stability_note(model)
    if model.stability_note is not None:
        warnings.warn(f"autofit: {model.stability_note}.", RuntimeWarning, stacklevel=3)
    if isinstance(family, str) and family.strip().lower() == "auto":
        note = _residual_shape_note(model)
        if note is not None:
            model.shape_note = note
            warnings.warn(f"autofit: {note}", RuntimeWarning, stacklevel=3)
        evidence = model.family_evidence
        if evidence is not None and evidence.limitation:
            warnings.warn(f"autofit: {evidence.limitation}.", RuntimeWarning, stacklevel=3)
    return model


def _formulas_chosen_here(function):
    """Run `function` with the factor ``by=`` check off in the fits it makes.

    `autofit` writes its stages' formulas itself, so a warning about one of
    them would point at a formula the caller never wrote.
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with factor_by_heredity_checked_by_caller():
            return function(*args, **kwargs)
    return wrapper


def _autofit_cv_risk_warning(function):
    """Warn once, on return, that the fit's ``cv_risk`` is conditional.

    Every route out of ``autofit`` (pure, Kumo, a supplied ``DgpSpec``, the
    distributional double model) returns a ``cv_risk`` conditional on a
    specification chosen with access to all labels -- for a supplied spec,
    autofit cannot tell which rows discovered it -- so the warning belongs
    to the call, not to a route. Nested
    ``autofit`` calls made by the distributional search itself (its mean and
    spread searches and fold comparisons) do not warn again: the outermost
    call warns once. A call that raises warns not at all.
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if _AUTOFIT_DEPTH.get():
            return function(*args, **kwargs)
        token = _AUTOFIT_DEPTH.set(1)
        try:
            result = function(*args, **kwargs)
        finally:
            _AUTOFIT_DEPTH.reset(token)
        warnings.warn(AUTOFIT_CV_RISK_WARNING, UserWarning, stacklevel=2)
        return result
    return wrapper


@_autofit_cv_risk_warning
@_formulas_chosen_here
def autofit(  # noqa: C901
    data: Any,
    target: str,
    *,
    family: str | Any = "auto",
    surrogate: str | Any = "auto",
    folds: int | FoldScheme = 5,
    groups: str | Sequence[str] | None = None,
    time: str | None = None,
    seed: int = 0,
    radial_kernel: str = "matern32",
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_pairs: int = 6,
    max_mstop: int = 4000,
    nu: float = 0.1,
    gate: str | float | None = "cv",
    retain_fold_models: bool = False,
    copula: bool = False,
    weights: Any = None,
    joint_refit: Literal["none", "reml", "boosting"] | None = None,
    candidates=None,
    mandatory_terms=(),
    heredity="none",
    forbidden_pairs=(),
    budget_seconds: float | None = None,
    progress: Callable[[dict], None] | None = None,
) -> StagedBoostModel | DoubleModel:
    """Discover and fit a CV-gated staged model or a distributional double model.

    Integrates grouped cross-validation (``groups=`` with ``brandom`` random
    intercepts), rolling-origin temporal validation (``time=``), statistical
    family selection (``family="auto"`` choosing among ``Binomial``, ``Gaussian``,
    ``Poisson``, ``NBinomial``, ``GammaReg``, and ``PropOdds`` on held-out rows),
    optional retained fold models (``retain_fold_models=True`` for jackknife
    epistemic uncertainty on full staged fits including residual trees), and
    optional rank-Gaussian target warping (``copula=True``, deprecated in
    favor of the distributional search below).

    With ``family="auto"``, a proportion in [0, 1] is offered a ``Binomial``
    mean model and non-negative amounts with exact zeros a ``Poisson`` one, so
    predictions stay inside the bounds of the response; each is kept when its
    held-out squared error is no worse than Gaussian's. For successes out of a
    number of trials, pass the rate as ``target`` and the trials as ``weights``.
    ``autofit`` warns when counts look zero-inflated, and names the family that
    models them.

    A target of 3 to 10 consecutive whole numbers, such as a 1 to 5 rating, is
    also offered ``PropOdds``, which treats the values as ordered levels. It is
    chosen when it lowers the held-out CRPS of the best other family by at least
    2%. ``predict`` then still returns the mean rating, and
    ``predict(..., type="probability")`` the probability of each level. For
    ordered labels, pass ``family=PropOdds(levels=[...])`` with the lowest
    first, or ``family="propodds"`` for an Enum column.

    Supports both surrogate-guided specification discovery (e.g. ``onceover_kumo``)
    and a pure-``mboostrs`` CPU fallback:

    - ``surrogate="auto"`` *(default)*: uses ``onceover_kumo`` specification
      discovery when the add-on is installed, its model weights are already
      downloaded, and the table is eligible ($p \\le 500$). Otherwise it
      falls back to the pure-``mboostrs`` pipeline below, with a
      ``RuntimeWarning`` and the reason recorded in
      ``model.surrogate_note``; ``model.surrogate_used`` states which route
      ran. ``"auto"`` never downloads weights and touches no network.
    - ``surrogate="none"``: pure-``mboostrs`` 4-stage pipeline
      (auto-typed 1D main effects, empirical Stage-1 ARD weights,
      OOF-residual screened pairs, ARD Matérn-3/2 ``brad``, and CV-gated
      residual ``btree``). The same call gives the same model whatever else
      is installed, and touches no network.
    - ``surrogate="kumo"``: requires ``onceover_kumo`` and runs
      ``discover_dgp_spec`` to construct ``main -> pairs -> surface -> tree``.
      This explicit request downloads the model weights on first use.
    - ``surrogate=<KumoModel or DgpSpec>``: reuses an already-loaded Kumo model
      or pre-computed DGP specification directly.

    ``family=GaussianLSS()`` or ``GammaLSS()`` (or ``"gaussianlss"``,
    ``"gammalss"``) fits the mean and the spread and returns a
    :class:`~mboostrs.double_model.DoubleModel`. The mean is an ``autofit``
    with ``Gaussian`` or ``GammaReg``. The spread is an ``autofit`` with
    ``GammaReg`` on the mean's out-of-fold squared residuals (Gaussian) or
    unit deviances (Gamma). Each weighted mean refit replays the stages
    kept by the initial mean search. The spread search runs again until
    both select the same terms twice in a row or three spread searches
    have run. The spread search uses the same stage controls and learns
    from rows with out-of-fold predictions. The surrogate guides the mean
    search. A Kumo predictor can also supply the spread targets. It predicts
    quantiles in five folds, with each assessment fold excluded from the
    context. If the bands pass the coverage check, a Gamma regression fits
    their squared widths on the relevant scale.

    For positive responses, ``family="lognormallss"`` fits both models on
    the log scale. ``StudentTLSS()`` profiles a constant degrees of freedom
    and ``NBinomialLSS()`` models the spread of counts. ``family="auto_lss"``
    compares candidates by held-out log-likelihood on the original response
    scale. When the shortlist mixes count and continuous distributions, it
    compares them by CRPS. Heavy tails in calibrated Kumo quantiles or
    standardized residuals add the Student-t candidate.

    A distributional fit defaults to ``joint_refit="reml"``. If a term
    cannot be fitted by REML, the joint fit uses boosting. Select boosting
    directly with ``joint_refit="boosting"``. Cross-validation fits both
    procedures within each training fold and keeps the joint fit only if
    its held-out negative log-likelihood is lower. Set ``joint_refit="none"``
    to use the double model directly.

    ``weights=`` takes one non-negative weight per row of ``data``. Every fit
    uses them: the family probes, every stage, and each fold's fit, as
    ``staged(weights=...)`` does. Held-out scores (the family comparison and
    the stage gates) are weighted means, and the residual screens that propose
    pairs and the radial surface's ARD weights use weighted correlations. Two
    steps cannot take weights and read only the rows with a positive weight:
    the interaction radar and, on the Kumo route, ``discover_dgp_spec``. A row
    with weight zero takes no part in the fit. ``refit`` on new rows needs
    weights for those rows (or ``weights=None``). ``copula=True`` is refused
    with weights, because its warp ranks the rows without them. Sampling
    weights make the fit describe the population, but the fit's intervals
    still treat rows as sampled one by one; for a survey with strata and
    clusters, take design-based standard errors from :func:`survey_mean`
    and :func:`survey_regression`.

    ``candidates`` limits the predictor columns and ``mandatory_terms`` retains
    specified main effects. ``forbidden_pairs`` excludes joint terms over named
    pairs. ``heredity="strong"`` requires main effects for all columns in an
    interaction, and ``"weak"`` requires one. Give each rule as a mapping
    keyed by ``"mu"`` and ``"sigma"`` to constrain distributional searches.

    Missing predictor values are imputed (``na_action="impute"`` in the
    stages): a column missing in training is filled at its training median
    with a missing-value indicator term. A column that was complete in
    training carries the median fill alone, so predicting rows in which it
    is missing -- deployment missingness the fit never saw -- fills those
    rows at the training median and emits a ``MissingnessWarning`` naming
    the column and the missing fraction. That fill does not use a proxy
    column for the missing values; fill them yourself before predicting, or
    refit on data in which the column is sometimes missing.

    The returned model's ``cv_risk`` is conditional on the specification the
    search discovered using all labels, so it is optimistic as an estimate of
    predictive performance; ``autofit`` warns about this on every call and
    records the caveat in ``model.cv_risk_note``. Do not compare ``cv_risk``
    against honest cross-validation or use it to weight an ensemble: use
    nested cross-validation (rerun the whole ``autofit`` search inside each
    outer fold) or an untouched holdout for an honest estimate.

    ``budget_seconds`` bounds the optional stages, cooperatively: it is
    checked between stages, never inside one, and the main stage and the
    family-selection probes always run, as ``discover`` always fits its
    final model. An optional stage (pairs, surface, tree) that would start
    after the budget is spent is recorded in ``model.stages`` with status
    ``"skipped"`` and the budget in its note, a ``RuntimeWarning`` names
    what was skipped, ``model.budget_note`` records it, and the model fitted
    so far is returned as the partial result. It is not a hard timeout: a
    stage already running, the main stage, family selection and surrogate
    specification discovery are not interrupted, so a wide table's main
    stage can still take longer than the budget. ``None`` (the default)
    runs every stage. ``progress`` is a callable receiving one dict per
    event -- ``{"stage", "status", "elapsed_seconds", "budget_seconds"}``,
    with ``n`` and ``p`` on the setup event and ``seconds``/``cv_risk`` on a
    finished stage -- so a long fit can log which stage is consuming the
    time instead of running silent. With a distributional (LSS) family the
    optional step is the comparison with a joint refit, which fits the whole
    double model again in every outer fold. Under a budget, the double model for a
    named family is fitted first; the budget is checked before each fold, and when
    it is spent the double model is returned and ``model.joint_refit["note"]``
    says how many folds had run. ``joint_refit="none"`` skips the comparison
    altogether. The family comparison of ``family="auto_lss"`` always runs.

    Each stage picks its number of steps by predicting its held-out folds at a
    grid of steps, all in one pass. Setting the environment variable
    ``MBOOSTRS_SLOW_STAGE_SCORING=1`` predicts them one step at a time instead,
    which is slower and gives the same result up to rounding; it is there to
    check that.
    """
    from mboostrs._constraints import map_autofit_rules

    raw_df = _to_polars(data)
    _refuse_survival_target(target, raw_df.columns)
    _check_stage_options(radial_kernel=radial_kernel, tree_maxdepth=tree_maxdepth,
                         max_pairs=max_pairs, max_mstop=max_mstop, nu=nu)
    lss_name = lss_family_name(family)
    method = _joint_refit_method(joint_refit, lss_name)
    if target not in raw_df.columns:
        raise KeyError(f"Target column {target!r} not found in data.")
    _validate_target_values(raw_df, target, "autofit()")
    weights = _autofit_weights(weights, raw_df.height, copula)
    constraints = _autofit_rules_by_parameter(
        raw_df, target, lss_name, candidates=candidates, mandatory_terms=mandatory_terms,
        heredity=heredity, forbidden_pairs=forbidden_pairs)

    leakage = _target_identity_note(raw_df, target, candidates)
    if leakage is not None:
        warnings.warn(f"autofit: {leakage}", RuntimeWarning, stacklevel=2)

    budget = _StageBudget(budget_seconds, progress)
    budget.event("setup", "started", n=raw_df.height, p=raw_df.width - 1)
    if lss_name is not None:
        from mboostrs._double_search import search_double_model

        return budget.finish(search_double_model(
            raw_df, target, family=family, name=lss_name, weights=weights, folds=folds, groups=groups,
            time=time, seed=seed, surrogate=surrogate, copula=copula, method=method, constraints=constraints,
            options=dict(radial_kernel=radial_kernel, include_radial=include_radial,
                         include_tree=include_tree, tree_maxdepth=tree_maxdepth,
                         max_pairs=max_pairs, max_mstop=max_mstop, nu=nu, gate=gate,
                         retain_fold_models=retain_fold_models),
            budget=budget))

    # Screening before the folds (term typing, interaction radar, surrogate
    # specification) sees the target warped on all rows; the fitted stages warp
    # inside staged(), with a separate warp per fold.
    screen_df = raw_df
    if copula:
        _check_copula_inputs(raw_df, target, family)
        y_all = raw_df[target].cast(pl.Float64).to_numpy()
        screen_df = raw_df.with_columns(
            pl.Series(target, _fit_target_warp(y_all).forward(y_all))
        )
        family = Gaussian()

    raw_groups = _normalize_groups(groups, raw_df.columns, target)
    raw_time = _validate_time_col(time, raw_df.columns, target)

    # Sanitize column names transparently inside transform so raw test frames work directly
    col_map = _build_col_sanitizer(raw_df.columns)
    mean_rules = constraints.get("mu")
    mapped_rules = map_autofit_rules(mean_rules, col_map) if mean_rules else None
    needs_rename = any(k != v for k, v in col_map.items())
    s_target = col_map[target]
    s_groups = tuple(col_map[g] for g in raw_groups)
    s_time = col_map[raw_time] if raw_time is not None else None

    _sanitize_tf = _SanitizeColumns(col_map, needs_rename, s_time)

    # Fast path: user already passed a DgpSpec object
    if (
        not isinstance(surrogate, str)
        and hasattr(surrogate, "to_mboostrs_formula")
        and hasattr(surrogate, "apply_transforms")
    ):
        m_spec = staged.from_spec(
            raw_df,
            surrogate,
            family=family,
            folds=folds,
            groups=s_groups or None,
            time=s_time,
            seed=seed,
            radial_kernel=radial_kernel,
            include_radial=include_radial,
            include_tree=include_tree,
            tree_maxdepth=tree_maxdepth,
            max_mstop=max_mstop,
            nu=nu,
            gate=gate,
            pre_transform=_sanitize_tf,
            surrogate_used="kumo",
            retain_fold_models=retain_fold_models,
            copula=copula,
            weights=weights,
            _search_rules=mapped_rules,
            _max_pairs=max_pairs if max_pairs != 6 or mapped_rules is not None else None,
            _budget=budget,
        )
        m_spec.search_constraints = mean_rules
        m_spec.leakage_note = leakage
        return _attach_shape_note(budget.finish(m_spec), family)

    # Check if we should run Kumo surrogate discovery
    want_kumo = (
        (isinstance(surrogate, str) and surrogate.strip().lower() in ("auto", "kumo"))
        or hasattr(surrogate, "discover_dgp_spec")
    )
    require_kumo = (
        (isinstance(surrogate, str) and surrogate.strip().lower() == "kumo")
        or hasattr(surrogate, "discover_dgp_spec")
    )

    if isinstance(surrogate, str) and surrogate.strip().lower() not in ("auto", "kumo", "none"):
        raise ValueError(
            f"surrogate must be 'auto', 'kumo', 'none', a KumoModel, or a DgpSpec; got {surrogate!r}"
        )

    fallback: str | None = None
    if want_kumo:
        p = raw_df.width - 1
        kumo_model = None
        if hasattr(surrogate, "discover_dgp_spec"):
            kumo_model = surrogate
        else:
            from mboostrs._surrogate_evidence import SurrogateUnavailable, load_kumo_model

            try:
                kumo_model = load_kumo_model("kumo" if require_kumo else "auto")
            except SurrogateUnavailable as exc:
                if require_kumo:
                    raise ImportError(
                        "surrogate='kumo' requires `onceover_kumo` to be installed."
                    ) from exc
                fallback = exc.reason

        if kumo_model is not None:
            if p > 500:
                if require_kumo:
                    raise ValueError(
                        f"Kumo surrogate supports at most 500 features (got p={p}); "
                        f"use surrogate='none' or surrogate='auto'."
                    )
                fallback = f"the table has {p} features and the Kumo route takes at most 500"
            else:
                try:
                    san_df = _sanitize_tf(screen_df)
                    is_auto_fam = isinstance(family, str) and family.strip().lower() == "auto"
                    fam, _, target_fn = _infer_family_and_target(san_df, s_target, family)
                    fam_ev: FamilySelectionEvidence | None = None
                    if is_auto_fam and type(fam).__name__ != "Binomial":
                        df_probe = _prepare_clean_frame(san_df, s_target)
                        n_folds_int = (
                            folds.weights.shape[1] if isinstance(folds, FoldScheme) else int(folds)
                        )
                        c_str, t_map, _, _ = _build_pure_main_terms(
                            df_probe, s_target, n_folds=n_folds_int, group_cols=s_groups
                        )
                        if mapped_rules and mapped_rules["candidates"] is not None:
                            t_map = {col: term for col, term in t_map.items() if col in mapped_rules["candidates"]}
                        if t_map:
                            _probe_tf = _ThenAsLevels(_sanitize_tf, tuple(c_str))

                            budget.event("family_selection", "started")
                            fam, fam_ev, _ = _select_family_auto(
                                raw_df,
                                s_target,
                                " + ".join(t_map.values()),
                                folds=folds,
                                groups=s_groups,
                                time_col=s_time,
                                seed=seed,
                                nu=nu,
                                probe_max_mstop=min(max_mstop, 600),
                                transform=_probe_tf,
                                weights=weights,
                            )
                            budget.event("family_selection", "finished",
                                         family=type(fam).__name__)

                    spec_df = target_fn(san_df) if target_fn is not None else san_df
                    if weights is not None:
                        # Kumo reads rows without weights; zero-weight rows are left out.
                        spec_df = spec_df.filter(pl.Series(weights > 0.0))
                    if s_groups:
                        spec_df = spec_df.drop([g for g in s_groups if g in spec_df.columns])
                    spec_df = _prepare_clean_frame(spec_df, s_target)
                    if mapped_rules and mapped_rules["candidates"] is not None:
                        spec_df = spec_df.select(
                            [col for col in spec_df.columns if col == s_target or col in mapped_rules["candidates"]])
                    fam_name = type(fam).__name__
                    if fam_name in ("Poisson", "NBinomial"):
                        spec_df = spec_df.with_columns(
                            (pl.col(s_target).cast(pl.Float64).clip(0.0, None) + 1.0).log().alias(s_target)
                        )
                    elif fam_name == "GammaReg":
                        spec_df = spec_df.with_columns(
                            pl.col(s_target).cast(pl.Float64).clip(1e-8, None).log().alias(s_target)
                        )
                    else:
                        spec_df = spec_df.with_columns(pl.col(s_target).cast(pl.Float64))
                    budget.event("surrogate_discovery", "started",
                                 n=spec_df.height, p=spec_df.width - 1)
                    dgp_spec = kumo_model.discover_dgp_spec(spec_df, s_target, seed=seed)
                    budget.event("surrogate_discovery", "finished")
                    m_kumo = staged.from_spec(
                        raw_df,
                        dgp_spec,
                        family=fam,
                        folds=folds,
                        groups=s_groups or None,
                        time=s_time,
                        seed=seed,
                        radial_kernel=radial_kernel,
                        include_radial=include_radial,
                        include_tree=include_tree,
                        tree_maxdepth=tree_maxdepth,
                        max_mstop=max_mstop,
                        nu=nu,
                        gate=gate,
                        pre_transform=_sanitize_tf,
                        surrogate_used="kumo",
                        family_evidence=fam_ev,
                        retain_fold_models=retain_fold_models,
                        copula=copula,
                        weights=weights,
                        _search_rules=mapped_rules,
                        _max_pairs=max_pairs if max_pairs != 6 or mapped_rules is not None else None,
                        _budget=budget,
                    )
                    m_kumo.search_constraints = mean_rules
                    # discover_dgp_spec read every row, the response included.
                    m_kumo.selection_choices = _autofit_selection_choices(fam_ev, (), kumo=True)
                    m_kumo.leakage_note = leakage
                    return _attach_shape_note(budget.finish(m_kumo), family)
                except (OSError, *_RECOVERABLE_STAGE_ERRORS) as exc:
                    if require_kumo:
                        raise
                    fallback = f"the Kumo route failed ({type(exc).__name__}: {exc})"

    m_pure = _pure_mboostrs_autofit(
        raw_df,
        s_target,
        family=family,
        folds=folds,
        groups=s_groups,
        time_col=s_time,
        seed=seed,
        radial_kernel=radial_kernel,
        include_radial=include_radial,
        include_tree=include_tree,
        tree_maxdepth=tree_maxdepth,
        max_pairs=max_pairs,
        max_mstop=max_mstop,
        nu=nu,
        gate=gate,
        pre_transform=_sanitize_tf,
        retain_fold_models=retain_fold_models,
        copula=copula,
        screen_df=screen_df,
        weights=weights,
        search_rules=mapped_rules,
        budget=budget,
    )
    budget.finish(m_pure)
    m_pure.search_constraints = mean_rules
    m_pure.surrogate_note = (
        f"Kumo not used: {fallback}; the mboostrs route was fitted" if fallback else None)
    if fallback:
        warnings.warn(
            f"autofit(surrogate='auto'): Kumo not used: {fallback}; fitting the "
            f"mboostrs route instead. Pass surrogate='kumo' to raise the error, "
            f"or surrogate='none' to choose the mboostrs route directly.",
            RuntimeWarning, stacklevel=4)
    m_pure.leakage_note = leakage
    return _attach_shape_note(m_pure, family)
