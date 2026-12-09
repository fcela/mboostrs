"""Immutable fluent staged boosting (`mboostrs.staged`) and automatic fitting (`mboostrs.autofit`).

Component-wise boosting selects one base learner per iteration by in-sample
gradient SSE reduction, which favors high-degree-of-freedom learners (`brad`,
`btree`, tensor interactions) over smooth main effects (`bbs`, `bols`) when
mixed into a single formula. Staged boosting eliminates that selection bias by
chaining specifications sequentially on the link scale via exact fold-local
out-of-fold (OOF) offsets:

.. math::

    \\eta(X) = \\eta_0 + f_1(X) + f_2(X) + \\dots + f_S(X)

Each stage tunes its own stopping iteration ``mstop`` honestly on fold-local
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

    m = mb.autofit(train, "charges", folds=5)                # surrogate="auto"
    m = mb.autofit(train, "charges", surrogate="none")       # pure mboostrs (CPU)
    m = mb.autofit(train, "charges", surrogate="kumo")       # Kumo DGP spec -> 4 stages
    preds = m.predict(test)
    m.decompose(test)                                        # per-row stage attribution
"""
from __future__ import annotations

import importlib
import math
import re
import time as _time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from mboostrs._control import BoostControl
from mboostrs.families import (
    Binomial,
    Expectile,
    GammaReg,
    Gaussian,
    Huber,
    Laplace,
    NBinomial,
    Poisson,
    Quantile,
)
from mboostrs.folds import FoldScheme, grouped_folds, rolling_folds
from mboostrs.gamboost import gamboost
from mboostrs.learners import Buser

_gm = importlib.import_module("mboostrs.gamboost")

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
) -> float:
    """Exact weighted mean family loss over every judged ``(fold, val_idx)`` entry."""
    ys = [y[va] for _, va in splits]
    etas = [fold_eta[k, va] for k, (_, va) in enumerate(splits)]
    y_cat = np.concatenate(ys)
    eta_cat = np.concatenate(etas)
    w_cat = None if weights is None else np.concatenate([weights[va] for _, va in splits])
    return _family_loss(y_cat, eta_cat, family, w_cat)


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
}

_UNSUPPORTED_FAMILIES = ("Multinomial", "PropOdds", "LSS")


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
    if any(tok in cname for tok in _UNSUPPORTED_FAMILIES):
        raise ValueError(
            f"staged() supports scalar-link families only; {cname} requires "
            f"matrix or multi-parameter offsets."
        )
    return fam


def _infer_family_and_target(
    df: pl.DataFrame, target: str, family: str | Any
) -> tuple[Any, str | None, Callable[[pl.DataFrame], pl.DataFrame] | None]:
    """Resolve `family='auto'` and optional binary label recoding to 0/1."""
    col = df[target]
    dt = col.dtype
    if isinstance(family, str) and family.strip().lower() == "auto":
        non_null = col.drop_nulls()
        n_uniq = non_null.n_unique()
        if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Enum, pl.Boolean):
            if n_uniq == 2:
                fam = Binomial()
            else:
                raise ValueError(
                    f"Target {target!r} has {n_uniq} categorical levels; "
                    f"staged()/autofit() currently supports scalar-link regression and binary targets."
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

            def _recode_str(frame: pl.DataFrame, _t=target, _pos=pos_label) -> pl.DataFrame:
                if _t not in frame.columns:
                    return frame
                return frame.with_columns((pl.col(_t).cast(pl.Utf8) == _pos).cast(pl.Int64).alias(_t))

            target_fn = _recode_str
        elif dt == pl.Boolean:
            pos_label = "True"

            def _recode_bool(frame: pl.DataFrame, _t=target) -> pl.DataFrame:
                if _t not in frame.columns:
                    return frame
                return frame.with_columns(pl.col(_t).cast(pl.Int64).alias(_t))

            target_fn = _recode_bool
        else:
            vals = sorted(col.drop_nulls().cast(pl.Float64).unique().to_list())
            if vals != [0.0, 1.0] and len(vals) == 2:
                pos_val = vals[1]
                pos_label = str(pos_val)

                def _recode_num(frame: pl.DataFrame, _t=target, _pv=pos_val) -> pl.DataFrame:
                    if _t not in frame.columns:
                        return frame
                    return frame.with_columns((pl.col(_t).cast(pl.Float64) == _pv).cast(pl.Int64).alias(_t))

                target_fn = _recode_num
            else:
                pos_label = "1"
    return fam, pos_label, target_fn


def _family_loss(
    y: np.ndarray,
    eta: np.ndarray,
    family: Any,
    weights: np.ndarray | None = None,
) -> float:
    """Exact mean family loss matching mboostrs' link conventions."""
    cname = type(family).__name__
    y = np.asarray(y, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    if cname in ("Gaussian", "GaussReg"):
        losses = (y - eta) ** 2
    elif cname == "Binomial":
        yt = 2.0 * y - 1.0
        losses = np.logaddexp(0.0, -2.0 * yt * eta)
    elif cname == "Poisson":
        ec = np.clip(eta, -25.0, 25.0)
        losses = np.exp(ec) - y * eta
    elif cname == "GammaReg":
        ec = np.clip(-eta, -25.0, 25.0)
        losses = eta + y * np.exp(ec)
    elif cname == "NBinomial":
        ec = np.clip(eta, -20.0, 20.0)
        mu = np.exp(ec)
        # Profile negative binomial size via method-of-moments so NLL decreases
        # smoothly as mu approaches E[y|x] and stays strictly proper across stages.
        mean_mu = float(np.mean(mu))
        mean_mu2 = float(np.mean(mu * mu))
        excess = float(np.mean((y - mu) ** 2)) - mean_mu
        size = float(np.clip(mean_mu2 / max(excess, 1e-3 * max(mean_mu2, 1e-6)), 0.05, 1e4))
        losses = -(
            _gammaln(y + size)
            - _gammaln(size)
            - _gammaln(y + 1.0)
            + size * np.log(size / (size + mu))
            + y * np.log(np.maximum(mu, 1e-15) / (size + mu))
        )
    elif cname == "Laplace":
        losses = np.abs(y - eta)
    elif cname == "Huber":
        d = float(getattr(family, "delta", None) or getattr(family, "d", None) or 1.0)
        r = np.abs(y - eta)
        losses = np.where(r <= d, 0.5 * r * r, d * (r - 0.5 * d))
    elif cname == "Quantile":
        tau = float(getattr(family, "tau", 0.5))
        r = y - eta
        losses = np.where(r >= 0.0, tau * r, (tau - 1.0) * r)
    elif cname == "Expectile":
        tau = float(getattr(family, "tau", 0.5))
        r = y - eta
        losses = np.where(r >= 0.0, tau * r * r, (1.0 - tau) * r * r)
    else:
        mu = np.asarray(_gm._inverse_link(eta, family), dtype=np.float64)
        losses = (y - mu) ** 2

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        return float(np.sum(w * losses) / max(float(np.sum(w)), 1e-12))
    return float(np.mean(losses))


def _null_offset(
    y: np.ndarray,
    family: Any,
    weights: np.ndarray | None = None,
) -> float:
    """Exact Stage-0 intercept on the family's link scale."""
    cname = type(family).__name__
    y = np.asarray(y, dtype=np.float64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    mean_y = (
        float(np.mean(y))
        if w is None
        else float(np.sum(w * y) / max(float(np.sum(w)), 1e-12))
    )
    if cname in ("Gaussian", "GaussReg", "Huber"):
        return mean_y
    if cname == "Binomial":
        p = float(np.clip(mean_y, 1e-6, 1.0 - 1e-6))
        return 0.5 * math.log(p / (1.0 - p))
    if cname in ("Poisson", "GammaReg", "NBinomial"):
        return math.log(max(mean_y, 1e-8))
    if cname == "Laplace":
        return float(np.median(y))
    if cname == "Quantile":
        tau = float(getattr(family, "tau", 0.5))
        return float(np.quantile(y, tau))
    return mean_y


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
    can_batch = (
        store is not None
        and not any(isinstance(spec, Buser) for spec in model._learners_spec)
    )
    if can_batch:
        try:
            x_data, by_data = model._replay_slices(
                _gm._replay_transforms(model, newdata, unseen_levels)
            )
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


@dataclass(frozen=True)
class FittedStage:
    """Immutable record of one completed (kept or skipped) boosting stage."""

    spec: StageSpec
    status: str  # "kept" | "skipped"
    mstop: int
    cv_risk: float
    prev_cv_risk: float
    delta_cv_pct: float
    seconds: float
    model: Any | None = None
    equidistant_fallback: bool = False
    note: str = ""
    fold_models: tuple[Any, ...] = field(default=(), repr=False, compare=False)


class StagedBoostModel:
    """Immutable multi-stage boosted model with exact fold-local OOF CV.

    Every :meth:`boost` call returns a new :class:`StagedBoostModel` leaving the
    receiver unchanged, so branching and notebook re-runs are safe.
    """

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
        _raw_data: pl.DataFrame | None = None,
        _data: pl.DataFrame | None = None,
        _y: np.ndarray | None = None,
        _weights: np.ndarray | None = None,
        _fold_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
        _eta_full: np.ndarray | None = None,
        _fold_eta: np.ndarray | None = None,
        _fold_null_offsets: np.ndarray | None = None,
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

        self._raw_data = _raw_data
        self._data = _data
        self._y = _y
        self._weights = _weights
        self._fold_splits = _fold_splits
        self._eta_full = _eta_full
        self._fold_eta = _fold_eta
        self._fold_null_offsets = _fold_null_offsets
        self._frozen = _frozen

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
    def recipe(self) -> list[StageSpec]:
        """Pure declarative stage specs reusable across datasets or CV splits."""
        return [s.spec for s in self.stages]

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
        )
        m.positive_label = self.positive_label
        m.surrogate_used = self.surrogate_used
        m.surrogate_spec = self.surrogate_spec
        m.family_evidence = self.family_evidence
        m.copula_warp = self.copula_warp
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
        return StagedBoostModel(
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
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=None,
            _fold_null_offsets=self._fold_null_offsets,
            _frozen=True if len(prefix_stages) < len(self.stages) else self._frozen,
        )

    def freeze(self) -> StagedBoostModel:
        """Drop training data and fold offset caches for lightweight inference/storage."""
        clean_stages = tuple(
            FittedStage(
                spec=s.spec,
                status=s.status,
                mstop=s.mstop,
                cv_risk=s.cv_risk,
                prev_cv_risk=s.prev_cv_risk,
                delta_cv_pct=s.delta_cv_pct,
                seconds=s.seconds,
                model=s.model,
                equidistant_fallback=s.equidistant_fallback,
                note=s.note,
                fold_models=(),
            )
            for s in self.stages
        )
        return StagedBoostModel(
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
            _frozen=True,
        )

    def refit(
        self,
        new_data: Any,
        *,
        weights: np.ndarray | None = None,
    ) -> StagedBoostModel:
        """Replay this model's stage recipe cleanly on a new training dataset."""
        m = staged(
            new_data,
            self.target,
            family=self.family,
            folds=self.folds,
            groups=self.groups or None,
            time=self.time,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            weights=weights,
            transform=self.transform,
            retain_fold_models=self.retain_fold_models,
        )
        m.positive_label = self.positive_label
        m.surrogate_used = self.surrogate_used
        m.surrogate_spec = self.surrogate_spec
        m.family_evidence = self.family_evidence
        m.copula_warp = self.copula_warp
        for s in self.stages:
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
            )
        return m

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
    ) -> StagedBoostModel:
        """Add one boosting stage on top of the current model's fold-local OOF offsets.

        Returns a new :class:`StagedBoostModel`; the receiver is not mutated.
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

        spec = StageSpec(
            name=stage_name,
            rhs=rhs,
            mstop=mstop,
            start_mstop=start_mstop,
            max_mstop=max_mstop,
            nu=nu,
            gate=gate,
            env=dict(env) if env is not None else None,
        )

        data = self._data
        y = self._y
        weights = self._weights
        splits = self._fold_splits
        fold_eta = self._fold_eta
        eta_full = self._eta_full

        prev_cv_risk = _eval_splits_loss(y, fold_eta, splits, self.family, weights)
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
                        control=BoostControl(chosen_m, nu, "inbag", False),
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
            for k, (tr_idx, _) in enumerate(splits):
                w_tr = None if weights is None else weights[tr_idx]
                mk = gamboost(
                    used_formula,
                    data[tr_idx.tolist()],
                    family=self.family,
                    control=BoostControl(chosen_m, nu, "inbag", False),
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
            cur_cv_risk = _eval_splits_loss(y, new_fold_eta, splits, self.family, weights)
            delta_pct = (cur_cv_risk - prev_cv_risk) / max(abs(prev_cv_risk), 1e-12) * 100.0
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
            )
            return self._with_stage(fs, new_eta_full, new_fold_eta)

        # CV-tuned stage with exact fold-local OOF offsets & warm horizon doubling
        min_gain = 0.002
        use_gate = gate is not None and gate is not False
        if isinstance(gate, (int, float)):
            min_gain = float(gate)
        elif gate not in ("cv", None, False):
            raise ValueError(f"gate must be 'cv', a float min_gain, or None; got {gate!r}")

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
                        data[tr_idx.tolist()],
                        family=self.family,
                        control=BoostControl(cur_max, nu, "inbag", False),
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
            y_chunks = [y[va_idx] for _, va_idx in splits]
            w_chunks = None if weights is None else [weights[va_idx] for _, va_idx in splits]
            y_cat = np.concatenate(y_chunks)
            w_cat = None if w_chunks is None else np.concatenate(w_chunks)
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
            oof_grid = np.concatenate(eta_chunks, axis=1)
            risks = np.array(
                [_family_loss(y_cat, oof_grid[i], self.family, w_cat) for i in range(len(positions))],
                dtype=np.float64,
            )
            best_pos_idx = int(np.argmin(risks[1:])) + 1
            return int(positions[best_pos_idx]), float(risks[best_pos_idx])

        best_m, best_risk = score_horizon(fold_models, cur_max)

        while cur_max < max_mstop and best_m >= int(0.85 * cur_max):
            if best_risk >= prev_cv_risk:
                break
            prev_best_risk = best_risk
            next_max = min(cur_max * 2, int(max_mstop))
            fold_models = [mk.continue_to(next_max) for mk in fold_models]
            cur_max = next_max
            cand_m, cand_risk = score_horizon(fold_models, cur_max)
            rel_imp = (prev_best_risk - cand_risk) / max(abs(prev_best_risk), 1e-12)
            best_m, best_risk = cand_m, cand_risk
            min_double_imp = 1e-3 if cur_max >= 800 else 1e-4
            if rel_imp < min_double_imp:
                break

        rel_gain = (prev_cv_risk - best_risk) / max(abs(prev_cv_risk), 1e-12)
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
            control=BoostControl(best_m, nu, "inbag", False),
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
        return self._with_stage(fs, new_eta_full, new_fold_eta)

    def _with_stage(
        self,
        stage: FittedStage,
        eta_full: np.ndarray,
        fold_eta: np.ndarray,
    ) -> StagedBoostModel:
        return StagedBoostModel(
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
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
            _fold_null_offsets=self._fold_null_offsets,
            _frozen=False,
        )

    # ----- Inference, decomposition, residuals & summary -----

    def _prepare_newdata(self, newdata: Any) -> pl.DataFrame:
        df = _to_polars(newdata)
        if self.transform is not None:
            df = self.transform(df)
        return _prepare_clean_frame(df, self.target if self.target in df.columns else None)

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
        if self.copula_warp is not None:
            cols["prediction"] = np.asarray(self.copula_warp.inverse(eta), dtype=np.float64)
        else:
            cols["prediction"] = np.asarray(_gm._inverse_link(eta, self.family), dtype=np.float64)
        return pl.DataFrame(cols)

    def predict(self, newdata: Any, *, type: str = "response") -> np.ndarray:
        """Predict on ``newdata`` (automatically replaying ``transform=`` if attached)."""
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response' or 'link', got {type!r}")
        dec = self.decompose(newdata)
        return dec["prediction" if type == "response" else "eta"].to_numpy()

    def predict_uncertainty(
        self,
        newdata: Any,
        *,
        level: float = 0.9,
        method: str = "auto",
        aleatoric: str = "homoscedastic",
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

    def predict_cov(
        self,
        newdata: Any,
        *,
        method: str = "auto",
        corrected: bool = True,
        include_aleatoric: bool = False,
        aleatoric: str = "homoscedastic",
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

    def oof_predictions(self, *, type: str = "response") -> np.ndarray:
        """Out-of-fold training predictions from the active stage chain.

        For rolling-origin folds (``time=``), rows in the initial training
        window that were never held out carry ``NaN``.
        """
        if self._fold_eta is None or self._fold_splits is None or self._y is None:
            raise RuntimeError("OOF predictions unavailable on a frozen or sliced model.")
        oof_eta = _oof_eta_from_splits(self._fold_eta, self._fold_splits, self._y.shape[0])
        if type == "link":
            return oof_eta
        if type == "response":
            out = np.full_like(oof_eta, np.nan)
            fin = np.isfinite(oof_eta)
            if np.any(fin):
                if self.copula_warp is not None:
                    out[fin] = np.asarray(self.copula_warp.inverse(oof_eta[fin]), dtype=np.float64)
                else:
                    out[fin] = np.asarray(_gm._inverse_link(oof_eta[fin], self.family), dtype=np.float64)
            return out
        raise ValueError(f"type must be 'response' or 'link', got {type!r}")

    def residuals(
        self,
        newdata: Any | None = None,
        *,
        type: str = "response",
        oof: bool = False,
    ) -> np.ndarray:
        """Residuals ``y - pred`` on training data (in-sample or OOF) or ``newdata``."""
        if newdata is None:
            if self._y is None or self._eta_full is None:
                raise RuntimeError("Training data was dropped by .freeze(); pass newdata= explicitly.")
            y = self._y
            eta = self.oof_predictions(type="link") if oof else self._eta_full
            mu = np.full_like(eta, np.nan)
            fin = np.isfinite(eta)
            if np.any(fin):
                mu[fin] = np.asarray(_gm._inverse_link(eta[fin], self.family), dtype=np.float64)
        else:
            df = self._prepare_newdata(newdata)
            y = df[self.target].cast(pl.Float64).to_numpy()
            dec = self.decompose(newdata)
            mu = dec["prediction"].to_numpy()
            eta = dec["eta"].to_numpy()
        if type == "response":
            return y - mu
        if type == "link":
            return y - eta
        raise ValueError(f"type must be 'response' or 'link', got {type!r}")

    def stage_shares(self, newdata: Any | None = None) -> dict[str, float]:
        """Fraction of total link-predictor variance contributed by each stage."""
        df = self._raw_data if newdata is None else newdata
        if df is None:
            return {s.spec.name: 0.0 for s in self.stages}
        dec = self.decompose(df)
        vars_map = {s.spec.name: float(np.var(dec[s.spec.name].to_numpy())) for s in self.stages}
        total = sum(vars_map.values())
        if total <= 1e-15:
            return {k: 0.0 for k in vars_map}
        return {k: v / total for k, v in vars_map.items()}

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
        lines = [
            header,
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
        extra = ""
        if fam_name in ("Gaussian", "GaussReg"):
            extra = f" | CV RMSE: {math.sqrt(max(self.cv_risk, 0.0)):.4g}"
        lines.append(
            f"Active stages: {len(self.active_stages)}/{len(self.stages)} | "
            f"Final CV risk: {self.cv_risk:.4g}{extra}"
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
    is_binary: bool = False,
    seed: int = 0,
) -> tuple[list[tuple[str, str, dict[str, Any] | None]], dict[str, float]]:
    """Decompose a DGP specification (e.g. ``onceover_kumo.DgpSpec``) into stages."""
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
    pair_terms = [t for t in _split_top_level_terms(f_ga2m) if t not in main_set]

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
    ) -> StagedBoostModel:
        raw_df = _to_polars(data)
        df_t = transform(raw_df) if transform is not None else raw_df
        fam, pos_label, target_fn = _infer_family_and_target(df_t, target, family)
        norm_groups = _normalize_groups(groups, df_t.columns, target)
        time_col = _validate_time_col(time, df_t.columns, target)

        if target_fn is not None:
            prev_tf = transform

            def _combined_tf(frame: pl.DataFrame, _p=prev_tf, _t=target_fn) -> pl.DataFrame:
                out = _p(frame) if _p is not None else frame
                return _t(out)

            transform = _combined_tf
            df_t = target_fn(df_t)

        if time_col is not None:
            _, parsed_str_time = _parse_time_series(df_t[time_col])
            if parsed_str_time:
                prev_tf_t = transform

                def _time_parse_tf(
                    frame: pl.DataFrame, _p=prev_tf_t, _tc=time_col
                ) -> pl.DataFrame:
                    out = _p(frame) if _p is not None else frame
                    if _tc in out.columns and out[_tc].dtype in (
                        pl.Utf8,
                        pl.String,
                        pl.Categorical,
                        pl.Enum,
                    ):
                        t_arr, _ = _parse_time_series(out[_tc])
                        t_num = t_arr.astype("datetime64[s]").astype(np.float64) / 86400.0
                        out = out.with_columns(pl.Series(_tc, t_num))
                    return out

                transform = _time_parse_tf
                df_t = _time_parse_tf(raw_df)

        clean = _prepare_clean_frame(df_t, target)
        y = clean[target].cast(pl.Float64).to_numpy()
        n = clean.height
        w = None if weights is None else np.asarray(weights, dtype=np.float64)

        fold_splits, fold_scheme, n_folds, fold_label = _resolve_fold_splits(
            df_t,
            y,
            folds=folds,
            groups=norm_groups,
            time_col=time_col,
            stratified=(type(fam).__name__ == "Binomial"),
            seed=seed,
            weights=w,
        )

        null_off = _null_offset(y, fam, w)
        eta_full = np.full(n, null_off, dtype=np.float64)
        fold_eta = np.empty((n_folds, n), dtype=np.float64)
        fold_nulls = np.empty(n_folds, dtype=np.float64)
        for k, (tr_idx, _) in enumerate(fold_splits):
            w_tr = None if w is None else w[tr_idx]
            c_k = _null_offset(y[tr_idx], fam, w_tr)
            fold_eta[k, :] = c_k
            fold_nulls[k] = c_k
        null_cv_risk = _eval_splits_loss(y, fold_eta, fold_splits, fam, w)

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
            _raw_data=raw_df,
            _data=clean,
            _y=y,
            _weights=w,
            _fold_splits=fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
            _fold_null_offsets=fold_nulls,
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
    ) -> StagedBoostModel:
        """Build and fit a CV-gated multi-stage model from a DGP specification."""
        raw_df = _to_polars(data)
        pre_df = pre_transform(raw_df) if pre_transform is not None else raw_df
        norm_groups = _normalize_groups(groups, pre_df.columns, spec.target)
        time_col = _validate_time_col(time, pre_df.columns, spec.target)

        def _spec_tf(
            frame: pl.DataFrame,
            _pre=pre_transform,
            _sp=spec,
            _grps=norm_groups,
        ) -> pl.DataFrame:
            out = _pre(frame) if _pre is not None else frame
            out = _sp.apply_transforms(out, include_indices=True)
            if _grps:
                exprs = [
                    pl.col(g).cast(pl.Utf8).fill_null("__MISSING__")
                    for g in _grps
                    if g in out.columns
                ]
                if exprs:
                    out = out.with_columns(exprs)
            return out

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
            retain_fold_models=retain_fold_models,
        )
        fam_name = type(m.family).__name__
        is_binary = fam_name == "Binomial"
        is_log_link = fam_name in ("Poisson", "NBinomial", "GammaReg")
        if is_binary or is_log_link:
            m.extrapolation = "clip"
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
        m.surrogate_used = surrogate_used
        m.surrogate_spec = spec
        m.family_evidence = family_evidence

        n = raw_df.height
        base_nu = _effective_family_nu(fam_name, nu)
        eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

        for st_name, st_rhs, st_env in stage_defs:
            if st_name == "surface":
                if is_log_link:
                    st_nu = base_nu
                    st_max = min(eff_max, 1600)
                else:
                    # Single-learner brad smoother: larger nu with proportionally fewer
                    # iterations traces the identical shrinkage path 2.5x faster.
                    st_nu = min(0.15, base_nu * 1.5) if is_binary else min(0.25, base_nu * 2.5)
                    st_max = max(200, int(round(eff_max * (base_nu / st_nu))))
            elif st_name == "tree":
                st_nu = base_nu
                st_max = min(tree_max, 1000) if (is_binary or is_log_link) else tree_max
            else:
                st_nu = base_nu
                st_max = eff_max
            try:
                m = m.boost(
                    st_rhs,
                    name=st_name,
                    max_mstop=st_max,
                    nu=st_nu,
                    gate=gate,
                    env=st_env,
                )
            except Exception:
                if st_name == "main":
                    raise
        return m


staged = _StagedEntryPoint()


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


def _gaussian_nll(y: np.ndarray, mu: np.ndarray) -> float:
    resid = y - mu
    var = max(float(np.mean(resid * resid)), 1e-12)
    return 0.5 * (math.log(2.0 * math.pi * var) + 1.0)


def _poisson_nll(y: np.ndarray, mu: np.ndarray) -> float:
    mu_c = np.maximum(mu, 1e-8)
    return float(np.mean(mu_c - y * np.log(mu_c) + _gammaln(y + 1.0)))


def _nbinomial_nll(y: np.ndarray, mu: np.ndarray) -> float:
    mu_c = np.maximum(mu, 1e-8)
    mean_mu = float(np.mean(mu_c))
    mean_mu2 = float(np.mean(mu_c * mu_c))
    excess = float(np.mean((y - mu_c) ** 2)) - mean_mu
    size = float(np.clip(mean_mu2 / max(excess, 1e-3 * max(mean_mu2, 1e-6)), 0.05, 1e4))
    return float(
        np.mean(
            -(
                _gammaln(y + size)
                - _gammaln(size)
                - _gammaln(y + 1.0)
                + size * np.log(size / (size + mu_c))
                + y * np.log(mu_c / (size + mu_c))
            )
        )
    )


def _gamma_nll(y: np.ndarray, mu: np.ndarray) -> float:
    y_c = np.maximum(y, 1e-12)
    mu_c = np.maximum(mu, 1e-12)
    # Profile Gamma shape from deviance D = 2 * mean(log(mu/y) + (y - mu)/mu)
    dev = float(np.mean(np.log(mu_c / y_c) + (y_c - mu_c) / mu_c))
    dev = max(dev, 1e-6)
    shape = float(np.clip((1.0 + math.sqrt(1.0 + 4.0 * dev / 3.0)) / (4.0 * dev), 0.1, 1e4))
    return float(
        np.mean(
            -shape * math.log(shape)
            + float(_gammaln(shape))
            + shape * np.log(mu_c)
            - (shape - 1.0) * np.log(y_c)
            + shape * (y_c / mu_c)
        )
    )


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
) -> tuple[Any, FamilySelectionEvidence | None, StagedBoostModel | None]:
    """Statistically select among Gaussian, Poisson, NBinomial, and GammaReg on shared folds.

    Returns ``(chosen_family, evidence, reusable_stage1_model)`` so pure ``autofit``
    never wastes a Stage-1 fit.
    """
    from mboostrs.autospec import NARROW_POSITIVE_CV, _large_whole_numbers

    san_df = transform(raw_df)
    y_all = san_df[s_target].cast(pl.Float64).to_numpy()
    obs = y_all[np.isfinite(y_all)]
    if obs.size < 20:
        return Gaussian(), None, None

    is_count = bool(
        np.all(obs >= 0.0)
        and np.all(obs == np.round(obs))
        and not _large_whole_numbers(obs)
    )
    is_positive = bool(np.all(obs > 0.0))
    mean_obs = float(np.mean(obs))
    cv_obs = float(np.std(obs) / mean_obs) if mean_obs > 1e-12 else 0.0
    is_wide_pos = bool(
        is_positive and not is_count and not np.all(obs <= 1.0) and cv_obs >= NARROW_POSITIVE_CV
    )

    if not (is_count or is_wide_pos):
        return (
            Gaussian(),
            FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian",),
                n_scored=int(obs.size),
                sentence="unbounded or narrow-spread response: Gaussian (no non-Gaussian probe needed)",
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
    )
    m_gauss = m_gauss.boost(main_rhs, name="main", max_mstop=probe_max_mstop, nu=nu, gate=None)
    mu_g = m_gauss.oof_predictions(type="response")
    y_vec = m_gauss._y
    assert y_vec is not None
    fin = np.isfinite(mu_g) & np.isfinite(y_vec)
    n_scored = int(np.sum(fin))
    if n_scored < 12:
        return Gaussian(), None, m_gauss

    y_s = y_vec[fin]
    mu_gs = mu_g[fin]
    resid = y_s - mu_gs
    gauss_rmse = float(np.sqrt(np.mean(resid * resid)))
    gauss_nll = _gaussian_nll(y_s, mu_gs)

    if is_count:
        # Quick underdispersion screen on Gaussian residuals (e.g. bounded ratings 3..9)
        safe_g = np.maximum(mu_gs, max(1e-3 * float(np.mean(y_s)), 1e-8))
        disp_g = float(np.mean((resid * resid) / safe_g))
        se = math.sqrt(2.0 / n_scored)
        if disp_g + 2.0 * se < 0.6:
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian",),
                n_scored=n_scored,
                dispersion=round(disp_g, 3),
                sentence=(
                    f"underdispersed whole numbers (Pearson dispersion {disp_g:.2f} < 0.60, "
                    f"SE {se:.2f} on {n_scored} OOF rows): kept Gaussian"
                ),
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
            poi_rmse = float(np.sqrt(np.mean((y_s - mu_p) ** 2)))
            poi_nll = _poisson_nll(y_s, mu_p)
            safe_p = np.maximum(mu_p, max(1e-3 * float(np.mean(y_s)), 1e-8))
            disp = float(np.mean(((y_s - mu_p) ** 2) / safe_p))
        except Exception:
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian", "Poisson"),
                n_scored=n_scored,
                dispersion=round(disp_g, 3),
                sentence="count response: Poisson probe failed; kept Gaussian",
            )
            return Gaussian(), ev, m_gauss

        if disp + 2.0 * se < 0.6:
            ev = FamilySelectionEvidence(
                chosen="Gaussian",
                candidates=("Gaussian", "Poisson"),
                n_scored=n_scored,
                dispersion=round(disp, 3),
                sentence=(
                    f"underdispersed counts (Poisson dispersion {disp:.2f} < 0.60, "
                    f"SE {se:.2f} on {n_scored} OOF rows): kept Gaussian"
                ),
            )
            return Gaussian(), ev, m_gauss

        best_fam: Any = Poisson()
        best_name = "Poisson"
        best_model = m_poi
        best_nll = poi_nll
        best_rmse = poi_rmse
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
                )
                m_nb = m_nb.boost(
                    main_rhs,
                    name="main",
                    max_mstop=min(probe_max_mstop, 2000),
                    nu=nb_nu,
                    gate=None,
                )
                mu_nb = m_nb.oof_predictions(type="response")[fin]
                if np.all(np.isfinite(mu_nb)) and np.all(mu_nb > 0.0):
                    nb_rmse = float(np.sqrt(np.mean((y_s - mu_nb) ** 2)))
                    nb_nll = _nbinomial_nll(y_s, mu_nb)
                    if math.isfinite(nb_nll) and nb_nll < best_nll:
                        best_fam = NBinomial()
                        best_name = "NBinomial"
                        best_model = m_nb
                        best_nll = nb_nll
                        best_rmse = nb_rmse
            except Exception:
                pass

        if math.isfinite(best_nll) and best_nll < gauss_nll and best_rmse <= 1.02 * max(gauss_rmse, 1e-12):
            ev = FamilySelectionEvidence(
                chosen=best_name,
                candidates=tuple(cands),
                n_scored=n_scored,
                dispersion=round(disp, 3),
                metric_name="oof_nll",
                chosen_score=round(best_nll, 4),
                baseline_score=round(gauss_nll, 4),
                sentence=(
                    f"count response (Poisson dispersion {disp:.2f}): selected {best_name} "
                    f"(OOF NLL {best_nll:.4f} vs Gaussian {gauss_nll:.4f}; "
                    f"RMSE {best_rmse:.4g} vs {gauss_rmse:.4g})"
                ),
            )
            return best_fam, ev, best_model
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=tuple(cands),
            n_scored=n_scored,
            dispersion=round(disp, 3),
            metric_name="oof_nll",
            chosen_score=round(gauss_nll, 4),
            baseline_score=round(best_nll, 4),
            sentence=(
                f"count response (Poisson dispersion {disp:.2f}): kept Gaussian over {best_name} "
                f"(OOF NLL {gauss_nll:.4f} vs {best_nll:.4f}; "
                f"RMSE {gauss_rmse:.4g} vs {best_rmse:.4g})"
            ),
        )
        return Gaussian(), ev, m_gauss

    # Wide positive continuous response: test whether spread grows with fitted mean -> GammaReg
    abs_r = np.abs(resid)
    tracks = (
        float(np.corrcoef(abs_r, mu_gs)[0, 1])
        if float(np.std(abs_r)) > 1e-12 and float(np.std(mu_gs)) > 1e-12
        else 0.0
    )
    se = 1.0 / math.sqrt(n_scored)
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
        m_gam = staged(
            raw_df,
            s_target,
            family=GammaReg(),
            folds=folds,
            groups=groups or None,
            time=time_col,
            seed=seed,
            extrapolation="clip",
            unseen_levels=unseen_policy,
            transform=transform,
        )
        m_gam = m_gam.boost(
            main_rhs,
            name="main",
            max_mstop=min(probe_max_mstop, 2000),
            nu=cand_nu,
            gate=None,
        )
        mu_c = m_gam.oof_predictions(type="response")
        mu_cs = mu_c[fin]
        if not np.all(np.isfinite(mu_cs)) or not np.all(mu_cs > 0.0):
            raise ValueError("Non-finite or non-positive GammaReg OOF predictions")
        cand_rmse = float(np.sqrt(np.mean((y_s - mu_cs) ** 2)))
        cand_nll = _gamma_nll(y_s, mu_cs)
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
    except Exception:
        ev = FamilySelectionEvidence(
            chosen="Gaussian",
            candidates=("Gaussian", "GammaReg"),
            n_scored=n_scored,
            spread_tracks_mean=round(tracks, 3),
            sentence="positive response: GammaReg probe failed; kept Gaussian",
        )
        return Gaussian(), ev, m_gauss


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


def _pure_mboostrs_autofit(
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
) -> StagedBoostModel:
    """4-stage pure-mboostrs pipeline (zero GPU/Kumo dependency, works for any p)."""
    from types import SimpleNamespace

    from mboostrs._fast_screen import fast_radar

    san_raw = pre_transform(raw_df)
    is_auto_fam = isinstance(family, str) and family.strip().lower() == "auto"
    fam_inf, _, target_fn_inf = _infer_family_and_target(san_raw, s_target, family)
    is_binary_inf = type(fam_inf).__name__ == "Binomial"
    df_pre_t = target_fn_inf(san_raw) if target_fn_inf is not None else san_raw
    df_pre = _prepare_clean_frame(df_pre_t, s_target)
    n = df_pre.height
    n_folds_int = folds.weights.shape[1] if isinstance(folds, FoldScheme) else int(folds)

    cast_to_str, term_by_col, col_kinds, col_nunique = _build_pure_main_terms(
        df_pre, s_target, n_folds=n_folds_int, group_cols=groups
    )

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
                df_pre,
                s_target,
                radar_cols,
                is_binary=is_binary_inf,
                seed=seed,
                max_rows=2000,
            )
    except Exception:
        radar = None

    main_terms = list(term_by_col.values())
    main_rhs = " + ".join(main_terms)

    def _pure_tf(frame: pl.DataFrame, _pre=pre_transform, _cats=tuple(cast_to_str)) -> pl.DataFrame:
        out = _pre(frame)
        if _cats:
            exprs = [pl.col(c).cast(pl.Utf8).fill_null("__MISSING__") for c in _cats if c in out.columns]
            if exprs:
                out = out.with_columns(exprs)
        return out

    eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
    if is_binary_inf:
        eff_max = min(eff_max, 2000)

    # Integral statistical family selection when family="auto" on non-binary numeric targets
    chosen_fam: Any = fam_inf
    reusable_stage1: StagedBoostModel | None = None
    if is_auto_fam and not is_binary_inf:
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
        )

    fam_name = type(chosen_fam).__name__
    is_binary = fam_name == "Binomial"
    is_log_link = fam_name in ("Poisson", "NBinomial", "GammaReg")
    base_nu = _effective_family_nu(fam_name, nu)
    if is_binary or is_log_link:
        eff_max = min(eff_max, 2000)
        tree_max = min(max_mstop, 600 if n >= 20000 else 1000)
    else:
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

    # Stage 1: Main effects (reuse Stage-1 fit from family selection when available).
    if reusable_stage1 is not None and not retain_fold_models:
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
            extrapolation="clip" if (is_binary or is_log_link) else "allow",
            unseen_levels="zero_effect" if groups else "average",
            transform=_pure_tf,
            retain_fold_models=retain_fold_models,
        )
        m.surrogate_used = "none"
        m.family_evidence = family_evidence
        m = m.boost(main_rhs, name="main", max_mstop=eff_max, nu=base_nu, gate=None)

    # Empirical ARD weights from Stage 1's risk-reduction importance + OOF residual correlations
    clean_df = m._data
    assert clean_df is not None
    resid = m.residuals(oof=True, type="response")
    fin_resid = np.isfinite(resid)
    resid_std = float(np.std(resid[fin_resid])) if int(np.sum(fin_resid)) >= 10 else 0.0

    var_red: dict[str, float] = {}
    main_model = m["main"]
    if main_model is not None and hasattr(main_model, "varimp"):
        try:
            vi = main_model.varimp()
            raw_red = vi.get("reduction", {}) if isinstance(vi, dict) else {}
            var_red = {str(k): max(0.0, float(v)) for k, v in raw_red.items()}
        except Exception:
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
                a = arr[fin]
                r = resid[fin]
                sa = float(np.std(a))
                if sa > 1e-12:
                    res_corr = abs(float(np.corrcoef(a, r)[0, 1]))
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
                sd = float(np.std(arr))
                if sd > 1e-12:
                    num_z[c] = (arr - float(np.mean(arr))) / sd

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
                        corr = abs(float(np.corrcoef(prod, r_fin)[0, 1]))
                        if corr >= 0.04:
                            k_1 = min(7, max(4, col_nunique[c1] // 4))
                            k_2 = min(7, max(4, col_nunique[c2] // 4))
                            term = (
                                f"bbs({c1}, knots={k_1}, knot_placement='quantile', center=TRUE) "
                                f"%X% bbs({c2}, knots={k_2}, knot_placement='quantile', center=TRUE)"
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
                        for lvl in np.unique(cats):
                            mask = cats == lvl
                            if np.sum(mask) >= 10:
                                zm = z[mask]
                                rm = r_fin[mask]
                                sz = float(np.std(zm))
                                sr = float(np.std(rm))
                                if sz > 1e-12 and sr > 1e-12:
                                    r_l = float(np.corrcoef(zm, rm)[0, 1])
                                    ss_gain += (np.sum(mask) / n_fin) * (r_l * r_l)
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
            for a, b in radar.interaction_pairs:
                if a not in col_kinds or b not in col_kinds:
                    continue
                if col_kinds[a] == "group" or col_kinds[b] == "group":
                    continue
                pk = (min(a, b), max(a, b))
                if pk in seen_pair_keys:
                    continue
                k1, k2 = col_kinds[a], col_kinds[b]
                if k1 == "num" and k2 == "num":
                    k_1 = min(7, max(4, col_nunique[a] // 4))
                    k_2 = min(7, max(4, col_nunique[b] // 4))
                    chosen_pairs.append(
                        f"bbs({a}, knots={k_1}, knot_placement='quantile', center=TRUE) "
                        f"%X% bbs({b}, knots={k_2}, knot_placement='quantile', center=TRUE)"
                    )
                    seen_pair_keys.add(pk)
                elif (k1 == "num" and k2 == "cat") or (k1 == "cat" and k2 == "num"):
                    nc, cc = (a, b) if k1 == "num" else (b, a)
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
        if chosen_pairs:
            try:
                m = m.boost(" + ".join(chosen_pairs), name="pairs", max_mstop=eff_max, nu=base_nu, gate=gate)
            except Exception:
                pass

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
                rad_nu = min(0.15, base_nu * 1.5) if is_binary else min(0.25, base_nu * 2.5)
                rad_base = min(eff_max, 1600) if is_binary else eff_max
                rad_max = max(200, int(round(rad_base * (base_nu / rad_nu))))
            try:
                m = m.boost(
                    rad_rhs,
                    name="surface",
                    max_mstop=rad_max,
                    nu=rad_nu,
                    gate=gate,
                    env={"ard": ard_dict},
                )
            except Exception:
                pass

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
        if len(tree_cols) >= 2:
            try:
                m = m.boost(
                    f"btree({', '.join(tree_cols)}, maxdepth={tree_maxdepth}, random_seed={int(seed)})",
                    name="tree",
                    max_mstop=tree_max,
                    nu=base_nu,
                    gate=gate,
                )
            except Exception:
                pass

    return m


def autofit(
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
) -> StagedBoostModel:
    """Automatically discover structure, select family, and fit a CV-gated :class:`StagedBoostModel`.

    Integrates grouped cross-validation (``groups=`` with ``brandom`` random
    intercepts), rolling-origin temporal validation (``time=``), statistical
    family selection (``family="auto"`` choosing among ``Binomial``, ``Gaussian``,
    ``Poisson``, ``NBinomial``, and ``GammaReg`` on held-out OOF log-likelihood),
    optional retained fold models (``retain_fold_models=True`` for jackknife
    epistemic uncertainty on full staged fits including residual trees), and
    optional rank-Gaussian target warping (``copula=True`` for asymmetric,
    support-respecting predictive uncertainty on skewed continuous targets).

    Supports both surrogate-guided specification discovery (e.g. ``onceover_kumo``)
    and a pure-``mboostrs`` CPU fallback:

    - ``surrogate="auto"`` *(default)*: uses ``onceover_kumo`` when installed and
      eligible ($p \\le 500$), otherwise falls back cleanly to ``surrogate="none"``.
    - ``surrogate="kumo"``: requires ``onceover_kumo`` and runs
      ``discover_dgp_spec`` to construct ``main -> pairs -> surface -> tree``.
    - ``surrogate=<KumoModel or DgpSpec>``: reuses an already-loaded Kumo model
      or pre-computed DGP specification directly.
    - ``surrogate="none"``: pure-``mboostrs`` 4-stage pipeline (auto-typed 1D
      main effects, empirical Stage-1 ARD weights, OOF-residual screened pairs,
      ARD Matérn-3/2 ``brad``, and CV-gated residual ``btree``).
    """
    raw_df = _to_polars(data)
    if target not in raw_df.columns:
        raise KeyError(f"Target column {target!r} not found in data.")

    copula_warp = None
    if copula:
        from mboostrs.uncertainty import EmpiricalCopulaWarp

        if not raw_df[target].dtype.is_numeric():
            raise ValueError("copula=True requires a continuous numeric target column.")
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
        y_raw = raw_df[target].cast(pl.Float64).to_numpy()
        fin_y = y_raw[np.isfinite(y_raw)]
        if np.unique(fin_y).size <= 2:
            raise ValueError("copula=True is for continuous targets, not binary responses.")
        lower_b = 0.0 if float(np.min(fin_y)) >= 0.0 else None
        copula_warp = EmpiricalCopulaWarp.fit(fin_y, lower_bound=lower_b)
        raw_df = raw_df.with_columns(pl.Series(target, copula_warp.forward(y_raw)))
        family = Gaussian()

    raw_groups = _normalize_groups(groups, raw_df.columns, target)
    raw_time = _validate_time_col(time, raw_df.columns, target)

    # Sanitize column names transparently inside transform so raw test frames work directly
    col_map = _build_col_sanitizer(raw_df.columns)
    needs_rename = any(k != v for k, v in col_map.items())
    s_target = col_map[target]
    s_groups = tuple(col_map[g] for g in raw_groups)
    s_time = col_map[raw_time] if raw_time is not None else None

    def _sanitize_tf(frame: pl.DataFrame, _map=col_map, _need=needs_rename, _tc=s_time) -> pl.DataFrame:
        out = frame
        if _need:
            present = {k: v for k, v in _map.items() if k in out.columns}
            if present:
                out = out.rename(present)
        if _tc is not None and _tc in out.columns and out[_tc].dtype in (
            pl.Utf8,
            pl.String,
            pl.Categorical,
            pl.Enum,
        ):
            t_arr, parsed_str = _parse_time_series(out[_tc])
            if parsed_str:
                t_num = t_arr.astype("datetime64[s]").astype(np.float64) / 86400.0
                out = out.with_columns(pl.Series(_tc, t_num))
        return out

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
        )
        m_spec.copula_warp = copula_warp
        return m_spec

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

    if want_kumo:
        p = raw_df.width - 1
        kumo_model = None
        if hasattr(surrogate, "discover_dgp_spec"):
            kumo_model = surrogate
        else:
            try:
                ok = importlib.import_module("onceover_kumo")
                kumo_model = ok.KumoModel(task="regression")
            except Exception as exc:
                if require_kumo:
                    raise ImportError(
                        "surrogate='kumo' requires `onceover_kumo` to be installed."
                    ) from exc

        if kumo_model is not None:
            if p > 500:
                if require_kumo:
                    raise ValueError(
                        f"Kumo surrogate supports at most 500 features (got p={p}); "
                        f"use surrogate='none' or surrogate='auto'."
                    )
            else:
                try:
                    san_df = _sanitize_tf(raw_df)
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
                        if t_map:
                            def _probe_tf(
                                frame: pl.DataFrame, _pre=_sanitize_tf, _cats=tuple(c_str)
                            ) -> pl.DataFrame:
                                out = _pre(frame)
                                if _cats:
                                    exprs = [
                                        pl.col(c).cast(pl.Utf8).fill_null("__MISSING__")
                                        for c in _cats
                                        if c in out.columns
                                    ]
                                    if exprs:
                                        out = out.with_columns(exprs)
                                return out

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
                            )

                    spec_df = target_fn(san_df) if target_fn is not None else san_df
                    if s_groups:
                        spec_df = spec_df.drop([g for g in s_groups if g in spec_df.columns])
                    spec_df = _prepare_clean_frame(spec_df, s_target)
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
                    dgp_spec = kumo_model.discover_dgp_spec(spec_df, s_target, seed=seed)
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
                    )
                    m_kumo.copula_warp = copula_warp
                    return m_kumo
                except Exception:
                    if require_kumo:
                        raise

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
    )
    m_pure.copula_warp = copula_warp
    return m_pure
