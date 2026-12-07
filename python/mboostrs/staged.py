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
import time
from collections.abc import Callable
from dataclasses import dataclass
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
from mboostrs.gamboost import gamboost
from mboostrs.learners import Buser

_gm = importlib.import_module("mboostrs.gamboost")

__all__ = [
    "FittedStage",
    "StageSpec",
    "StagedBoostModel",
    "autofit",
    "staged",
    "stages_from_spec",
]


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
# Stage records & immutable StagedBoostModel
# ---------------------------------------------------------------------------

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
        _raw_data: pl.DataFrame | None = None,
        _data: pl.DataFrame | None = None,
        _y: np.ndarray | None = None,
        _weights: np.ndarray | None = None,
        _fold_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None,
        _eta_full: np.ndarray | None = None,
        _fold_eta: np.ndarray | None = None,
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

        self._raw_data = _raw_data
        self._data = _data
        self._y = _y
        self._weights = _weights
        self._fold_splits = _fold_splits
        self._eta_full = _eta_full
        self._fold_eta = _fold_eta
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
            folds=self.folds,
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            weights=self._weights,
            transform=self.transform,
        )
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
                            extrapolation=self.extrapolation,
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
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=None,
            _frozen=True if len(prefix_stages) < len(self.stages) else self._frozen,
        )

    def freeze(self) -> StagedBoostModel:
        """Drop training data and fold offset caches for lightweight inference/storage."""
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
            stages=self.stages,
            transform=self.transform,
            positive_label=self.positive_label,
            surrogate_used=self.surrogate_used,
            surrogate_spec=self.surrogate_spec,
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
            seed=self.seed,
            na_action=self.na_action,
            extrapolation=self.extrapolation,
            unseen_levels=self.unseen_levels,
            weights=weights,
            transform=self.transform,
        )
        m.positive_label = self.positive_label
        m.surrogate_used = self.surrogate_used
        m.surrogate_spec = self.surrogate_spec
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

        t0 = time.perf_counter()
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

        oof_prev = np.empty_like(y)
        for k, (_, va_idx) in enumerate(splits):
            oof_prev[va_idx] = fold_eta[k, va_idx]
        prev_cv_risk = _family_loss(y, oof_prev, self.family, weights)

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
            oof_cur = np.empty_like(y)
            for k, (tr_idx, va_idx) in enumerate(splits):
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
                        extrapolation=self.extrapolation,
                        unseen_levels=self.unseen_levels,
                    ),
                    dtype=np.float64,
                )
                oof_cur[va_idx] = new_fold_eta[k, va_idx]
            cur_cv_risk = _family_loss(y, oof_cur, self.family, weights)
            delta_pct = (cur_cv_risk - prev_cv_risk) / max(abs(prev_cv_risk), 1e-12) * 100.0
            new_eta_full = np.asarray(
                full_model.predict(
                    data,
                    type="link",
                    offset=eta_full,
                    extrapolation=self.extrapolation,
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
                seconds=round(time.perf_counter() - t0, 2),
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
            oof_grid = np.empty((len(positions), y.shape[0]), dtype=np.float64)
            for k, (_, va_idx) in enumerate(splits):
                va_df = data[va_idx.tolist()]
                off_va = fold_eta[k, va_idx]
                oof_grid[:, va_idx] = _predict_path_with_offset(
                    models[k],
                    va_df,
                    positions,
                    off_va,
                    extrapolation=self.extrapolation,
                    unseen_levels=self.unseen_levels,
                )
            risks = np.array(
                [_family_loss(y, oof_grid[i], self.family, weights) for i in range(len(positions))],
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
                seconds=round(time.perf_counter() - t0, 2),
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
                    extrapolation=self.extrapolation,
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
                extrapolation=self.extrapolation,
                unseen_levels=self.unseen_levels,
            ),
            dtype=np.float64,
        )

        fs = FittedStage(
            spec=spec,
            status="kept",
            mstop=best_m,
            cv_risk=best_risk,
            prev_cv_risk=prev_cv_risk,
            delta_cv_pct=delta_pct,
            seconds=round(time.perf_counter() - t0, 2),
            model=full_model,
            equidistant_fallback=eq_fb,
            note="equidistant knots" if eq_fb else "",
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
            _raw_data=self._raw_data,
            _data=self._data,
            _y=self._y,
            _weights=self._weights,
            _fold_splits=self._fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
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
                        extrapolation=self.extrapolation,
                        unseen_levels=self.unseen_levels,
                    ),
                    dtype=np.float64,
                )
            else:
                delta = zeros.copy()
            cols[s.spec.name] = delta
            eta = eta + delta

        cols["eta"] = eta
        cols["prediction"] = np.asarray(_gm._inverse_link(eta, self.family), dtype=np.float64)
        return pl.DataFrame(cols)

    def predict(self, newdata: Any, *, type: str = "response") -> np.ndarray:
        """Predict on ``newdata`` (automatically replaying ``transform=`` if attached)."""
        if type not in ("response", "link"):
            raise ValueError(f"type must be 'response' or 'link', got {type!r}")
        dec = self.decompose(newdata)
        return dec["prediction" if type == "response" else "eta"].to_numpy()

    def oof_predictions(self, *, type: str = "response") -> np.ndarray:
        """Out-of-fold training predictions from the active stage chain."""
        if self._fold_eta is None or self._fold_splits is None or self._y is None:
            raise RuntimeError("OOF predictions unavailable on a frozen or sliced model.")
        oof_eta = np.empty_like(self._y)
        for k, (_, va_idx) in enumerate(self._fold_splits):
            oof_eta[va_idx] = self._fold_eta[k, va_idx]
        if type == "link":
            return oof_eta
        if type == "response":
            return np.asarray(_gm._inverse_link(oof_eta, self.family), dtype=np.float64)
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
            mu = np.asarray(_gm._inverse_link(eta, self.family), dtype=np.float64)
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
        header = (
            f"StagedBoostModel(target={self.target!r}, family={fam_name}, "
            f"folds={self.folds}{n_str}{sur_str})"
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
        folds: int = 5,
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
    ) -> StagedBoostModel:
        raw_df = _to_polars(data)
        df_t = transform(raw_df) if transform is not None else raw_df
        fam, pos_label, target_fn = _infer_family_and_target(df_t, target, family)

        if target_fn is not None:
            prev_tf = transform

            def _combined_tf(frame: pl.DataFrame, _p=prev_tf, _t=target_fn) -> pl.DataFrame:
                out = _p(frame) if _p is not None else frame
                return _t(out)

            transform = _combined_tf
            df_t = target_fn(df_t)

        clean = _prepare_clean_frame(df_t, target)
        y = clean[target].cast(pl.Float64).to_numpy()
        n = clean.height
        w = None if weights is None else np.asarray(weights, dtype=np.float64)

        fold_splits = _make_kfold_splits(
            y,
            folds=folds,
            stratified=(type(fam).__name__ == "Binomial"),
            seed=seed,
        )

        null_off = _null_offset(y, fam, w)
        eta_full = np.full(n, null_off, dtype=np.float64)
        fold_eta = np.empty((folds, n), dtype=np.float64)
        oof_null = np.empty(n, dtype=np.float64)
        for k, (tr_idx, va_idx) in enumerate(fold_splits):
            w_tr = None if w is None else w[tr_idx]
            c_k = _null_offset(y[tr_idx], fam, w_tr)
            fold_eta[k, :] = c_k
            oof_null[va_idx] = c_k
        null_cv_risk = _family_loss(y, oof_null, fam, w)

        m0 = StagedBoostModel(
            target=target,
            family=fam,
            folds=folds,
            seed=seed,
            na_action=na_action,
            extrapolation=extrapolation,
            unseen_levels=unseen_levels,
            null_offset=null_off,
            null_cv_risk=null_cv_risk,
            stages=(),
            transform=transform,
            positive_label=pos_label,
            _raw_data=raw_df,
            _data=clean,
            _y=y,
            _weights=w,
            _fold_splits=fold_splits,
            _eta_full=eta_full,
            _fold_eta=fold_eta,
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
        folds: int = 5,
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
    ) -> StagedBoostModel:
        """Build and fit a CV-gated multi-stage model from a DGP specification."""
        def _spec_tf(frame: pl.DataFrame, _pre=pre_transform, _sp=spec) -> pl.DataFrame:
            out = _pre(frame) if _pre is not None else frame
            return _sp.apply_transforms(out, include_indices=True)

        m = self(
            data,
            spec.target,
            family=family,
            folds=folds,
            seed=seed,
            extrapolation="allow",
            transform=_spec_tf,
        )
        is_binary = type(m.family).__name__ == "Binomial"
        if is_binary:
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
        m.surrogate_used = surrogate_used
        m.surrogate_spec = spec

        n = _to_polars(data).height
        eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

        for st_name, st_rhs, st_env in stage_defs:
            if st_name == "surface":
                # Single-learner brad smoother: larger nu with proportionally fewer
                # iterations traces the identical shrinkage path 2.5x faster.
                st_nu = min(0.15, nu * 1.5) if is_binary else min(0.25, nu * 2.5)
                st_max = max(200, int(round(eff_max * (nu / st_nu))))
            elif st_name == "tree":
                st_nu = nu
                st_max = min(tree_max, 1000) if is_binary else tree_max
            else:
                st_nu = nu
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
# Pure-mboostrs staged auto-specification (`surrogate="none"`) & `autofit()`
# ---------------------------------------------------------------------------

def _pure_mboostrs_autofit(
    raw_df: pl.DataFrame,
    s_target: str,
    *,
    family: str | Any,
    folds: int,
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
) -> StagedBoostModel:
    """4-stage pure-mboostrs pipeline (zero GPU/Kumo dependency, works for any p)."""
    from types import SimpleNamespace

    from mboostrs._fast_screen import fast_radar

    san_raw = pre_transform(raw_df)
    fam_inf, _, target_fn_inf = _infer_family_and_target(san_raw, s_target, family)
    is_binary_inf = type(fam_inf).__name__ == "Binomial"
    df_pre_t = target_fn_inf(san_raw) if target_fn_inf is not None else san_raw
    df_pre = _prepare_clean_frame(df_pre_t, s_target)
    n = df_pre.height
    feats = [c for c in df_pre.columns if c != s_target]

    # Classify features & cast small-cardinality discrete integers (3..4 levels) to strings
    small_int_cats: list[str] = []
    term_by_col: dict[str, str] = {}
    col_kinds: dict[str, str] = {}
    col_nunique: dict[str, int] = {}

    for c in feats:
        col = df_pre[c]
        nuq = col.drop_nulls().n_unique()
        if nuq <= 1:
            continue
        col_nunique[c] = nuq
        if col.dtype.is_numeric():
            arr_nn = col.drop_nulls().cast(pl.Float64).to_numpy()
            # Near-constant sparse columns (< 15 values off the mode) risk collapsing
            # boundary_knots inside CV folds; use linear bols() rather than a spline.
            if arr_nn.size == 0:
                continue
            mode_val = float(np.median(arr_nn))
            n_non_mode = int(np.sum(arr_nn != mode_val))
            if nuq == 2 or n_non_mode < max(15, folds * 3):
                term_by_col[c] = f"bols({c})"
                col_kinds[c] = "binary_num"
            elif 3 <= nuq <= 4 and col.dtype.is_integer():
                small_int_cats.append(c)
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

    if not term_by_col:
        raise ValueError(f"No non-constant predictor columns found for target {s_target!r}.")

    # Fast sub-second interaction radar: surfaces pure-interaction pairs and
    # columns for Stages 2 and 4 without pruning any Stage-1 additive terms.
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
        ]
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

    def _pure_tf(frame: pl.DataFrame, _pre=pre_transform, _sic=tuple(small_int_cats)) -> pl.DataFrame:
        out = _pre(frame)
        if _sic:
            exprs = [pl.col(c).cast(pl.Utf8).fill_null("__MISSING__") for c in _sic if c in out.columns]
            if exprs:
                out = out.with_columns(exprs)
        return out

    eff_max = min(max_mstop, 1500 if n >= 20000 else (2500 if n >= 10000 else max_mstop))
    if is_binary_inf:
        eff_max = min(eff_max, 2000)
        tree_max = min(max_mstop, 600 if n >= 20000 else 1000)
    else:
        tree_max = min(max_mstop, 1000 if n >= 20000 else (1500 if n >= 10000 else 2000))

    # Stage 1: Main effects. Clip boundary extrapolation on Binomial where spline
    # edge slopes can explode log-odds; preserve linear continuation on regression.
    m = staged(
        raw_df,
        s_target,
        family=family,
        folds=folds,
        seed=seed,
        extrapolation="clip" if is_binary_inf else "allow",
        transform=_pure_tf,
    )
    m.surrogate_used = "none"
    m = m.boost(" + ".join(main_terms), name="main", max_mstop=eff_max, nu=nu, gate=None)
    is_binary = type(m.family).__name__ == "Binomial"

    # Empirical ARD weights from Stage 1's risk-reduction importance + OOF residual correlations
    clean_df = m._data
    assert clean_df is not None
    resid = m.residuals(oof=True, type="response")
    resid_std = float(np.std(resid))

    var_red: dict[str, float] = {}
    main_model = m["main"]
    if main_model is not None and hasattr(main_model, "varimp"):
        try:
            vi = main_model.varimp()
            raw_red = vi.get("reduction", {}) if isinstance(vi, dict) else {}
            var_red = {str(k): max(0.0, float(v)) for k, v in raw_red.items()}
        except Exception:
            var_red = {}

    # Score every predictor by sqrt(risk reduction) + small residual correlation floor
    ard_scores: dict[str, float] = {}
    for c in col_kinds:
        base_w = math.sqrt(var_red.get(c, 0.0))
        res_corr = 0.0
        if col_kinds[c] in ("num", "binary_num") and resid_std > 1e-12:
            arr = clean_df[c].cast(pl.Float64).to_numpy()
            fin = np.isfinite(arr)
            if np.sum(fin) > 10:
                a = arr[fin]
                r = resid[fin]
                sa = float(np.std(a))
                if sa > 1e-12:
                    res_corr = abs(float(np.corrcoef(a, r)[0, 1]))
        ard_scores[c] = base_w + 0.15 * res_corr

    ranked_cols = sorted(ard_scores, key=lambda c: -ard_scores[c])

    # Stage 2: Fast OOF-residual pairwise interaction screen on top 10 predictors
    if max_pairs > 0 and resid_std > 1e-12 and len(ranked_cols) >= 2:
        cand_cols = ranked_cols[:10]
        # Precompute standardized numeric arrays for fast product screening
        num_z: dict[str, np.ndarray] = {}
        for c in cand_cols:
            if col_kinds[c] in ("num", "binary_num"):
                arr = clean_df[c].cast(pl.Float64).to_numpy()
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
                        corr = abs(float(np.corrcoef(prod, resid)[0, 1]))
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
                        cats = clean_df[cc].cast(pl.Utf8).to_numpy()
                        z = num_z[nc]
                        ss_gain = 0.0
                        for lvl in np.unique(cats):
                            mask = cats == lvl
                            if np.sum(mask) >= 10:
                                zm = z[mask]
                                rm = resid[mask]
                                sz = float(np.std(zm))
                                sr = float(np.std(rm))
                                if sz > 1e-12 and sr > 1e-12:
                                    r_l = float(np.corrcoef(zm, rm)[0, 1])
                                    ss_gain += (np.sum(mask) / n) * (r_l * r_l)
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
                m = m.boost(" + ".join(chosen_pairs), name="pairs", max_mstop=eff_max, nu=nu, gate=gate)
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
            # Single-learner brad smoother: scale nu up and max_mstop down proportionally
            # to trace the identical shrinkage path ~2.5x faster.
            rad_nu = min(0.15, nu * 1.5) if is_binary else min(0.25, nu * 2.5)
            rad_base = min(eff_max, 1600) if is_binary else eff_max
            rad_max = max(200, int(round(rad_base * (nu / rad_nu))))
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
    # Stage-1 predictors with seeded subsampling.
    if include_tree:
        tree_cols: list[str] = []
        if radar is not None:
            for c in list(radar.interaction_columns):
                if c in col_kinds and c not in tree_cols:
                    tree_cols.append(c)
        for c in ranked_cols:
            if c not in tree_cols:
                tree_cols.append(c)
        tree_cols = tree_cols[:16]
        if len(tree_cols) >= 2:
            try:
                m = m.boost(
                    f"btree({', '.join(tree_cols)}, maxdepth={tree_maxdepth}, random_seed={int(seed)})",
                    name="tree",
                    max_mstop=tree_max,
                    nu=nu,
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
    folds: int = 5,
    seed: int = 0,
    radial_kernel: str = "matern32",
    include_radial: bool = True,
    include_tree: bool = True,
    tree_maxdepth: int = 6,
    max_pairs: int = 6,
    max_mstop: int = 4000,
    nu: float = 0.1,
    gate: str | float | None = "cv",
) -> StagedBoostModel:
    """Automatically discover structure and fit a CV-gated :class:`StagedBoostModel`.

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

    # Sanitize column names transparently inside transform so raw test frames work directly
    col_map = _build_col_sanitizer(raw_df.columns)
    needs_rename = any(k != v for k, v in col_map.items())
    s_target = col_map[target]

    def _sanitize_tf(frame: pl.DataFrame, _map=col_map, _need=needs_rename) -> pl.DataFrame:
        if not _need:
            return frame
        present = {k: v for k, v in _map.items() if k in frame.columns}
        return frame.rename(present) if present else frame

    # Fast path: user already passed a DgpSpec object
    if (
        not isinstance(surrogate, str)
        and hasattr(surrogate, "to_mboostrs_formula")
        and hasattr(surrogate, "apply_transforms")
    ):
        return staged.from_spec(
            raw_df,
            surrogate,
            family=family,
            folds=folds,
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
        )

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
                    fam, _, target_fn = _infer_family_and_target(san_df, s_target, family)
                    spec_df = target_fn(san_df) if target_fn is not None else san_df
                    spec_df = _prepare_clean_frame(spec_df, s_target)
                    spec_df = spec_df.with_columns(pl.col(s_target).cast(pl.Float64))
                    dgp_spec = kumo_model.discover_dgp_spec(spec_df, s_target, seed=seed)
                    return staged.from_spec(
                        raw_df,
                        dgp_spec,
                        family=fam,
                        folds=folds,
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
                    )
                except Exception:
                    if require_kumo:
                        raise

    return _pure_mboostrs_autofit(
        raw_df,
        s_target,
        family=family,
        folds=folds,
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
    )
