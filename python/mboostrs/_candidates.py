"""Candidates of a held-out comparison that are not boosted fits.

`cv_risk` and `compare_specifications` score three kinds of candidate on one
set of folds: a boosted formula, the same formula fitted by REML, and any
function ``f(train, new)`` that returns predictions for the rows of ``new``.
The classes here give the last two the few methods the fold loop reads.
"""
from __future__ import annotations

import numpy as np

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

ESTIMATORS = ("boosting", "reml")

_FAMILY_NAMES = {
    "gaussian": Gaussian, "normal": Gaussian, "binomial": Binomial, "bernoulli": Binomial,
    "poisson": Poisson, "gamma": GammaReg, "gammareg": GammaReg, "laplace": Laplace,
    "huber": Huber, "quantile": Quantile, "expectile": Expectile, "nbinomial": NBinomial,
}


def resolve_family(family):
    """The family object for a name such as ``"binomial"``; objects pass through."""
    if family is None:
        return Gaussian()
    if not isinstance(family, str):
        return family
    key = family.strip().lower()
    if key not in _FAMILY_NAMES:
        raise ValueError(
            f"unknown family {family!r}; use one of {sorted(_FAMILY_NAMES)} or a family "
            "object such as mb.Binomial() or mb.GaussianLSS()")
    return _FAMILY_NAMES[key]()


def _is_index_pairs(folds) -> bool:
    return (isinstance(folds, (list, tuple)) and len(folds) > 0
            and all(isinstance(pair, (list, tuple)) and len(pair) == 2
                    and all(np.ndim(part) == 1 for part in pair) for pair in folds))


def resolve_folds(folds, n, weights=None):
    """Turn ``(train, test)`` index pairs, as scikit-learn yields, into a `FoldScheme`.

    A fold count, a weight matrix and a `FoldScheme` are returned unchanged.
    """
    from mboostrs.folds import FoldScheme, _base_weights

    if hasattr(folds, "split") and not isinstance(folds, (FoldScheme, np.ndarray)):
        raise TypeError(
            f"folds is a {type(folds).__name__} splitter; pass its index pairs, "
            "list(splitter.split(X, y, groups))")
    if hasattr(folds, "__next__"):
        folds = list(folds)
    if not _is_index_pairs(folds):
        return folds
    # Two numeric rows of length two are also a (2, 2) weight matrix.
    if n == len(folds) and all(np.ndim(pair) == 1 for pair in folds):
        return folds
    base = _base_weights(n, weights)
    fit = np.zeros((n, len(folds)))
    held = np.zeros((n, len(folds)), dtype=bool)
    for b, (train, test) in enumerate(folds):
        for part, name in ((train, "training"), (test, "test")):
            index = np.asarray(part)
            if index.dtype == bool and index.shape == (n,):
                index = np.flatnonzero(index)
            if index.dtype.kind not in "iu" or (index.size and (index.min() < 0 or index.max() >= n)):
                raise ValueError(
                    f"fold {b}: the {name} part must hold row positions from 0 to {n - 1}")
            if name == "training":
                fit[index, b] = base[index]
            else:
                held[index, b] = True
        if np.any(held[:, b] & (fit[:, b] > 0)):
            raise ValueError(f"fold {b} has rows in both its training and its test part")
    held &= (base > 0)[:, None]
    # Rows in neither part, as in a time-series split, are not scored.
    return FoldScheme(weights=fit, held_out=held, judge=held.copy(),
                      scheme=f"{len(folds)} supplied train/test splits", base_weights=base.copy())


def candidate_name(rhs) -> str:
    """How a function candidate is written in a table or a formula field."""
    name = getattr(rhs, "__name__", type(rhs).__name__)
    return f"function {name}"


class RemlFit:
    """A `mb.gam` or `mb.gamlss` fit with the predictions and scale of a boosted one."""

    def __init__(self, model, family):
        self.model, self._family = model, family
        self.param_names = tuple(getattr(family, "param_names", ()))
        # Boosting's binomial link is half the log-odds.
        self._link_scale = 0.5 if isinstance(family, Binomial) else 1.0

    def nuisance(self):
        if isinstance(self._family, NBinomial):
            return self.model.theta
        if isinstance(self._family, GammaReg):
            return 1.0 / float(self.model.sigma) ** 2
        return None

    mstop = 0

    def predict(self, newdata, type="response", **kwargs):  # noqa: A002
        value = self.model.predict(newdata, type=type, **kwargs)
        if isinstance(value, dict):
            return value
        value = np.asarray(value, dtype=float).ravel()
        return value * self._link_scale if type == "link" else value


def fit_reml(rhs, response_text, data, family, *, lss_formulas=None, weights=None,
             offset=None, na_action="error"):
    from mboostrs.direct_gam import gam, gamlss

    if lss_formulas is not None:
        model = gamlss(lss_formulas, data=data, family=family, weights=weights,
                       na_action=na_action)
    else:
        model = gam(f"{response_text} ~ {rhs}", data=data, family=family, weights=weights,
                    offset=offset, na_action=na_action)
    return RemlFit(model, family), model.convergence


class FunctionFit:
    """Predictions of a user's function for one fold, on the response scale."""

    mstop = 0

    def __init__(self, function, train, family):
        self.function, self.train, self._family = function, train, family

    def nuisance(self):
        return None

    def predict(self, newdata, type="response", **_kwargs):  # noqa: A002
        value = np.asarray(self.function(self.train, newdata), dtype=float)
        n = len(next(iter(newdata.values()))) if isinstance(newdata, dict) else len(newdata)
        value = value.ravel() if value.ndim == 2 and value.shape[1] == 1 else value
        if value.shape != (n,):
            raise ValueError(f"{candidate_name(self.function)} returned shape {value.shape} "
                             f"for {n} rows; return one prediction per row")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{candidate_name(self.function)} returned "
                             f"{int(np.sum(~np.isfinite(value)))} non-finite prediction(s)")
        return self._link(value) if type == "link" else value

    def _link(self, mean):
        if isinstance(self._family, Gaussian):
            return mean
        if isinstance(self._family, Binomial):
            if np.any((mean < 0) | (mean > 1)):
                raise ValueError(f"{candidate_name(self.function)} must return probabilities")
            p = np.clip(mean, 1e-12, 1 - 1e-12)
            return 0.5 * np.log(p / (1 - p))
        if np.any(mean <= 0):
            raise ValueError(f"{candidate_name(self.function)} must return positive means")
        return np.log(mean)


def check_function_candidate(function, family, score, *, weights, offset):
    """Refuse the settings a function's predictions cannot be scored under."""
    label = candidate_name(function)
    if hasattr(family, "param_names") and hasattr(family, "pdf"):
        raise ValueError(
            f"{label} returns one prediction per row, which cannot be scored by the joint "
            f"density of {type(family).__name__}. Compare point or quantile predictions "
            "with score='mse' or score='pinball' and a one-parameter family")
    if score == "family" and not isinstance(family, (Gaussian, Binomial, Poisson)):
        raise ValueError(
            f"{label} supplies no dispersion, which the {type(family).__name__} loss needs; "
            "use score='mse' or score='pinball'")
    if weights is not None and np.ptp(np.asarray(weights, dtype=float)[np.asarray(weights) > 0]) > 0:
        raise ValueError(f"{label} does not receive case weights; compare without weights=")
    if offset is not None:
        raise ValueError(f"{label} does not receive an offset; compare without offset=")


class ComparisonRows(list):
    """The rows of a comparison: a list of dicts that prints as a short table."""

    def __repr__(self) -> str:
        if not self or not all(isinstance(r, dict) and "out-of-fold risk" in r for r in self):
            return super().__repr__()
        names = [str(r["specification"]) for r in self]
        width = min(max(13, *(len(n) for n in names)), 48)
        best = min((r["out-of-fold risk"] for r in self if r["error"] is None), default=None)
        lines = [f"{'specification':<{width}}  {'estimator':<9}  {'risk':>10}  {'change':>10}  {'se':>9}"]
        for name, r in zip(names, self, strict=True):
            short = name if len(name) <= width else name[: width - 3] + "..."
            if r["error"] is not None:
                lines.append(f"{short:<{width}}  failed: {r['error']}")
                continue
            mark = "  lowest" if r["out-of-fold risk"] == best else ""
            lines.append(f"{short:<{width}}  {r['estimator']:<9}  {r['out-of-fold risk']:>10.5g}  "
                         f"{r['change']:>+10.3g}  {r['change se']:>9.2g}{mark}")
        first = next((r for r in self if r["error"] is None), self[0])
        lines.append(f"score: {first['score']}; {first['folds']}; change and se are paired "
                     f"differences from {str(first['specification'])!r}.")
        tied = first.get("competitive set") or []
        if len(tied) > 1:
            lines.append("within one se of the lowest: " + ", ".join(map(str, tied)))
        lines.append("Each row is a dict; rows[0].keys() lists every field.")
        return "\n".join(lines)

    __str__ = __repr__
