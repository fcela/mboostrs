"""The double model for distributional ``autofit``.

``autofit(data, target, family=GaussianLSS())`` (or ``GammaLSS()``) fits the
mean and the spread of the response with two automatic searches:

1. The mean: ``autofit`` with ``Gaussian`` (for ``GaussianLSS``) or
   ``GammaReg`` (for ``GammaLSS``).
2. The spread: ``autofit(family="gammareg")`` on a per-row target computed
   from the mean's out-of-fold predictions ``m``: the squared residual
   ``(y - m)^2`` for Gaussian, whose mean is the variance, or the Gamma unit
   deviance ``2 * (-log(y / m) + (y - m) / m)``, whose mean is close to the
   dispersion ``phi`` (one over the shape) when ``phi`` is small.

Then the two alternate. The mean's stages are refitted with row weights
``1 / variance`` (Gaussian) or ``1 / phi`` (Gamma), which re-tunes each
stage's number of steps and gate, and the spread search is rerun on the new
out-of-fold residuals. This stops when the terms both models select are the
same as in the previous round, or after three spread searches.
The spread search and the later mean weights use information across folds.
Use fresh assessment rows to measure predictive performance.

The result is a :class:`DoubleModel`. Its parameters use the family's
conventions. Quantiles and densities follow directly from those parameters.
An accepted joint refit supplies the predictions and retains both staged
models for inspection.
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl

from mboostrs.folds import FoldScheme
from mboostrs.transforms import collecting_missingness

if TYPE_CHECKING:
    from mboostrs._double_search import JointFit
    from mboostrs.staged import StagedBoostModel

#: The location-scale families autofit fits as a double model, by class name.
DOUBLE_MODEL_FAMILIES = ("GaussianLSS", "GammaLSS", "LogNormalLSS", "StudentTLSS", "NBinomialLSS")
_STRING_FAMILIES = {name.lower(): name for name in DOUBLE_MODEL_FAMILIES}
#: At most this many spread searches (so at most one fewer weighted mean refit).
MAX_ROUNDS = 3


def lss_family_name(family: Any) -> str | None:
    """Name a distributional family for dispatch, leaving survival to staged."""
    if isinstance(family, str):
        key = family.strip().lower()
        if key == "auto_lss":
            return key
        if key in _STRING_FAMILIES:
            return _STRING_FAMILIES[key]
        return key if key.endswith("lss") else None
    name = type(family).__name__
    return name if "LSS" in name and not getattr(family, "_survival", False) else None


def _family_object(family: Any, name: str) -> Any:
    if not isinstance(family, str):
        return family
    import mboostrs.gamlss as g

    obj = getattr(g, name)()
    return obj.uncensored() if name == "LogNormalLSS" else obj


def _unique_column(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name = "_" + name
    return name


def _selected_terms(model: StagedBoostModel) -> tuple[str, ...]:
    """The terms each kept stage selected, as ``"stage:term"``, sorted."""
    out: list[str] = []
    for s in model.active_stages:
        assert s.model is not None
        sel = s.model.selected
        sel = sel() if callable(sel) else sel
        out += [f"{s.spec.name}:{t}" for t in sorted({str(v) for v in sel})]
    return tuple(sorted(out))


def _spread_target(name: str, y: np.ndarray, oof: np.ndarray) -> np.ndarray:
    from mboostrs._rust import double_spread_target

    return np.asarray(double_spread_target(name, y.tolist(), oof.tolist()))


def row_nll(family, y, params) -> np.ndarray:
    """Row log loss on the original response scale, including the log-normal Jacobian."""
    from mboostrs._rust import lss_row_nll

    mu = params["mu"]
    if family._rust_name in ("gammalss", "nbinomiallss"):
        mu = np.log(mu)
    etas = [np.ascontiguousarray(mu), np.ascontiguousarray(np.log(params["sigma"]))]
    if "df" in params:
        etas.append(np.ascontiguousarray(np.log(params["df"])))
    loss, _ = lss_row_nll(family._rust_name, family.n_params, np.ascontiguousarray(y, dtype=float), etas)
    return np.asarray(loss)


def _student_df(family, errors, variance, weights):
    """Profile a constant degrees of freedom with finite variance."""
    degrees = np.array([3., 4., 5., 7., 10., 15., 30., 100.])
    losses = []
    for df in degrees:
        sd = np.sqrt(variance * (df - 2.0) / df)
        params = dict(mu=np.zeros_like(errors), sigma=sd, df=np.full_like(errors, df))
        losses.append(np.average(row_nll(family, errors, params), weights=weights))
    return float(degrees[np.argmin(losses)])


def _restrict_scheme(folds: FoldScheme, rows: np.ndarray) -> FoldScheme:
    """``folds`` restricted to ``rows``, without the folds that train on none of them.

    A rolling-origin fold whose training window lies wholly in the rows left
    out has nothing to train on. Drop that fold and preserve the membership
    of the remaining folds. Keep repeated partitions whole.
    """
    keep = np.any(folds.weights[rows] > 0, axis=0)
    if not keep.all() and folds.repeats == 1:
        folds = replace(
            folds, weights=folds.weights[:, keep], held_out=folds.held_out[:, keep],
            judge=None if folds.judge is None else folds.judge[:, keep])
    return folds.take(rows)


def _spread_frame(features: pl.DataFrame, spread_col: str, t: np.ndarray, w0: np.ndarray,
                  rows: np.ndarray, *, weighted: bool,
                  folds: int | FoldScheme) -> tuple[pl.DataFrame, np.ndarray | None, int | FoldScheme]:
    """The spread search's rows, target, weights and folds.

    Rows without an out-of-fold prediction (the first window of rolling-origin
    folds) have no residual and are left out; ``time=`` folds are rebuilt on
    the rest, and a supplied FoldScheme is restricted to them. The target is
    floored at a millionth of its weighted mean, because GammaReg needs a
    positive response.
    """
    w = w0[rows]
    positive = w > 0
    if not np.any(positive):
        raise ValueError("No row has both a positive weight and an out-of-fold "
                         "prediction, so the spread has no target to fit.")
    average = float(np.average(t[positive], weights=w[positive]))
    if not np.isfinite(average) or average <= 0:
        raise ValueError("The spread search requires a finite, positive average out-of-fold deviance.")
    # The GammaReg offset search uses the response range, including zero-weight rows.
    t = np.where(positive, np.maximum(t, max(1e-6 * average, np.finfo(float).tiny)), average)
    if rows.size < features.height:
        features = features[rows.tolist()]
        if isinstance(folds, FoldScheme):
            try:
                folds = _restrict_scheme(folds, rows)
            except ValueError as exc:
                raise ValueError(
                    "The spread search reads only the rows with an out-of-fold "
                    "prediction, and the supplied FoldScheme restricted to them is not "
                    f"valid: {exc}") from exc
    return features.with_columns(pl.Series(spread_col, t)), w if weighted else None, folds


def fit_double_model(
    df: pl.DataFrame,
    target: str,
    *,
    family: Any,
    name: str,
    weights: np.ndarray | None,
    folds: int | FoldScheme,
    groups: Any,
    time: str | None,
    seed: int,
    surrogate: Any,
    copula: bool,
    options: dict[str, Any],
    constraints: dict,
) -> DoubleModel:
    """Fit the mean and spread searches and alternate them; see the module docstring.

    ``options`` holds autofit's stage options (radial_kernel, include_radial,
    include_tree, tree_maxdepth, max_pairs, max_mstop, nu, gate,
    retain_fold_models), passed to both searches.
    """
    from mboostrs.staged import autofit

    if copula:
        raise ValueError(
            "autofit(copula=True) takes a one-parameter family; a location-scale "
            "family already models the spread. Pass one or the other.")
    if name not in DOUBLE_MODEL_FAMILIES:
        raise NotImplementedError(
            f"autofit fits a location-scale family as a double model for "
            f"{', '.join(DOUBLE_MODEL_FAMILIES)}; got {name}. Fit other location-scale families with "
            f"mb.gamboostLSS.")
    fam = _family_object(family, name)
    y = df[target].cast(pl.Float64).to_numpy()
    if not np.all(np.isfinite(y)):
        raise ValueError(f"The double model requires a finite response in {target!r}.")
    if name in ("GammaLSS", "LogNormalLSS") and np.any(y <= 0):
        raise ValueError(f"autofit(family={name}()) needs a positive response; "
                         f"{target!r} has values <= 0.")
    if name == "NBinomialLSS" and (np.any(y < 0) or np.any(y != np.floor(y))):
        raise ValueError("autofit(family=NBinomialLSS()) needs non-negative integer counts.")
    raw_data = df
    if name == "LogNormalLSS":
        y = np.log(y)
        df = df.with_columns(pl.Series(target, y))
    w0 = np.ones(df.height) if weights is None else np.asarray(weights, dtype=np.float64)
    mean_family = {"GammaLSS": "gammareg", "NBinomialLSS": "nbinomial"}.get(name, "gaussian")
    features = df.drop(target)
    spread_col = _unique_column("spread_target", set(df.columns))
    common = dict(folds=folds, groups=groups, time=time, seed=seed, **options)

    mean = cast("StagedBoostModel", autofit(
        df, target, family=mean_family, surrogate=surrogate, weights=weights,
        **common, **constraints.get("mu", {})))
    expert, spread_evidence = None, {"source": "residuals"}
    if mean.surrogate_used == "kumo":
        from mboostrs._double_kumo import kumo_targets

        expert, spread_evidence = kumo_targets(raw_data, target, name, surrogate, folds,
                                               groups, time, seed, weights)
    initial_mean = mean
    mean_specs = [stage.spec for stage in mean.active_stages]
    rounds: list[dict[str, Any]] = []
    previous: tuple | None = None
    converged = False
    spread = None
    for r in range(MAX_ROUNDS):
        if spread is None or expert is None or name == "NBinomialLSS":
            if expert is None:
                oof = mean.oof_predictions()
                rows = np.flatnonzero(np.isfinite(oof))
                targets = _spread_target(name, y[rows], oof[rows])
            else:
                rows = np.flatnonzero(np.isfinite(expert))
                targets = expert[rows]
                if name == "NBinomialLSS":
                    oof = mean.oof_predictions()
                    rows = rows[np.isfinite(oof[rows])]
                    targets = expert[rows] / oof[rows] ** 2
            frame, spread_w, spread_folds = _spread_frame(
                features, spread_col, targets, w0, rows, weighted=weights is not None, folds=folds)
            spread = cast("StagedBoostModel", autofit(
                frame, spread_col, family="gammareg", surrogate="none",
                weights=spread_w, **{**common, "folds": spread_folds},
                **constraints.get("sigma", {})))
        terms = (_selected_terms(mean), _selected_terms(spread))
        rounds.append({"round": r, "mean_terms": list(terms[0]),
                       "spread_terms": list(terms[1])})
        if terms == previous:
            converged = True
            break
        previous = terms
        if r == MAX_ROUNDS - 1:
            break
        disp = spread.predict(features)
        if name == "NBinomialLSS":
            disp = disp * mean.predict(features) ** 2
        from mboostrs._rust import double_mean_weights

        w = np.asarray(double_mean_weights(w0.tolist(), disp.tolist()))
        mean = initial_mean._refit_stages(df, mean_specs, weights=w, folds=folds)
        mean = initial_mean._carry_notes(mean)
    assert spread is not None
    result = DoubleModel(family=fam, target=target, mean_model=mean, spread_model=spread,
                         rounds=rounds, converged=converged, weighted=weights is not None)
    result.spread_evidence = spread_evidence
    result._spread_rows = tuple(int(i) for i in rows)
    result._spread_response = frame[spread_col].to_numpy()
    result._spread_target = spread_col
    result._training_hashes = raw_data.hash_rows().to_numpy()
    if name == "StudentTLSS":
        residuals = (y - mean.oof_predictions())[rows]
        variance = spread.oof_predictions()
        valid = np.isfinite(residuals) & np.isfinite(variance) & (w0[rows] > 0)
        if np.any(valid):
            result._df = _student_df(fam, residuals[valid], variance[valid], w0[rows][valid])
    return result


class DoubleModel:
    """A distributional fit from two staged models and an optional joint refit.

    ``mean_model`` predicts ``mu``; ``spread_model`` predicts the variance
    (``GaussianLSS``) or the dispersion ``phi`` (``GammaLSS``). ``params``
    returns them on the family's scale: ``sigma`` is the standard deviation
    for ``GaussianLSS`` and the shape ``1 / phi`` for ``GammaLSS``.
    ``rounds`` records the terms each round selected; ``converged`` says
    whether the last two rounds selected the same terms. For log-normal
    responses these staged models fit location and variance on the log scale.
    With NBinomialLSS, ``sigma`` is the size and the spread model fits
    relative variance, including the Poisson component. StudentTLSS adds
    constant degrees of freedom and returns the t scale as ``sigma``.

    ``joint_refit`` records the paired held-out scores and selected method.
    Predictions use ``joint_model`` when the comparison selected one.
    """

    _spread_rows: tuple[int, ...]
    _spread_response: np.ndarray
    _spread_target: str
    _training_hashes: np.ndarray

    def __init__(self, *, family: Any, target: str, mean_model: StagedBoostModel,
                 spread_model: StagedBoostModel,
                 rounds: list[dict[str, Any]], converged: bool, weighted: bool) -> None:
        self.family = family
        self.target = target
        self.mean_model = mean_model
        self.spread_model = spread_model
        self.rounds = rounds
        self.converged = converged
        self.weighted = weighted
        self._joint: JointFit | None = None
        self.joint_refit: dict[str, Any] | None = None
        self.budget_note: str | None = None
        self.phase_seconds: dict[str, float] | None = None
        self.family_selection: dict[str, Any] | None = None
        self.spread_evidence: dict[str, Any] = {"source": "residuals"}
        self._df = 100.0

    @property
    def surrogate_used(self) -> str:
        """``"kumo"`` when Kumo proposed the terms of the mean model, else ``"none"``."""
        return self.mean_model.surrogate_used or "none"

    @property
    def surrogate_note(self) -> str | None:
        """Why Kumo was not used under ``surrogate="auto"``, or None."""
        return self.mean_model.surrogate_note

    @property
    def joint_model(self):
        """The fitted joint model when cross-validation selected it."""
        return None if self._joint is None else self._joint.model

    @property
    def joint_formulas(self) -> dict[str, str] | None:
        """The parameter formulas used by the accepted joint fit."""
        return None if self._joint is None else self._joint.spec.formula.copy()

    def recipe(self):
        """Export the final staged and joint fit calls for independent replay."""
        from mboostrs._double_recipe import DoubleModelRecipe

        joint = None if self._joint is None else replace(self._joint.spec, data=None)
        return DoubleModelRecipe(
            target=self.target, family=self.family, mean=self.mean_model.refit_recipe(),
            spread=self.spread_model.refit_recipe(), joint=joint,
            spread_target=self._spread_target, spread_rows=self._spread_rows,
            spread_response=self._spread_response.copy(), training_hashes=self._training_hashes.copy(),
            metadata=dict(rounds=self.rounds.copy(), converged=self.converged, weighted=self.weighted,
                          family_selection=self.family_selection, spread_evidence=self.spread_evidence, df=self._df,
                          joint_refit=self.joint_refit))

    @property
    def cv_risk_note(self) -> str:
        """The caveat on the mean and spread models' ``cv_risk`` values.

        A double model has no single ``cv_risk`` of its own, but both staged
        models it carries were discovered by ``autofit`` searches that read
        all labels, so their risks are conditional and optimistic in the same
        way; this is the text ``autofit`` warns with when it returns one.
        """
        from mboostrs.staged import AUTOFIT_CV_RISK_WARNING

        return AUTOFIT_CV_RISK_WARNING

    @property
    def family_name(self) -> str:
        return type(self.family).__name__

    @property
    def formulas(self) -> dict[str, str]:
        """The kept stages' right-hand sides, joined, for ``mu`` and ``sigma``."""
        def rhs(m: StagedBoostModel) -> str:
            return " + ".join(s.spec.rhs for s in m.active_stages) or "1"
        return {"mu": rhs(self.mean_model), "sigma": rhs(self.spread_model)}

    @collecting_missingness()
    def params(self, newdata: Any) -> dict[str, np.ndarray]:
        """Distribution parameters per row of ``newdata``, on the family's scale."""
        from mboostrs.staged import _to_polars

        if self._joint is not None:
            return self._joint.predict(self, newdata)
        frame = _to_polars(newdata)
        mu = self.mean_model.predict(frame)
        result = {"mu": mu, "sigma": self._predict_sigma(frame, mu)}
        if self.family_name == "StudentTLSS":
            result["df"] = np.full_like(mu, self._df)
        return result

    def _predict_sigma(self, frame: pl.DataFrame, mu: np.ndarray | None = None) -> np.ndarray:
        disp = self.spread_model.predict(frame.drop(self.target, strict=False))
        if self.family_name == "GammaLSS":
            return 1.0 / disp
        if self.family_name == "NBinomialLSS":
            if mu is None:
                mu = self.mean_model.predict(frame)
            return 1.0 / np.maximum(disp - 1.0 / mu, 1e-6)
        if self.family_name == "StudentTLSS":
            disp = disp * (self._df - 2.0) / self._df
        return np.sqrt(disp)

    @collecting_missingness()
    def predict(self, newdata: Any, *, parameter: str = "mu") -> np.ndarray:
        """One distribution parameter per row, by default ``"mu"``."""
        if parameter not in self.family.param_names:
            raise ValueError(f"parameter must be one of {self.family.param_names}, got {parameter!r}")
        if self._joint is not None:
            return self._joint.predict(self, newdata, parameter=parameter)
        if parameter == "mu":
            return self.mean_model.predict(newdata)
        if parameter == "df" and self.family_name == "StudentTLSS":
            return self.params(newdata)["df"]
        if parameter == "sigma":
            from mboostrs.staged import _to_polars

            return self._predict_sigma(_to_polars(newdata))
        raise ValueError(f"No staged predictor for distribution parameter {parameter!r}.")

    def quantile(self, newdata: Any, p: float | np.ndarray) -> np.ndarray:
        """The ``p`` quantile per row; ``p`` is one probability or one per row."""
        params = self.params(newdata)
        probs = np.broadcast_to(np.asarray(p, dtype=np.float64), params["mu"].shape)
        if not np.all((0 < probs) & (probs < 1)):
            raise ValueError("p must be in (0, 1)")
        return self.family.quantile(probs, params)

    def prediction_interval(self, newdata: Any, level: float = 0.9) -> pl.DataFrame:
        """The central ``level`` interval and the median per row, as LSSModel gives it."""
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        alpha = (1.0 - level) / 2.0
        params = self.params(newdata)
        lower, median, upper = self.family.quantile(
            np.array([[alpha], [0.5], [1.0 - alpha]]), params)
        return pl.DataFrame({
            "index": np.arange(lower.shape[0]),
            "lower": lower,
            "median": median,
            "upper": upper,
            "level": np.full(lower.shape[0], level),
            "lower_prob": np.full(lower.shape[0], alpha),
            "upper_prob": np.full(lower.shape[0], 1.0 - alpha),
        })

    def log_density(self, newdata: Any, y: Any = None) -> np.ndarray:
        """Log density per row on the original response scale.

        ``y`` defaults to the response column of ``newdata``.
        """
        if y is None:
            from mboostrs.staged import _to_polars

            y = _to_polars(newdata)[self.target].to_numpy()
        y = np.asarray(y, dtype=np.float64)
        return -row_nll(self.family, y, self.params(newdata))

    def summary(self) -> str:
        f = self.formulas
        spread_name, scale = {
            "GammaLSS": ("phi", "1 / phi (shape)"),
            "LogNormalLSS": ("log-scale variance", "sqrt(log-scale variance)"),
            "StudentTLSS": ("variance", f"sqrt(variance * (df - 2) / df) with df={self._df:g}"),
            "NBinomialLSS": ("relative variance", "1 / dispersion (size)"),
        }.get(self.family_name, ("variance", "sqrt(variance)"))
        lines = [
            f"DoubleModel({self.family_name}) for {self.target!r}"
            + (", weighted" if self.weighted else ""),
            f"  mu    ~ {f['mu']}",
            f"  {spread_name} ~ {f['sigma']}",
            f"  sigma = {scale}",
            f"  rounds: {len(self.rounds)}; terms "
            + ("repeated (converged)" if self.converged else "still changing at the last round"),
            f"  {self.cv_risk_note}",
        ]
        for r in self.rounds:
            lines.append(f"    round {r['round']}: {len(r['mean_terms'])} mean terms, "
                         f"{len(r['spread_terms'])} spread terms selected")
        if self.family_selection is not None:
            lines.append(f"  family selection (held-out scores): {self.family_selection}")
        if self.spread_evidence != {"source": "residuals"}:
            lines.append(f"  spread evidence: {self.spread_evidence}")
        if self.joint_refit is not None:
            info = self.joint_refit
            lines.append(f"  joint refit: {info['selected']} (requested {info['requested']})")
            for label, key in (("double model", "double_score"), ("joint candidate", "joint_score")):
                if info[key] is not None:
                    lines.append(f"    {label} held-out NLL: {info[key]:.6g}")
            if info["note"]:
                lines.append(f"    {info['note']}")
            fallback = next((fold["fallback"] for fold in info["folds"] if fold["fallback"]), None)
            if fallback and fallback != info["note"]:
                lines.append(f"    boosting fallback in training CV folds: {fallback}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"DoubleModel({self.family_name}, target={self.target!r}, "
                f"rounds={len(self.rounds)}, converged={self.converged})")
