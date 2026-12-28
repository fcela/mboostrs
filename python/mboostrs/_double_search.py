"""Training-fold comparisons for distributional autofit."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from mboostrs._names import split_terms, split_top_level
from mboostrs._refit import RefitSpec
from mboostrs.double_model import DoubleModel, fit_double_model, row_nll
from mboostrs.folds import FoldScheme, known_group_folds

_FIT_ERRORS = (NotImplementedError, ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
_HEAVY_TAIL_RATIO = 2.8  # A normal distribution has a ratio of about 2.44.


def _boosted_terms(terms: list[str]) -> list[str]:
    """Split univariate splines into a linear term and a one-df smooth."""
    matched = []
    for term in terms:
        call = re.fullmatch(r"bbs\s*\((.*)\)", term)
        if call is None or "%X%" in term:
            matched.append(term)
            continue
        col, *kwargs = [value.strip() for _, value in split_top_level(call[1], ",")]
        options = {key.strip(): value.strip() for key, _, value in (kw.partition("=") for kw in kwargs)}
        if options.keys() & {"by", "lambda", "lambda_value", "boundary_knots"} or not re.fullmatch(r"\w+", col):
            matched.append(term)
            continue
        options.update(df="1", center="TRUE")
        args = ", ".join(f"{key}={value}" for key, value in options.items())
        matched.extend((f"bols({col})", f"bbs({col}, {args})"))
    return list(dict.fromkeys(matched))


def _parameter_terms(model, parameter: str, env: dict) -> list[str]:
    terms = []
    for i, stage in enumerate(model.active_stages):
        rhs = stage.spec.rhs
        for key, value in (stage.spec.env or {}).items():
            # The two searches can both call their independent ARD weights "ard".
            if re.search(rf"\bweights\s*=\s*{re.escape(key)}\b", rhs):
                symbol = f"ard_{parameter}_{i}"
                rhs = re.sub(rf"(\bweights\s*=\s*){re.escape(key)}\b", rf"\g<1>{symbol}", rhs)
                env[symbol] = value
            elif key in env and env[key] is not value:
                raise NotImplementedError(f"the joint formulas use different values for env symbol {key!r}")
            else:
                env[key] = value
        terms.extend(split_terms(rhs))
    return list(dict.fromkeys(terms))


@dataclass(frozen=True)
class JointFit:
    model: Any
    spec: RefitSpec
    fallback: str | None = None
    at_boundary: bool = False

    def predict(self, base: DoubleModel, data, *, parameter=None):
        from mboostrs.staged import _to_polars

        return self.model.predict(_joint_frame(base, _to_polars(data), self.spec.formula),
                                  parameter=parameter, type="response",
                                  unseen_levels=base.mean_model.unseen_levels, extrapolation="clip")


def _joint_frame(base: DoubleModel, data: pl.DataFrame, formulas: dict[str, str]) -> pl.DataFrame:
    from mboostrs.formula import parse_response, term_variables

    mean = base.mean_model._prepare_newdata(data)
    spread = base.spread_model._prepare_newdata(data.drop(base.target, strict=False))
    sigma_columns = term_variables(formulas["sigma"].partition("~")[2])
    mean_columns = set(term_variables(formulas["mu"].partition("~")[2]))
    columns = []
    for col in sigma_columns:
        values = spread[col]
        if col in mean_columns and not values.equals(mean[col]):
            raise NotImplementedError(f"the two joint formulas transform {col!r} differently")
        columns.append(values)
    if base.target in data.columns:
        mean = mean.drop(base.mean_model.target, strict=False)
        target = parse_response(formulas["mu"])
        if not isinstance(target, str):
            raise ValueError("A joint double model requires a single response column.")
        columns.append(data[base.target].cast(pl.Float64).alias(target))
    return mean.with_columns(columns)


def _fit_joint(base: DoubleModel, data, weights, method, *, folds, seed, nu, max_mstop) -> JointFit:
    from mboostrs.direct_gam import _formula_terms
    from mboostrs.explore import tune_mstop
    from mboostrs.formula import term_variables

    env: dict = {}
    mu = _parameter_terms(base.mean_model, "mu", env)
    sigma = _parameter_terms(base.spread_model, "sigma", env)
    target = base.mean_model.target
    variables = set(term_variables(" + ".join(mu + sigma)))
    if target in variables:
        from mboostrs.double_model import _unique_column

        variables.update(base.mean_model._prepare_newdata(data).columns)
        variables.update(base.spread_model._prepare_newdata(data.drop(base.target)).columns)
        target = _unique_column("joint_response", variables)
    formulas = {"mu": f"{target} ~ " + (" + ".join(mu) or "1"),
                "sigma": f"{target} ~ " + (" + ".join(sigma) or "1")}
    if base.family_name == "StudentTLSS":
        formulas["df"] = f"{target} ~ 1"
    frame = _joint_frame(base, data, formulas)
    kwargs = dict(family=base.family, weights=weights, na_action="impute", env=env)
    fallback = None
    if method == "reml":
        try:
            for formula in formulas.values():
                _formula_terms(formula, frame)
            spec = RefitSpec("gamlss", formulas, frame, kwargs, metadata={"conditional_on_selection": True})
            return JointFit(spec.build(), spec)
        except NotImplementedError as exc:
            fallback = str(exc)
    formulas.update(mu=f"{target} ~ " + (" + ".join(_boosted_terms(mu)) or "1"),
                    sigma=f"{target} ~ " + (" + ".join(_boosted_terms(sigma)) or "1"))
    frame = _joint_frame(base, data, formulas)
    # The tuning engine multiplies a supplied fold's in-bag weights by the
    # case weights on the fit. Pass fold membership when the same weights
    # were already used to build the inner scheme.
    if isinstance(folds, FoldScheme) and weights is not None and folds.base_weights is not None:
        from dataclasses import replace

        if np.array_equal(folds.base_weights, weights):
            normalized = np.divide(folds.weights, weights[:, None], out=np.zeros_like(folds.weights),
                                   where=weights[:, None] > 0)
            folds = replace(folds, weights=normalized, base_weights=None)
    tuned = tune_mstop(formulas, frame, folds=folds, seed=seed, nu=nu, max_mstop=max_mstop, **kwargs)
    spec = RefitSpec("gamboostLSS", formulas, frame, {**kwargs, "nu": nu, "mstop": tuned.mstop})
    return JointFit(tuned.model, spec, fallback, tuned.at_boundary)


def _inner_design(scheme, train, n, seed, weights):
    from mboostrs.explore import _inner_folds

    if scheme is not None and scheme.known_groups is not None:
        return known_group_folds(scheme.known_groups[train], B=3, seed=seed, weights=weights)
    mask = np.zeros(n, dtype=bool)
    mask[train] = True
    return _inner_folds(scheme, mask, seed, weights) or min(3, len(train))


def _tail_ratio(model, data, weights):
    """Read the expert quantiles when calibrated, otherwise use OOF residuals."""
    if model.spread_evidence["source"] == "kumo":
        return model.spread_evidence["tail_ratio"]
    y = data[model.target].cast(pl.Float64).to_numpy()
    mu = model.mean_model.oof_predictions()
    oof_variance = model.spread_model.oof_predictions()
    indices = np.asarray(model._spread_rows)
    ok = np.isfinite(oof_variance) & (oof_variance > 0) & np.isfinite(mu[indices])
    if weights is not None:
        ok &= weights[indices] > 0
    if np.count_nonzero(ok) < 20:
        return None
    residual = (y[indices[ok]] - mu[indices[ok]]) / np.sqrt(oof_variance[ok])
    low, q1, q3, high = np.quantile(residual, [0.05, 0.25, 0.75, 0.95])
    return float((high - low) / (q3 - q1)) if q3 > q1 else None


@dataclass(frozen=True)
class _Search:
    data: pl.DataFrame
    target: str
    family: Any
    names: tuple[str, ...]
    weights: np.ndarray | None
    folds: int | FoldScheme
    groups: Any
    time: str | None
    seed: int
    surrogate: Any
    copula: bool
    options: dict
    method: str
    constraints: dict
    budget: Any

    def fit(self, name, data, weights, folds):
        return fit_double_model(
            data, self.target, name=name, family=name if self.family == "auto_lss"
            else self.family, weights=weights, folds=folds, groups=self.groups, time=self.time,
            seed=self.seed, surrogate=self.surrogate, copula=self.copula, options=self.options,
            constraints=self.constraints)

    def joint(self, base, data, weights, folds):
        return _fit_joint(base, data, weights, self.method, folds=folds, seed=self.seed,
                          nu=self.options["nu"], max_mstop=self.options["max_mstop"])

    def compare(self, name, y, splits, scheme, *, use_crps, required):
        from mboostrs.distribution_evaluation import _crps

        baseline, challenger, total, family_score = 0.0, 0.0, 0.0, 0.0
        comparisons, failure, tails = [], None, []
        for k, (train, held) in enumerate(splits):
            if self.budget.expired():
                if failure is None and self.method != "none":
                    failure = (f"budget_seconds={self.budget.budget_seconds:g} spent after "
                               f"{k} of {len(splits)} comparison folds")
                    self._skip_joint()
                if not required:
                    break
            self.budget.event("joint_refit" if not required else "family_comparison", "started",
                              family=name, fold=k + 1, folds=len(splits))
            w_train = None if self.weights is None else self.weights[train]
            w_held = np.ones(held.size) if self.weights is None else self.weights[held]
            judged = w_held > 0
            held, w_held = held[judged], w_held[judged]
            if held.size == 0:
                continue
            train_frame, held_frame = self.data[train.tolist()], self.data[held.tolist()]
            inner = _inner_design(scheme, train, len(y), self.seed + k, w_train)
            fit_folds = inner if isinstance(self.folds, FoldScheme) else inner.n_folds if isinstance(
                inner, FoldScheme) else inner
            base = self.fit(name, train_frame, w_train, fit_folds)
            params = base.params(held_frame)
            fold_base = float(w_held @ row_nll(base.family, y[held], params))
            family_score += float(w_held @ _crps(base.family, y[held], params)) if use_crps else fold_base
            if not np.isfinite(fold_base) or not np.isfinite(family_score):
                raise ValueError(f"{name} has nonfinite held-out log loss in fold {k + 1}")
            baseline += fold_base
            mass = float(w_held.sum())
            total += mass
            if name == "GaussianLSS":
                tail = _tail_ratio(base, train_frame, w_train)
                if tail is not None:
                    tails.append(tail)
            if self.method == "none" or failure is not None:
                continue
            try:
                joint = self.joint(base, train_frame, w_train, inner)
                fold_joint = float(w_held @ row_nll(base.family, y[held], joint.predict(base, held_frame)))
                if not np.isfinite(fold_joint):
                    raise ValueError("nonfinite held-out log loss")
            except _FIT_ERRORS as exc:
                failure = f"fold {k + 1}: {exc}"
                continue
            challenger += fold_joint
            comparisons.append(dict(fold=k + 1, rows=held.size, weight=mass,
                                    double_nll=fold_base / mass, joint_nll=fold_joint / mass,
                                    method=joint.spec.kind, fallback=joint.fallback))
        if total == 0 and not required and failure is not None:
            return dict(score=float("inf"), double_nll=None, tails=tails, joint_nll=None,
                        folds=[], note=failure)
        if total == 0:
            raise ValueError("No positively weighted held-out rows for distributional comparison.")
        return dict(score=family_score / total, double_nll=baseline / total, tails=tails,
                    joint_nll=challenger / total if comparisons and failure is None else None,
                    folds=comparisons, note=failure)

    def _skip_joint(self):
        if "joint_refit" not in self.budget.skipped:
            self.budget.skipped.append("joint_refit")

    def final(self, name):
        self.budget.event("double_model", "started", family=name)
        model = self.fit(name, self.data, self.weights, self.folds)
        self.budget.event("double_model", "finished", family=name)
        return model

    def run(self):
        from mboostrs.staged import _normalize_groups, _resolve_fold_splits, _validate_time_col

        y = self.data[self.target].cast(pl.Float64).to_numpy()
        auto = isinstance(self.family, str) and self.family.strip().lower() == "auto_lss"
        name = self.names[0]
        evidence = {}
        use_crps = auto and "NBinomialLSS" in self.names
        # Under a budget a named family is fitted first, so a spent budget can only
        # cost the comparison with the joint refit. "auto_lss" compares families first.
        model = None if auto or self.budget.budget_seconds is None else self.final(name)
        if auto or self.method != "none":
            groups = _normalize_groups(self.groups, self.data.columns, self.target)
            time = _validate_time_col(self.time, self.data.columns, self.target)
            splits, scheme, _, _ = _resolve_fold_splits(
                self.data, y, folds=self.folds, groups=groups, time_col=time,
                stratified=False, seed=self.seed, weights=self.weights)
            candidates = list(self.names)
            for family in candidates:
                try:
                    result = self.compare(family, y, splits, scheme, use_crps=use_crps, required=auto)
                except _FIT_ERRORS as exc:
                    evidence[family] = dict(score=float("inf"), note=str(exc), double_nll=None,
                                            joint_nll=None, folds=[])
                    continue
                evidence[family] = result
                if auto and result["tails"] and np.median(result["tails"]) > _HEAVY_TAIL_RATIO:
                    candidates.append("StudentTLSS")
            name = min(evidence, key=lambda family: evidence[family]["score"])
            selected = evidence[name]
            if auto and not np.isfinite(selected["score"]):
                raise ValueError(f"Every distributional candidate failed: {evidence}")
        if model is None:
            model = self.final(name)
        if auto:
            metric = "crps" if use_crps else "nll"
            model.family_selection = {
                family: {metric: row["score"] if np.isfinite(row["score"]) else None,
                         "note": row["note"], "tail_ratios": row.get("tails", [])}
                for family, row in evidence.items()
            }
        if self.method == "none":
            return model
        candidate = selected["joint_nll"]
        info = dict(requested=self.method, selected="none", metric="negative log-likelihood",
                    double_score=selected["double_nll"], joint_score=candidate,
                    folds=selected["folds"], note=selected["note"])
        if candidate is not None and candidate < selected["double_nll"] and self.budget.expired():
            info["note"] = f"budget_seconds={self.budget.budget_seconds:g} spent before the final joint fit"
            self._skip_joint()
        elif candidate is not None and candidate < selected["double_nll"]:
            try:
                joint_folds = scheme if scheme is not None else self.folds
                model._joint = self.joint(model, self.data, self.weights, joint_folds)
                kind = model._joint.spec.kind
                info.update(selected="reml" if kind == "gamlss" else "boosting", note=model._joint.fallback,
                            at_boundary=model._joint.at_boundary)
            except _FIT_ERRORS as exc:
                info["note"] = f"final joint fit: {exc}"
        model.joint_refit = info
        return model


def search_double_model(data, target, *, family, name, weights, folds, groups, time,
                        seed, surrogate, copula, options, method, constraints, budget):
    auto = name == "auto_lss"
    if auto:
        family = name
        values = data[target].cast(pl.Float64).to_numpy()
        names = ("GaussianLSS", "GammaLSS", "LogNormalLSS") if np.all(values > 0) else ("GaussianLSS",)
        if np.all((values >= 0) & (values == np.floor(values))):
            names += ("NBinomialLSS",)
    else:
        names = (name,)
    return _Search(data, target, family, names, weights, folds, groups, time, seed,
                   surrogate, copula, options, method, constraints, budget).run()
