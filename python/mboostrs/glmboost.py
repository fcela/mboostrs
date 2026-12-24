"""GLMBoost model class and glmboost() function."""

from __future__ import annotations

import sys
import warnings
from typing import cast

import numpy as np

from mboostrs._boost_data import (
    _binomial_cbind_response,
    _breslow_baseline_of,
    _confint_groups,
    _drop_aligned,
    _extract_column,
    _frame_length,
    _is_binomial_cbind,
    _is_vector_offset,
    _nonfinite_message,
    _prepare_offset,
    _replay_transforms,
    _resolve_prediction_offset,
    _stack_columns,
    _survival_fit_response,
    np_all_finite,
)
from mboostrs._comparison_identity import fit_identity
from mboostrs._control import BoostControl, as_control, boost_control, step_kwargs
from mboostrs._model_api import capture_fit_warnings
from mboostrs._names import quote_name
from mboostrs._rust import coef_glmboost_py as _coef_glmboost
from mboostrs._rust import cv_weights as _cv_weights
from mboostrs._rust import predict_glmboost_path as _predict_glmboost_path
from mboostrs._weights import normalize_weights
from mboostrs._workflow import call_fit, fit_checkpoint
from mboostrs.families import (
    Cindex,
    CoxPH,
    Gaussian,
    Gehan,
    Loglog,
    Lognormal,
    Weibull,
    _family_params,
    _family_rust_name,
    _inverse_link,
    prediction_scale_text,
)
from mboostrs.formula import expand_formula, parse_formula
from mboostrs.gamboost import GAMBoostModel, _fit_gamboost_specs
from mboostrs.interactions import reject_factor_by
from mboostrs.learners import _DesignColumn, _InterceptColumn
from mboostrs.report import ExecutionReport
from mboostrs.transforms import (
    TransformRecipe,
    apply_recipe,
    encode_factors,
    expand_factor_dummies,
    extract_transforms,
    fit_recipe,
    impute_missing,
)
from mboostrs.transforms import display_names as _display_names


class GLMBoostModel(GAMBoostModel):
    """Fitted gradient boosting model with one linear learner per design column.

    A `GAMBoostModel` whose learners are the columns of the `glmboost`
    design matrix. The methods it overrides report what R's `glmboost`
    reports, which differs from `gamboost` where the intercept is a learner
    of its own (`coef`, `predict_path`).
    """

    # Whether the design has an intercept column; set by `glmboost`.
    _intercept: bool

    def __init__(
        self,
        formula: str,
        family,
        control: BoostControl,
        response_name: str | tuple[str, ...],
        learner_names: list[str],
        fitted: np.ndarray,
        risk: np.ndarray,
        selected: list[int],
        coefficients: list[np.ndarray],
        offset: float,
        nu: float,
        data=None,
        weights: np.ndarray | None = None,
        predictor_names: list[str] | None = None,
        centering_means: list[float] | None = None,
        nuisance_vec: list[float] | None = None,
        nuisance_vec_path: list[list[float]] | None = None,
        learner_store=None,
        execution_report: dict | ExecutionReport | None = None,
    ):
        predictor_names = list(predictor_names or [])
        centering_means = (list(centering_means) if centering_means is not None
                           else [0.0] * len(predictor_names))
        learners = _design_learners(
            predictor_names, centering_means,
            intercept=bool(learner_names) and learner_names[0] == "(Intercept)")
        super().__init__(
            formula=formula,
            family=family,
            control=control,
            response_name=response_name,
            learner_names=learner_names,
            learner_types=["bols"] * len(learners),
            fitted=fitted,
            risk=risk,
            selected=selected,
            coefficients=coefficients,
            offset=offset,
            nu=nu,
            data=data,
            weights=weights,
            learners_spec=learners,
            family_sigma=_nuisance_or_none(nuisance_vec),
            family_sigma_path=_nuisance_path_or_none(nuisance_vec_path),
            learner_store=learner_store,
            execution_report=execution_report,
        )
        self._predictor_names = predictor_names
        self._centering_means = centering_means
        self._nuisance_vec = list(nuisance_vec) if nuisance_vec is not None else []
        self._nuisance_vec_path = list(nuisance_vec_path) if nuisance_vec_path is not None else []

    def _newdata_eta(self, newdata, *, mstop, buser_newdata, extrapolation,
                     unseen_levels, offset):
        """The link-scale prediction at new rows.

        Through the learner store when one can be rebuilt. A model saved
        before the two classes merged carries no training columns to rebuild
        one from, and predicts from its linear predictor instead: the
        intercept plus each column, centered, times its summed coefficient.
        """
        if self._replay_frame() is not None or self._learner_store is not None:
            return super()._newdata_eta(
                newdata, mstop=mstop, buser_newdata=buser_newdata,
                extrapolation=extrapolation, unseen_levels=unseen_levels,
                offset=offset)
        n_rows = _frame_length(newdata, "newdata")
        k = self.mstop if mstop is None else min(int(mstop), self.mstop)
        beta = np.zeros(len(self._learner_names))
        for idx, coef in zip(self._selected[:k], self._coefficients[:k], strict=False):
            beta[idx] += self._nu * float(np.ravel(coef)[0])
        intercept = bool(self._learner_names) and self._learner_names[0] == "(Intercept)"
        eta = np.full(n_rows, beta[0] if intercept else 0.0)
        for j, (name, centering) in enumerate(
                zip(self._predictor_names, self._centering_means, strict=True)):
            column = np.asarray(_extract_column(newdata, name), dtype=np.float64)
            eta = eta + beta[j + int(intercept)] * (column - centering)
        return eta + _resolve_prediction_offset(
            self._offset, offset, self._family, n_rows, requires_explicit=True)




    @property
    def coefficients_(self) -> dict[str, float]:
        """The summed coefficient of each selected predictor, without the
        centering correction of :meth:`coef`.

        For ``Binomial`` the values are on mboost's half log-odds scale (its
        -1/+1 coding of the response): twice a value is the log-odds ratio.
        The first read of a model's coefficients, here, in :meth:`coef` or in
        :meth:`coef_path`, says so in a ``UserWarning``.
        """
        from mboostrs.families import maybe_warn_coef_scale

        maybe_warn_coef_scale(self, "coefficients_")
        coefs: dict[str, float] = {}
        for name in self._learner_names:
            coefs[name] = 0.0
        for idx, coef in zip(self._selected, self._coefficients, strict=False):
            name = self._learner_names[idx]
            coefs[name] += self._nu * coef.item()
        return {k: v for k, v in coefs.items() if v != 0.0}

    # ── Milestone 8: extraction / inspection ──────────────────────

    def predict_path(self, grid, *, newdata=None, type="link"):
        """Predicted values at every `mstop` in `grid`, in one pass.

        Equivalent to ``[self.predict(newdata=newdata, mstop=k, type=type)
        for k in grid]`` but shares one incremental sweep over the boosting
        path instead of redoing the full design-application loop per grid
        point — the difference matters for sweeps with many grid points
        (path plots, manual early-stopping inspection) on models with many
        candidate predictors. Only the ``aggregate="sum"``/no-``which``
        case is supported; use `predict()` per grid point for per-learner
        contributions.

        Parameters
        ----------
        grid : sequence of int
            `mstop` values to evaluate. Need not be sorted; values above
            `self.mstop` are clamped to the full path.
        newdata : dict or DataFrame, optional
            New observations. If None, predicts on the training data.
        type : {"link", "response"}
            Link-scale or response-scale predictions.

        Returns
        -------
        np.ndarray of shape (len(grid), n)
        """
        if type not in ("link", "response"):
            raise ValueError(f"type must be 'link' or 'response', got {type!r}")
        source = self._data if newdata is None else newdata
        if self._predictor_names is None:
            raise ValueError("Cannot predict on new data: model was fitted without storing predictor names")
        x_cols = [_extract_column(source, name) for name in self._predictor_names]
        x_matrix = _stack_columns(x_cols, _frame_length(source, "newdata"))
        coefs_flat = [c.item() for c in self._coefficients]
        grid_list = [int(k) for k in grid]
        eta = np.asarray(
            _predict_glmboost_path(
                self._offset,
                self._core_selected(),
                coefs_flat,
                self._nu,
                x_matrix,
                grid_list,
                self._centering_means,
            ),
            dtype=np.float64,
        )
        if type == "response":
            return np.stack([_inverse_link(row, self._family) for row in eta])
        return eta

    def _prediction_offset(self, offset, n_rows, *, requires_explicit):
        """The offset a prediction starts from, validated against its rows."""
        return _resolve_prediction_offset(
            self._offset, offset, self._family, n_rows,
            requires_explicit=requires_explicit)

    def coef(self, which=None, off2int=False, aggregate="sum"):
        """Extract coefficients per predictor.

        which: predictor name(s) or index/indices. None = all non-zero.
        off2int: if True, add offset to intercept coefficient.
        aggregate: "sum" (default) sums per-step coefs; "none" returns raw per-step list.
        Returns dict mapping predictor name -> coefficient value.

        For ``Binomial`` the coefficients are on mboost's half log-odds scale
        (its -1/+1 coding of the response): twice a coefficient is the
        log-odds ratio. The first call on such a model says so in a
        ``UserWarning``.
        """
        from mboostrs.families import maybe_warn_coef_scale

        maybe_warn_coef_scale(self)
        return self._coef(which, off2int, aggregate)

    def _coef(self, which=None, off2int=False, aggregate="sum"):
        """:meth:`coef` without the scale warning, for the package's own
        reads (the bootstrap of :meth:`confint` runs it on each replicate)."""
        names = self._learner_names
        if aggregate != "sum":
            # Single pass: build per-learner lists from one scan
            from collections import defaultdict

            per_learner = defaultdict(list)
            for sel, coef in zip(self._selected, self._coefficients, strict=False):
                per_learner[names[sel]].append(self._nu * coef.item())
            if which is not None:
                if isinstance(which, str):
                    which = [which]
                elif isinstance(which, int):
                    which = [names[which]]
                result = {}
                for w in which:
                    result[w] = per_learner.get(w, [])
                return result
            return {k: v for k, v in per_learner.items()}

        if which is not None:
            if isinstance(which, str):
                which = [which]
            elif isinstance(which, int):
                which = [names[which]]
            indices = []
            for w in which:
                if isinstance(w, int):
                    indices.append(w)
                elif isinstance(w, str):
                    try:
                        indices.append(names.index(w))
                    except ValueError:
                        raise ValueError(f"Unknown predictor: {w!r}") from None
                else:
                    raise TypeError(f"Invalid which element: {w!r}")
        else:
            indices = None

        coefs_flat = [c.item() for c in self._coefficients]
        cm = self._centering_means if self._centering_means else []
        if not getattr(self, "_intercept", True):
            # The core numbers the intercept 0 and folds the centering
            # correction into it. A fit without one (`y ~ x - 1`) is given an
            # unselected intercept slot, whose entry is dropped: mboost reports
            # the raw coefficients of such a fit.
            idx_vec, val_vec = _coef_glmboost(
                self._core_selected(), coefs_flat, self._nu, len(names) + 1, cm,
                False, self._offset,
                None if indices is None else [i + 1 for i in indices])
            return {names[i - 1]: v for i, v in zip(idx_vec, val_vec, strict=False) if i > 0}
        idx_vec, val_vec = _coef_glmboost(
            self._selected,
            coefs_flat,
            self._nu,
            len(names),
            cm,
            off2int,
            self._offset,
            indices,
        )
        return {names[i]: v for i, v in zip(idx_vec, val_vec, strict=False)}

    def _core_selected(self):
        """`selected` in the core's numbering, where learner 0 is the
        intercept: shifted by one for a fit without one (`y ~ x - 1`)."""
        if getattr(self, "_intercept", True):
            return self._selected
        return [int(i) + 1 for i in self._selected]

    def coef_path(self, which=None):
        """Compute cumulative coefficient paths over boosting iterations.

        Parameters
        ----------
        which : list of str, optional
            Predictor names. If None, includes all non-zero predictors.

        Returns
        -------
        dict
            Mapping predictor name -> 1D array of cumulative coefficients
            over iterations 0..mstop.

        For ``Binomial`` the paths are on mboost's half log-odds scale, as
        :meth:`coef` is: twice a value is the log-odds ratio. The first read
        of a model's coefficients says so in a ``UserWarning``.
        """
        from mboostrs.families import maybe_warn_coef_scale

        maybe_warn_coef_scale(self, "coef_path()")
        mstop = self.mstop
        names = self._learner_names

        if which is None:
            active_names = list(dict.fromkeys(names[s] for s in self._selected))
        elif isinstance(which, str):
            active_names = [which]
        else:
            active_names = list(which)

        name_to_col = {name: i for i, name in enumerate(active_names)}
        contrib = np.zeros((mstop + 1, len(active_names)))
        for i in range(mstop):
            j = self._selected[i]
            name = names[j]
            if name in name_to_col:
                contrib[i + 1, name_to_col[name]] = self._nu * self._coefficients[i].item()
        paths_arr = np.cumsum(contrib, axis=0)
        return {name: paths_arr[:, col] for name, col in name_to_col.items()}

    def plot_coef_path(self, which=None):
        """Plot coefficient paths.

        Parameters
        ----------
        which : list of str, optional
            Which predictors to plot.

        Returns
        -------
        alt.Chart
        """
        from mboostrs.plot import plot_coef_path

        return plot_coef_path(self, which=which)

    def confint(self, parm=None, level=0.95, B=1000, B_mstop=25, seed=None, n_jobs=1,
                groups=None, *, method="bootstrap"):
        """Bootstrap confidence intervals for coefficients.

        The cost is ``B * (B_mstop + 1)`` boosted fits, 26,000 with the
        defaults; pass a smaller ``B`` or ``B_mstop=0`` for a quick look. For a
        Cox model with linear terms, :func:`mboostrs.cause_specific_cox` gives
        hazard ratios with partial-likelihood standard errors from one
        unpenalized fit.

        parm: predictor name(s) to compute CIs for. None = all used.
        level: confidence level (default 0.95).
        B: number of bootstrap replications.
        B_mstop: number of inner CV folds for mstop selection (0 = skip).
        seed: random seed for reproducibility.
        method: "bootstrap". "refit" intervals are currently available through
            GAMBoostModel.confint on a gamboost fit; glmboost names this limit.
        n_jobs: bootstrap worker threads (1 = sequential, -1 = all CPUs). Results
            are independent of n_jobs (each replicate has its own seeded RNG).
            Most effective with B_mstop=0; when B_mstop>0 the inner CV is already
            parallel (rayon), so n_jobs>1 mainly contends and adds little.
        groups: a column name or one label per row. When given, every
            bootstrap sample (and every inner fold of the `B_mstop` tuning)
            draws whole groups with replacement instead of single rows, and a
            row's weight in a sample is its group's draw count times its
            model weight. Use it when rows are repeated measurements of a
            unit, since resampling such rows separately treats them as
            independent and gives intervals that are too narrow.
        Returns a dict with 'lower', 'upper', 'level', 'boot_coefs', and
        'resampled' ('rows' or 'groups').
        """
        if method not in ("bootstrap", "refit"):
            raise ValueError(f'method must be "bootstrap" or "refit", got {method!r}')
        if method == "refit":
            raise NotImplementedError(
                "confint(method='refit') is available for gamboost fits; "
                "glmboost currently provides boosted-coefficient bootstrap intervals")
        warnings.warn(
            "Bootstrap intervals for boosted coefficients can under-cover: "
            "shrinkage and selection bias remain in the replicated fits. "
            "For gamboost fits, confint(method='refit') provides conditional "
            "REML-refit partial-effect intervals.",
            UserWarning, stacklevel=2)
        from mboostrs._bootstrap import AT_CAP, FAILED, UNTUNED, BootstrapTally, bootstrap_outcome
        from mboostrs._parallel import parallel_map
        from mboostrs._refit import refit_spec as _refit_spec

        def mstop_fn(cvr):
            return cvr.optimal_mstop

        which_names = parm
        if which_names is None:
            from mboostrs.families import quiet_coef_scale

            with quiet_coef_scale():
                which_names = list(self.coef().keys())
        elif isinstance(which_names, str):
            which_names = [which_names]

        names = self._learner_names
        which_indices = []
        for w in which_names:
            if isinstance(w, int):
                which_indices.append(w)
            elif isinstance(w, str):
                try:
                    which_indices.append(names.index(w))
                except ValueError:
                    raise ValueError(f"Unknown predictor: {w!r}") from None

        n = len(self._fitted)
        model_weights = self.model_weights()
        # The outer draw is R's `cv(model.weights(object), B = B)`: multinomial
        # counts with probabilities proportional to the model's own weights, so
        # a row the fit gave no weight is never drawn. It used to be
        # `binomial(1, 0.5, n)`, which ignores those weights entirely -- on a
        # fit where half the rows carry weight zero, the replicates fitted all
        # of them and produced an interval that did not contain the estimate.
        group_labels = _confint_groups(self, groups, n)
        if group_labels is None:
            outer = _cv_weights(n, "bootstrap", B, prob=0.5,
                                seed=42 if seed is None else int(seed),
                                weights=model_weights)
        else:
            from mboostrs._bootstrap import group_bootstrap_counts

            weights_now = np.asarray(model_weights, dtype=np.float64)
            outer = group_bootstrap_counts(
                group_labels, weights_now > 0, B,
                42 if seed is None else int(seed),
            ) * weights_now[:, None]
        seeds = np.random.SeedSequence(seed if seed is not None else 42).spawn(B)
        coefficients = np.full((B, len(which_indices)), np.nan)
        col_names = [names[i] for i in which_indices]

        spec = _refit_spec(self)
        tally = BootstrapTally(B=B)

        def _one(b):
            # Independent RNG per replicate -> thread-safe and n_jobs-invariant.
            child = np.random.default_rng(seeds[b])
            w_boot = np.ascontiguousarray(outer[:, b], dtype=np.float64)
            try:
                # Through the refit spec, so `weight_policy`, `center`,
                # `na_action` and the rest of the fit's hyperparameters reach
                # the replicate. Rebuilding the call by hand here dropped them.
                mod_b = spec.build(weights=w_boot, control=self._control)
                if B_mstop > 0:
                    if group_labels is None:
                        folds_b = _cv_weights(n, "bootstrap", B_mstop, 0.5, int(child.integers(0, 2**31)), w_boot)
                    else:
                        # Counts only: cvrisk multiplies the folds by the
                        # replicate's own weights.
                        from mboostrs._bootstrap import group_bootstrap_counts

                        folds_b = group_bootstrap_counts(
                            group_labels, w_boot > 0, B_mstop, int(child.integers(0, 2**31)))
                    try:
                        # Inner CV runs sequentially when the outer bootstrap loop
                        # is threaded, so the two axes never oversubscribe cores.
                        cvr = mod_b.cvrisk(folds=folds_b, parallel=(n_jobs in (None, 1)),
                                           _inner=True)
                        if cvr.at_boundary():
                            tally.mark(b, AT_CAP)
                        mod_b = mod_b[: mstop_fn(cvr)]
                    except (ValueError, RuntimeError, KeyError,
                            np.linalg.LinAlgError) as exc:
                        # The replicate still contributes, at the outer mstop.
                        tally.mark(b, UNTUNED, exc)
                coefs_b = mod_b._coef(off2int=True)
                return np.array([coefs_b.get(names[idx], 0.0) for idx in which_indices])
            except (ValueError, RuntimeError, KeyError,
                    np.linalg.LinAlgError) as exc:
                # A resample can be degenerate -- every row carrying a level
                # dropped, a singular design -- which is part of the method
                # rather than a defect, so one failure must not end the run.
                tally.mark(b, FAILED, exc)
                return None

        for b, row in enumerate(parallel_map(_one, range(B), n_jobs)):
            if row is not None:
                coefficients[b, :] = row

        counts = bootstrap_outcome(tally, B=B, what="coefficient")
        counts["weights"] = spec.describe_weights()

        from mboostrs import _rust

        lower, upper = _rust.percentile_interval(coefficients, float(level), False)
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)

        return {
            "lower": dict(zip(col_names, lower, strict=False)),
            "upper": dict(zip(col_names, upper, strict=False)),
            "level": level,
            "boot_coefs": coefficients,
            # Provenance: how the interval was produced, so a reader does not
            # have to assume it came from all `B` replicates.
            "seed": seed,
            "B_mstop": B_mstop,
            "resampled": "rows" if group_labels is None else "groups",
            **counts,
        }

    def __getstate__(self):
        # The `gamboost` state, with the design learners written as the
        # predictor names and centerings that `glmboost` artifacts have always
        # carried: the Rust and R readers score a GLM artifact from those, and
        # the learners are rebuilt from them on load.
        state = super().__getstate__()
        del state["learners_spec"]
        state.update(
            predictor_names=self._predictor_names,
            centering_means=self._centering_means,
            nuisance_vec=self._nuisance_vec,
            nuisance_vec_path=self._nuisance_vec_path,
        )
        return state

    def __setstate__(self, state):
        # A model saved before the two classes merged (0.2.15 and earlier)
        # has no learner types, family sigma or training columns. The first
        # two follow from the design; without the columns the model predicts
        # new rows by its linear predictor (`_newdata_eta`) and cannot rebuild
        # a learner store.
        state = dict(state)
        names = state["learner_names"]
        predictor_names = list(state.get("predictor_names") or [])
        centering_means = state.get("centering_means")
        if centering_means is None:
            centering_means = [0.0] * len(predictor_names)
        learners = _design_learners(
            predictor_names, centering_means,
            intercept=bool(names) and names[0] == "(Intercept)")
        nuisance_vec = list(state.get("nuisance_vec") or [])
        nuisance_vec_path = list(state.get("nuisance_vec_path") or [])
        state["learners_spec"] = learners
        state.setdefault("learner_types", ["bols"] * len(learners))
        state.setdefault("family_sigma", _nuisance_or_none(nuisance_vec))
        state.setdefault("family_sigma_path", _nuisance_path_or_none(nuisance_vec_path))
        super().__setstate__(state)
        self._predictor_names = predictor_names
        self._centering_means = list(centering_means)
        self._nuisance_vec = nuisance_vec
        self._nuisance_vec_path = nuisance_vec_path

    def summary(self, as_dict=False, cv=None):
        """Summarise the fitted model.

        Returns a :class:`~mboostrs.summary.Summary`, which prints as
        fixed-width text and renders as a table in a notebook. Use
        ``as_dict=True`` for the machine-readable form.

        Parameters
        ----------
        as_dict : bool
            If True, return a JSON-serializable dict instead of the Summary.
        cv : CvRiskResult, optional
            The cross-validation result for this model. Supplying it adds a
            block comparing the iteration the model stopped at with the one
            cross-validation prefers. A model keeps no record of how it was
            tuned, so this is not inferred.
        """
        ms = self.mstop
        family_name = self._family.__class__.__name__
        names = self._learner_names

        selected = self._selected[:ms]
        freq = {}
        for s in selected:
            name = names[s]
            freq[name] = freq.get(name, 0) + 1

        from mboostrs.families import quiet_coef_scale

        with quiet_coef_scale():
            coefs = self.coef()
        nonzero = {k: v for k, v in coefs.items() if abs(v) > 1e-12}

        info = {
            "model_class": "GLMBoostModel",
            "family": family_name,
            "prediction_scale": prediction_scale_text(self._family),
            "formula": self._formula,
            "mstop": ms,
            "nu": float(self._nu),
            "offset": float(self._offset),
            "risk_at_mstop": float(self._risk[ms]),
            "n": len(self._fitted),
            "n_omitted": len(getattr(self, "_na_dropped", []) or []),
            "selection_frequency": {
                name: {"count": count, "pct": 100.0 * count / ms}
                for name, count in sorted(freq.items(), key=lambda x: -x[1])
            },
            "nonzero_coefficients": {
                name: float(val) for name, val in sorted(nonzero.items(), key=lambda x: -abs(x[1]))
            },
            # `n` alone does not say what a row counted for. A fit made with
            # fractional weights under the upstream policy ran on a rescaled
            # vector, and a summary that reported only the row count described
            # a sample nobody fitted.
            "weights": self._weight_summary(),
        }
        if as_dict:
            return info
        from mboostrs.summary import build_summary  # noqa: PLC0415

        return build_summary(self, cv=cv)

    def extract(self, what, which=None):
        """Extract model components, matching R's extract.glmboost.

        what: one of "design", "coefficients", "residuals", "variable.names",
              "offset", "nuisance", "weights", "control".
              Aliases accepted: "coef", "coefs", "coefficient" -> "coefficients";
              "x", "model_matrix" -> "design"; "w" -> "weights".
        which: learner name(s) or zero-based index, including the intercept.
               None selects the used learners, plus the intercept when centered.
        "design" returns a dict of the fitted design columns, centered using
        the training means when center=True, with a column of ones for the
        intercept. "variable.names" returns their names in design order.
        """
        from mboostrs._output import _normalize_extract_what

        what = _normalize_extract_what(what)
        valid = ("design", "coefficients", "residuals", "variable.names",
                 "offset", "nuisance", "weights", "control")
        if what not in valid:
            raise ValueError(f"what must be one of {valid}, got {what!r}")

        if what == "coefficients":
            return self.coef(which=which)
        if what == "residuals":
            return self.residuals()
        if what == "offset":
            return self._offset
        if what == "nuisance":
            return self.nuisance()
        if what == "control":
            return self.control
        if what == "weights":
            return self._weights.copy() if self._weights is not None else np.ones(len(self._fitted))

        if what in ("design", "variable.names"):
            names = self._learner_names
            intercept = bool(names and names[0] == "(Intercept)")
            if which is None:
                indices = set(self._selected)
                bundle = getattr(self, "_refit_bundle", None) or {}
                if intercept and bundle.get("center", True):
                    indices.add(0)
                indices = sorted(indices)
            else:
                choices = [which] if isinstance(which, (str, int, np.integer)) else list(which)
                indices = []
                for choice in choices:
                    if isinstance(choice, str):
                        if choice not in names:
                            raise ValueError(f"unknown learner {choice!r}")
                        choice = names.index(choice)
                    if not isinstance(choice, (int, np.integer)) or not 0 <= choice < len(names):
                        raise ValueError(f"unknown learner index {choice!r}")
                    indices.append(int(choice))
            if what == "variable.names":
                return [names[i] for i in indices]
            if self._data is None or self._predictor_names is None:
                raise ValueError("extract('design') requires stored data/predictor names")
            from mboostrs._rust import glmboost_design

            x = np.column_stack([_extract_column(self._data, name)
                                 for name in self._predictor_names])
            design = glmboost_design(x, self._centering_means or [], intercept)
            return {names[i]: design[:, i].copy() for i in indices}

    def extrapolation_report(self, newdata, output="auto"):
        """Predictors with rows of `newdata` outside their training range.

        A GLM has no spline learners, so every term is linear. One row per
        predictor with values outside its training range, with the columns of
        :meth:`GAMBoostModel.extrapolation_report`; `kind` is ``"linear"``. A
        linear term continues the fitted line. `predict()` does not clip it, so
        this report is the only check that the line is being used where the
        data supports it. `worst_distance` is in training ranges.

        Needs the training data the model stores; a model restored from a
        pickle carries none and raises here.
        """
        from mboostrs._extrapolation import REPORT_COLUMNS, report_records, row_for
        from mboostrs._model_api import STANDARD_PREDICTOR
        from mboostrs._output import output_frame

        if self._data is None or self._predictor_names is None:
            raise ValueError(
                "extrapolation_report() needs the stored training data and predictor "
                "names, which this model does not carry (it was restored from a pickle "
                "or built without them). Refit the model to get the report.")
        newdata = _replay_transforms(self, newdata, "average")
        entries = []
        for name in self._predictor_names:
            training = np.asarray(_extract_column(self._data, name), dtype=np.float64)
            training = training[np.isfinite(training)]
            values = np.asarray(_extract_column(newdata, name), dtype=np.float64)
            entries.append((STANDARD_PREDICTOR, "linear", row_for(
                f"bols({quote_name(name)})", name, values,
                float(training.min()), float(training.max()))))
        return output_frame(report_records(entries), output, columns=REPORT_COLUMNS)

    def varimp(self, percent=True):
        """Variable importance based on in-bag risk reduction per predictor.

        Returns a dict with keys:
          reduction: dict of predictor_name -> risk reduction
          selfreq: dict of predictor_name -> selection frequency
        With ``percent=True`` (the default) each reduction is divided by the
        sum of their absolute values, so the reductions are shares summing
        to 1. ``percent=False`` returns the in-bag risk reduction per
        observation, which is what mboost's ``varimp()`` returns.

        When several learners share a name, their reductions and selection
        frequencies are summed under that name; the value is the predictor's
        total, not one learner's.
        """
        from mboostrs._attribution import attribute_by_name, risk_changes

        risk = self._risk
        if len(risk) < 2:
            return {"reduction": {}, "selfreq": {}}
        learner_names = self._learner_names
        # Same-named learners sum, mirroring GAMBoostModel.varimp.
        changes = risk_changes(risk, len(self._fitted))
        reduction, selfreq = attribute_by_name(
            changes, [learner_names[j] for j in self._selected], learner_names,
            percent=percent)
        return {"reduction": reduction, "selfreq": selfreq}

    def model_matrix(self, which=None):
        """Return the design matrix (n × p) for the specified predictors.

        Parameters
        ----------
        which : str, int, or list thereof, optional
            Predictor name(s) or index. None = all predictors.
        """
        if self._data is None or self._predictor_names is None:
            raise ValueError("model_matrix() requires stored data/predictor names")
        if which is None:
            names = self._predictor_names
        elif isinstance(which, (str, int)):
            names = [self._predictor_names[which] if isinstance(which, int) else which]
        else:
            names = [self._predictor_names[w] if isinstance(w, int) else w for w in which]
        cols = [_extract_column(self._data, n) for n in names]
        return np.column_stack(cols)

    def __getitem__(self, key):
        if isinstance(key, slice):
            if key.start is not None and key.start != 0:
                raise ValueError("Only slicing from the start (model[:k]) is supported")
            k = key.stop
            if k is None:
                k = self.mstop
            if k < 0:
                k = max(0, self.mstop + k)
            k = min(k, self.mstop)
        elif isinstance(key, int):
            if key < 0:
                key = self.mstop + key
            k = key
        else:
            raise TypeError(f"Unsupported index type: {type(key)}")

        if k <= 0:
            raise ValueError("Cannot slice to 0 or negative iterations")

        new_selected = self._selected[:k]
        new_coefficients = self._coefficients[:k]
        new_risk = self._risk[: k + 1]

        if k >= self.mstop:
            new_fitted = self._fitted.copy()
        else:
            new_fitted = self._predict_training(k)

        _sliced = GLMBoostModel(
            formula=self._formula,
            family=self._family,
            control=self._control,
            response_name=self._response_name,
            learner_names=self._learner_names,
            fitted=new_fitted,
            risk=new_risk,
            selected=new_selected,
            coefficients=new_coefficients,
            offset=self._offset,
            nu=self._nu,
            data=self._data,
            weights=self._weights,
            predictor_names=self._predictor_names,
            centering_means=self._centering_means,
            learner_store=self._learner_store,
            execution_report=(self._execution_report.for_mstop(k) if self._execution_report is not None else None),
            nuisance_vec=(self._nuisance_vec_path[k] if k < len(self._nuisance_vec_path)
                          else self._nuisance_vec),
            nuisance_vec_path=self._nuisance_vec_path[: k + 1],
        )
        # A sliced model predicts through the same derived columns.
        _sliced._transform_recipe = getattr(self, "_transform_recipe", None)
        _sliced._response_transform = getattr(self, "_response_transform", None)
        # Truncation keeps the rows, weights and response, so the sample
        # identity carries over unchanged.
        _sliced._comparison_identity = getattr(self, "_comparison_identity", None)
        _sliced._na_dropped = getattr(self, "_na_dropped", None)
        # ... and refits from the same inputs. Without this, `confint`,
        # `cvrisk` and the conformal refits refuse on a sliced model -- the
        # ordinary way to reach the tuned fit -- while working on the model it
        # was sliced from. `continue_to` carries the bundle for the same reason.
        _sliced._refit_bundle = getattr(self, "_refit_bundle", None)
        # The baseline depends on the linear predictor at `mstop`, so a
        # truncated model needs its own. Without training rows it can only
        # keep the baseline of the full model.
        if _sliced._data is not None:
            _sliced._breslow_baseline = _breslow_baseline_of(_sliced)
        elif k >= self.mstop:
            _sliced._breslow_baseline = getattr(self, "_breslow_baseline", None)
        return _sliced

def _nuisance_or_none(values):
    """The family's nuisance values, or None for a family that has none."""
    return list(values) if values is not None and len(values) else None


def _nuisance_path_or_none(path):
    """The nuisance values per step, or None when no step has any."""
    if path is None or not any(len(step) for step in path):
        return None
    return list(path)


def _design_centerings(x_matrix, *, center):
    """The value each design column is centered at.

    R's `glmboost(center = TRUE)` centers every column at its unweighted mean;
    `center=False` leaves them as they are. The mean is summed left to right,
    the order the engine has always used for these columns, so the fit is
    bit-for-bit the one it was.
    """
    n = x_matrix.shape[0]
    if not center or not n:
        return [0.0] * x_matrix.shape[1]
    return [sum(np.asarray(x_matrix[:, j], dtype=np.float64).tolist()) / n
            for j in range(x_matrix.shape[1])]


def _design_learners(predictor_names, centerings, *, intercept):
    """The learners of a `glmboost` fit: one per design column.

    An intercept learner (a column of ones) comes first unless the formula
    drops it, then one unpenalized learner per column, centered at its fixed
    value.
    """
    learners = [_InterceptColumn()] if intercept else []
    learners += [_DesignColumn(name, centering)
                 for name, centering in zip(predictor_names, centerings, strict=True)]
    return learners


def _column_specs(x_matrix, names, centerings, *, intercept):
    """The learners `glmboost` fits, as learner specs for the engine."""
    specs = []
    if intercept:
        specs.append({"kind": "bols", "name": "(Intercept)",
                      "x": np.ones(x_matrix.shape[0]), "lambda": 0.0,
                      "center": False, "intercept": False})
    for j, name in enumerate(names):
        specs.append({"kind": "bols", "name": name,
                      "x": np.ascontiguousarray(x_matrix[:, j], dtype=np.float64),
                      "lambda": 0.0, "center": False, "intercept": False,
                      "centering": centerings[j]})
    return specs


def _warn_aliased_columns(x_matrix, names, weights) -> None:
    """Warn when predictors are the same column up to a shift and a scale.

    Boosting picks one learner per step, and between two such columns the
    choice is the order of the formula: the first carries the whole effect
    and the others keep a coefficient of zero. Columns are compared through
    one random projection of their standardized values, and a match is checked
    on every row.
    """
    rows = np.asarray(weights) > 0
    x = x_matrix if rows.all() else x_matrix[rows]
    n, p = x.shape
    if p < 2 or n < 3:
        return
    centred = x - x.mean(axis=0)
    norm = np.linalg.norm(centred, axis=0)
    varies = norm > 1e-10 * np.maximum(np.linalg.norm(x, axis=0), 1e-300)
    projection = np.random.default_rng(0).standard_normal(n) @ centred
    score = np.abs(np.divide(projection, norm, out=np.full(p, np.nan), where=varies))
    order = [j for j in np.argsort(score, kind="stable") if varies[j]]
    groups, current = [], order[:1]
    for before, j in zip(order, order[1:], strict=False):
        same = (score[j] - score[before] <= 1e-8 * max(score[j], 1.0)
                and abs(centred[:, before] @ centred[:, j]) / (norm[before] * norm[j]) > 1 - 1e-12)
        if same:
            current.append(j)
            continue
        groups.append(current)
        current = [j]
    groups.append(current)
    aliased = sorted(sorted(g) for g in groups if len(g) > 1)
    if not aliased:
        return
    shown = "; ".join(", ".join(names[j] for j in g) for g in aliased[:3])
    more = f"; and {len(aliased) - 3} more groups" if len(aliased) > 3 else ""
    warnings.warn(
        f"glmboost: these predictors are the same column up to a shift and a scale: "
        f"{shown}{more}. The data cannot tell their effects apart, and the coefficient "
        "goes to whichever comes first in the formula. Keep one of each group, and read "
        "its coefficient as the effect of the group.",
        UserWarning, stacklevel=4)


@capture_fit_warnings
@fit_checkpoint
def glmboost(
    formula: str,
    data,
    *,
    family=None,
    control=None,
    weights=None,
    offset=None,
    center: bool = True,
    subsample: float | None = None,
    subsample_seed: int = 0,
    na_action: str = "error",
    weight_policy: str = "upstream",
) -> GLMBoostModel:
    """Fit a component-wise boosted linear model.

    Workflow, pitfalls and worked analyses: ``mboostrs.agent.agent_guide()``, or
    ``python -m mboostrs guide index`` from a shell. After a fit, run
    ``mboostrs.reference_gap`` to measure what a flexible model still gains.

    Each predictor becomes one base learner holding a single coefficient. At
    every iteration the learner that best fits the current negative gradient
    is chosen and its coefficient updated by ``nu`` times the fitted value, so
    the path adds one predictor's worth of signal at a time. Predictors never
    selected keep a coefficient of exactly zero, which is what makes the fit
    sparse.

    Parameters
    ----------
    formula : str
        Patsy-style formula, ``"y ~ x1 + x2"``. ``"y ~ ."`` expands to every
        column except the response. Transformations such as ``log(x)`` and
        ``I(x**2)`` are applied before fitting and replayed on new data.
    data : frame or mapping
        Polars or pandas frame, or a mapping of column name to array.
    family : Family, optional
        The loss to minimise. Defaults to :class:`~mboostrs.families.Gaussian`
        (squared error). The family also fixes the link and the offset.
    control : boost_control or tuple, optional
        ``boost_control(mstop, nu)``. Defaults to 100 iterations at ``nu=0.1``.
        ``mstop`` is the main tuning parameter; choose it with ``cvrisk``
        rather than by eye.
    weights : array, optional
        Non-negative observation weights, one per row. Integer weights are
        read as frequencies -- weight 3 stands for three identical rows -- and
        are used at the scale given. Fractional weights are read as analytic
        weights, where only the ratios carry meaning, and are rescaled to sum
        to the number of weight-positive rows before fitting; see
        ``weight_policy``. A zero weight excludes a row while keeping its
        position, so every row-aligned object stays aligned. An all-zero
        vector is rejected: the resulting object would report a completed path
        over an empty sample.
    offset : float, optional
        A single starting value for the linear predictor, applied to every
        observation. Defaults to the family's own offset. Per-observation
        offsets are not supported; a constant array is read as its one value.
    center : bool, default True
        Subtract each predictor's mean before fitting, matching R's
        ``glmboost(center = TRUE)``. Centering does not change the solution
        the path converges to, only how fast it gets there; ``False``
        reproduces R's uncentered example.
    subsample : float, optional
        Fit on this fraction of rows, drawn once before fitting.
    subsample_seed : int
        Seed for that draw.
    na_action : {"error", "omit", "impute", "impute_model", "impute_model_split"}
        What to do with rows holding a missing value: refuse them, drop them,
        or (``"impute"``) fill each missing predictor value with the training
        median and add a ``<x>_missing`` indicator term, which lets the model
        predict rows with missing values; a missing response still drops its
        row. ``"impute_model"`` keeps the indicator and fills each numeric
        predictor from a penalized additive regression on the other predictors
        (see ``mboostrs.transforms``). ``"impute_model_split"`` also fits a smooth or linear term on a filled
        column as two terms, one on the rows where it was observed and one on the
        filled rows. It is opt-in: on the claim-cost benchmark it lowered the
        coverage of one effect interval from 0.90 to 0.60. If the data already has a column named ``<x>_missing``, the
        indicator is named ``<x>_missing_`` instead. The indicator is built
        from ``<x>`` at prediction time, so prediction data and
        ``sensitivity`` need only ``<x>``. ``"error"`` names the
        offending column and row; ``"omit"`` drops them and records how many.
    weight_policy : {"upstream", "raw"}
        How the scale of ``weights`` is settled before fitting. ``"upstream"``
        (the default) reproduces ``mboost``'s ``rescale_weights``: integer
        weights pass through and fractional weights are rescaled to sum to the
        number of positive weights. ``"raw"`` passes the vector through
        unchanged, for a caller whose weight scale is itself meaningful (survey
        weights summing to a population total, for example). The scale is not
        cosmetic -- it enters ``X'WX`` and the risk -- so ``"raw"`` gives a
        different path from R's on the same fractional weights. The chosen
        policy is on the model as ``weight_policy``.

    Returns
    -------
    GLMBoostModel
        Call ``summary()`` for the fit, ``coef()`` for the coefficients,
        ``predict()`` for fitted values, and ``cvrisk()`` to choose ``mstop``.

    See Also
    --------
    gamboost : the same algorithm with smooth and other structured learners.
    gamboostLSS : one linear predictor per distribution parameter.

    Examples
    --------
    >>> import mboostrs as mb
    >>> data = mb.datasets.bodyfat()
    >>> fit = mb.glmboost("DEXfat ~ age + waistcirc + hipcirc", data=data,
    ...                   family=mb.Gaussian(),
    ...                   control=mb.boost_control(100, 0.1))
    >>> cv = fit.cvrisk(B=10)
    >>> tuned = fit[:cv.optimal_mstop]
    """
    if family is None:
        family = Gaussian()
    from mboostrs.families import Multinomial, require_standard_family

    require_standard_family(family, "glmboost")

    if isinstance(family, Multinomial):
        # The coefficients of a multinomial linear model are one vector per
        # non-reference class, which the per-column learners here do not
        # carry. mboost's glmboost refuses Multinomial for the same reason.
        raise ValueError(
            "glmboost does not fit family=Multinomial(): a multinomial model "
            "needs one coefficient per column for each non-reference class. "
            "Fit gamboost with linear terms instead, e.g. "
            "gamboost('y ~ bols(x1) + bols(x2)', data, family=Multinomial())."
        )

    if control is None:
        # A family may set its own default step length (Quantile: 0.3).
        control = boost_control(100, getattr(family, "default_nu", 0.1))
    if len(control) == 2:
        control = (control[0], control[1], "inbag", False)

    control = as_control(control)
    mstop, nu, risk_str, trace_bool = control.mstop, control.nu, control.risk, control.trace
    if hasattr(family, "default_nu") and nu != family.default_nu:
        from mboostrs._reference_settings import note

        note("nu", nu)

    _na_dropped: list[int] = []
    # "error" runs too: it names a label column with missing values.
    from mboostrs.formula import apply_na_action

    data, _na_dropped = apply_na_action(formula, data, na_action)
    if _na_dropped:
        weights, offset = _drop_aligned(weights, offset, _na_dropped)
    # Retain the effective rows before stateful transforms are fitted. A
    # prediction replay uses the fitted recipe; a validation refit learns a
    # new recipe from its proper training rows.
    _raw_formula = formula
    _raw_data = data
    # An ordered response (levels= or an ordered categorical) becomes
    # PropOdds' 1..K codes here, once, so every later read of the response
    # (cross-validation, refits, diagnostics) sees the same coding.
    from mboostrs.families import ordinal_response
    from mboostrs.formula import parse_response

    data, family = ordinal_response(data, parse_response(formula), family)

    # `y ~ x - 1` (or `+ 0`): no intercept learner, as in R's model.matrix.
    from mboostrs.formula import _intercept_only, split_intercept

    # `y ~ 1` is offset-only: the fit has no learner at all, and every row is
    # predicted by the family's offset.
    offset_only = _intercept_only(formula, data)
    formula, intercept = split_intercept(formula, data)
    if not intercept and center:
        # mboost's glmboost warns the same way and centers anyway.
        warnings.warn("model with centered covariates does not contain intercept",
                      UserWarning, stacklevel=2)
    formula = expand_formula(formula, data)
    # Imputation is planned before the transforms are extracted, so the steps
    # that fill x run before a transform such as log(x) reads it (see gamboost).
    imputed = None
    if na_action in ("impute", "impute_model", "impute_model_split"):
        # Median imputation (model-based for "impute_model") plus a
        # missing-value indicator term per predictor with a missing value;
        # replayed on new data.
        formula, imputed = impute_missing(formula, data, learner='',
                                          model_based=na_action in ("impute_model", "impute_model_split"),
                                          split_filled=na_action == "impute_model_split")
    formula, _recipe = extract_transforms(formula, data)
    if imputed is not None:
        _recipe = TransformRecipe(imputed.steps + _recipe.steps)
        # The factor encoding below reads its levels from `data`, so a
        # categorical column's missing-value level must already be in place.
        data = apply_recipe(imputed, data)
    reject_factor_by(formula, data, "glmboost")
    # A bare factor term becomes R's treatment-contrast columns (`fb`, `fc`),
    # each its own component, as `model.matrix` builds them for glmboost.
    formula, _dummies = expand_factor_dummies(formula, data)
    _recipe = TransformRecipe(
        _recipe.steps + _dummies.steps + encode_factors(formula, data).steps
    )
    _response_transform = None
    if _recipe:
        _recipe = fit_recipe(_recipe, data)
        data = apply_recipe(_recipe, data)
        # A transformed response rides in the recipe as the derived column the
        # fit reads; prediction data never carries it. Split it out so the
        # replay recipe keeps predictor steps only, and the model keeps the
        # step that inverts quantiles and carries the Jacobian. A linear
        # model reports its fit on the transformed scale and claims nothing
        # about the original one.
        from mboostrs.formula import parse_response

        _response_name = parse_response(formula)
        if isinstance(_response_name, str):
            response_steps = [s for s in _recipe.steps
                              if s.name == _response_name]
            if response_steps:
                _response_transform = response_steps[0]
                _recipe = TransformRecipe(tuple(
                    s for s in _recipe.steps if s.name != _response_name))

    # Fully-processed inputs, captured so continue_to(N) can refit to a larger
    # mstop without re-running preprocessing. See GLMBoostModel.continue_to.
    # Every argument the call took, so a refit reproduces this fit rather than
    # a default-valued approximation of it. `conformal.py` used to rebuild the
    # call from the formula, data, family and control alone, which silently
    # dropped the weights, the centering, and the subsampling.
    _refit_bundle = {
        "formula": formula,
        "data": data,
        "family": family,
        "weights": weights,
        "offset": offset,
        "center": center,
        "subsample": subsample,
        "subsample_seed": subsample_seed,
        "na_action": na_action,
        "weight_policy": weight_policy,
    }
    _refit_bundle["raw_formula"] = _raw_formula
    _refit_bundle["raw_data"] = _raw_data
    _refit_bundle["raw_arguments"] = {
        "family": family, "control": control, "weights": weights,
        "offset": offset, "center": center, "subsample": subsample,
        "subsample_seed": subsample_seed, "na_action": na_action,
        "weight_policy": weight_policy,
    }

    response_name, predictor_names = parse_formula(formula)
    if offset_only:
        # The `1` names the intercept, which an offset-only fit does not carry
        # as a learner, so no predictor is left.
        predictor_names = []

    is_survival = isinstance(family, CoxPH | Weibull | Loglog | Lognormal | Gehan | Cindex)
    is_binomial_cbind = _is_binomial_cbind(family, response_name)

    if is_survival:
        if isinstance(response_name, str):
            raise ValueError(
                f"Survival family {family.__class__.__name__} requires a Surv(time, event) response, "
                f"got single variable {response_name!r}"
            )
        family, y, n = _survival_fit_response(
            data, response_name, family, zero_time_families=(Weibull, Loglog, Lognormal))
    elif is_binomial_cbind:
        y, total = _binomial_cbind_response(data, response_name)
        n = len(y)
        if weights is None:
            weights = total
        else:
            weights = np.asarray(weights, dtype=np.float64) * total
    else:
        y = _extract_column(data, cast(str, response_name))
        n = len(y)

    offset = _prepare_offset(offset, n, family)

    if weights is not None and not np_all_finite(np.asarray(weights)):
        raise ValueError(
            _nonfinite_message("Fitting weights", np.asarray(weights, dtype=np.float64).ravel())
        )
    normalized = normalize_weights(weights, n, policy=weight_policy)

    x_cols = []
    for name in predictor_names:
        col = _extract_column(data, name)
        x_cols.append(col)
    x_matrix = _stack_columns(x_cols, n)

    w = normalized.fit

    family_name = _family_rust_name(family)
    family_params = _family_params(family)
    # An intercept learner is a column of ones the engine fits; an offset-only
    # model has no learner, so the engine gets no intercept column either.
    fit_intercept = intercept and not offset_only
    if x_matrix.shape[0] != n:
        raise ValueError(f"x_matrix has {x_matrix.shape[0]} rows but y has {n} elements")
    # R's glmboost centers the design by default and takes `center=FALSE` to
    # turn it off. Centering changes how quickly the path converges, not what
    # it converges to: on `cars` at mstop=2000 the centered fit reaches the
    # least-squares coefficients while the uncentered one is still short of
    # them, which is what mboost's own example demonstrates.
    centering_means = _design_centerings(x_matrix, center=center)
    _warn_aliased_columns(x_matrix, _display_names(_recipe, list(predictor_names)), w)

    (
        offset_val,
        selected,
        coefs_flat,
        risk,
        fitted,
        nuisance_vec,
        nuisance_vec_path,
        learner_store,
        execution_report,
        _replay,
    ) = call_fit(_fit_gamboost_specs,
        _column_specs(x_matrix, predictor_names, centering_means, intercept=fit_intercept),
        y,
        w,
        mstop,
        nu,
        family_name,
        family_params,
        offset,
        risk=risk_str,
        trace=trace_bool,
        component_fraction=subsample,
        subsample_seed=subsample_seed,
        **step_kwargs(control),
    )
    coefs_flat = [c[0] for c in coefs_flat]
    execution_report = ExecutionReport.from_mapping(execution_report)
    if trace_bool:
        print(execution_report.format_text(), file=sys.stderr)

    # A per-observation fit reports the scalar start it never used; the model
    # keeps the caller's vector, which every prediction and refit must supply.
    if _is_vector_offset(offset):
        offset_val = offset

    coefficients = [np.array([c]) for c in coefs_flat]

    # Learner names are what the user sees: coefficient keys, `selected`, and
    # `which=`. A transformed term is reported as the expression that was
    # written, `log(x)`, not as the derived column `log__x` it became. R does
    # the same. `predictor_names` below keeps the derived names, because that
    # is what the columns are actually called.
    all_learner_names = ["(Intercept)"] * fit_intercept + _display_names(
        _recipe, list(predictor_names)
    )

    comparison_identity = fit_identity(
        data=data, response_name=response_name, response_transform=_response_transform,
        weights=w, weight_policy=normalized.policy, dropped=_na_dropped, family=family)
    _model = GLMBoostModel(
        formula=formula,
        family=family,
        control=control,
        response_name=response_name,
        learner_names=all_learner_names,
        fitted=np.asarray(fitted, dtype=np.float64),
        risk=np.asarray(risk, dtype=np.float64),
        selected=selected,
        coefficients=coefficients,
        offset=offset_val,
        nu=nu,
        data=data,
        weights=w,
        predictor_names=predictor_names,
        centering_means=centering_means,
        nuisance_vec=nuisance_vec,
        nuisance_vec_path=nuisance_vec_path,
        learner_store=learner_store,
        execution_report=execution_report,
    )
    _model._transform_recipe = _recipe if _recipe else None
    _model._response_transform = _response_transform
    _model._intercept = fit_intercept
    _model._refit_bundle = _refit_bundle
    _model._na_dropped = _na_dropped
    _model._comparison_identity = comparison_identity
    _model._set_weight_policy(normalized)
    _model._breslow_baseline = _breslow_baseline_of(_model)
    from mboostrs._model_api import warn_if_risk_rose

    warn_if_risk_rose(_model)
    return _model
