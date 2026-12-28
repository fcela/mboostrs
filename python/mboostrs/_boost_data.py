"""Data and offset helpers shared by the boosted-model classes.

`glmboost` and `gamboost` read responses, columns and offsets the same way,
and replay the same transforms on new data. These helpers used to live in
`glmboost.py`; they sit here so that `gamboost.py` can use them without
importing `glmboost.py`, which now builds on `GAMBoostModel`.
"""

from __future__ import annotations

import numpy as np

from mboostrs._errors import MboostrsKeyError
from mboostrs._frame import column_names
from mboostrs.families import (
    Binomial,
    Cindex,
    CoxPH,
    Gehan,
    Loglog,
    Lognormal,
    Weibull,
    _family_rust_name,
)


def _breslow_survfit(time, event, weights, linpred_train, linpred_new=None):
    """Breslow baseline-survival estimator for a fitted CoxPH boosting model.

    Matches R ``mboost:::survFit.mboost``: build the Breslow cumulative
    baseline hazard from the training linear predictor centered at its own
    mean, then either return the resulting baseline survival curve (one
    column) or, if ``linpred_new`` is given, the per-subject survival curves
    ``exp(-H0(t) * exp(linpred_new))`` (one column per new subject).

    Returns ``(surv, event_times, n_event)`` where ``surv`` has shape
    ``(n_event_times, n_curves)``.
    """
    if weights is not None and not np.allclose(weights, 1.0):
        raise NotImplementedError("survfit() cannot (yet) deal with weights")
    from mboostrs._rust import breslow_survfit

    time = np.ascontiguousarray(time, dtype=np.float64)
    event = np.ascontiguousarray(event, dtype=np.float64)
    linpred_train = np.ascontiguousarray(linpred_train, dtype=np.float64)
    if linpred_new is not None:
        linpred_new = np.ascontiguousarray(linpred_new, dtype=np.float64)
    surv, event_times, n_event = breslow_survfit(time, event, linpred_train, linpred_new)
    return np.asarray(surv), np.asarray(event_times), np.asarray(n_event)


def _breslow_baseline_of(model):
    """Breslow baseline of a fitted CoxPH model, as the arrays it is stored with.

    The baseline is computed from the model's training rows and its training
    linear predictor at the fitted ``mstop``, then kept on the model, so
    ``survfit`` and ``survival_at`` work without the training data (after
    ``save_model`` / ``load_model``). Returns None for families other than
    CoxPH, for a response that is not ``Surv(time, status)``, and for weighted
    fits, which the Breslow estimator here does not support.
    """
    from mboostrs._rust import breslow_baseline
    from mboostrs.families import CoxPH

    if not isinstance(model._family, CoxPH) or not isinstance(model._response_name, tuple):
        return None
    if len(model._response_name) != 2:
        # A counting-process fit has several rows per subject; its baseline is
        # not a per-row survival curve (see `_breslow_or_raise`).
        return None
    if model._data is None:
        return None
    if model._weights is not None and not np.allclose(model._weights, 1.0):
        return None
    time = _extract_column(model._data, model._response_name[0])
    event = _extract_column(model._data, model._response_name[1])
    linpred = np.asarray(model.predict(type="link"), dtype=np.float64)
    event_times, n_event, cumhaz, center = breslow_baseline(
        np.ascontiguousarray(time, dtype=np.float64),
        np.ascontiguousarray(event, dtype=np.float64),
        np.ascontiguousarray(linpred, dtype=np.float64),
    )
    return {
        "event_times": np.asarray(event_times, dtype=np.float64),
        "n_event": np.asarray(n_event, dtype=np.float64),
        "cumhaz": np.asarray(cumhaz, dtype=np.float64),
        "center": float(center),
    }



def _scalar_offset(offset):
    """Validate `offset` and return it as a float, or None.

    The engine applies one starting value to every observation, so a
    per-observation offset is not representable. Passing an array reached the
    Rust boundary and failed there with "only 0-dimensional arrays can be
    converted to Python scalars", which names neither the argument nor the
    limitation.
    """
    if offset is None:
        return None
    if np.ndim(offset) == 0:
        return float(offset)
    values = np.asarray(offset, dtype=np.float64).ravel()
    if values.size and np.allclose(values, values[0]):
        # A constant vector is what a caller writing np.full(n, c) means.
        return float(values[0])
    raise ValueError(
        "offset must be a single number applied to every observation; got an "
        f"array of {values.size} differing values. Per-observation offsets are "
        "not supported by the boosting engine. To model a known "
        "per-observation term, subtract it from the response before fitting, "
        "or include it as a predictor with a fixed coefficient."
    )


def _prepare_offset(offset, n, family):
    """Validate `offset` for a fit and return it as float, ndarray, or None.

    A per-observation offset is R's `offset=` semantics: one known
    contribution to the linear predictor per row (`log(exposure)` for a rate
    model), which boosting never re-estimates. A constant vector collapses to
    the scalar it means. The vector must describe exactly the rows the fit
    sees, with every entry finite: `log(0)` of a zero-exposure row is `-inf`,
    and a row with no exposure carries no information about the rate, so it
    is refused with the two remedies (drop the row or weight it zero) rather
    than entering the first risk evaluation.

    Distributional response shapes are refused for this tranche: a Multinomial
    response has one linear predictor per class and a survival response one
    per time and event column, so "one offset per observation" names no unique
    vector for them.
    """
    if offset is None:
        return None
    if np.ndim(offset) == 0:
        return float(offset)
    values = np.asarray(offset, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(
            f"offset must be a scalar or a 1-D vector, got {values.ndim} dimensions")
    if values.size and np.allclose(values, values[0]):
        return float(values[0])
    from mboostrs.families import Multinomial

    if isinstance(family, Multinomial):
        raise ValueError(
            "a per-observation offset is not defined for Multinomial: the "
            "response carries one linear predictor per class, so one offset "
            "per observation names no unique vector. Pass a scalar offset "
            "or recode the family.")
    if isinstance(family, CoxPH | Weibull | Loglog | Lognormal | Gehan | Cindex):
        raise ValueError(
            f"a per-observation offset is not supported for the survival "
            f"family {type(family).__name__} in this version")
    if len(values) != n:
        raise ValueError(
            f"offset has {len(values)} entries but the fit sees {n} rows; "
            "supply one known contribution per row")
    bad = ~np.isfinite(values)
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"offset must be finite in every entry; entry {row} is not. "
            "log(0) of a zero-exposure row is -inf: such a row carries no "
            "information about the rate, so drop it or give it weight zero "
            "instead of offsetting it.")
    return np.ascontiguousarray(values, dtype=np.float64)


def _is_vector_offset(offset) -> bool:
    """Whether a stored or supplied offset is per-observation."""
    return isinstance(offset, np.ndarray)


def _resolve_prediction_offset(stored, supplied, family, n_rows, *,
                               requires_explicit):
    """The offset a prediction starts from, validated against its rows.

    A scalar-offset model defaults to its fitted scalar. A model fitted
    with a per-observation offset reuses that vector for the training
    rows, and new rows must say their own: the fitted vector describes
    rows the model has already seen, so applying it to new rows would
    silently attach the wrong known contributions.
    """
    if (_is_vector_offset(stored) and requires_explicit and supplied is None):
        raise ValueError(
            "this model was fitted with a per-observation offset; predicting "
            f"{n_rows} new rows needs offset=, one known contribution per "
            "row (for a rate model, log(exposure) of the new rows)")
    if supplied is None:
        return stored
    return _prepare_offset(supplied, n_rows, family)


def _drop_aligned(weights, offset, dropped_indices):
    """Drop the same rows from per-observation weights/offset as from the data.

    Scalars and ``None`` pass through unchanged; only array-valued
    weights/offset are filtered so they stay aligned with the omitted frame.
    """
    if not dropped_indices:
        return weights, offset

    def _filter(value):
        if value is None or np.ndim(value) == 0:
            return value
        arr = np.asarray(value)
        mask = np.ones(arr.shape[0], dtype=bool)
        mask[dropped_indices] = False
        return arr[mask]

    return _filter(weights), _filter(offset)


def _replay_transforms(model, newdata, unseen_levels="error"):
    """Rebuild any inline-transform columns on prediction data.

    Uses the parameters recorded at fit time, so `scale(x)` keeps the training
    centre and scale instead of recomputing them from `newdata`. Under
    ``unseen_levels="average"`` or ``"zero_effect"`` a label the fit never saw is let through in
    a factor column that only ``brandom``, ``btree``, or lowered factor ``bols``
    terms read: a zero coefficient for ``brandom``, the right branch of each
    split for ``btree``, and the average/zero contrast row for factor ``bols``;
    any other factor column still refuses it. A label that differs from a
    fitted one only in dtype (fitted as strings, arriving as integers) is
    refused under every policy, because it is not a new level and the policy
    would silently average or zero it (#334).
    """
    recipe = getattr(model, "_transform_recipe", None)
    if newdata is None or not recipe:
        return newdata
    from mboostrs.transforms import apply_recipe, refuse_unfilled_missing

    refuse_unfilled_missing(model, recipe, newdata)
    columns = frozenset()
    if unseen_levels in ("zero_effect", "average"):
        columns = _unseen_level_columns(model)
    return apply_recipe(recipe, newdata, unseen_level_columns=columns,
                        unseen_levels=unseen_levels)


def _unseen_level_columns(model):
    """Factor columns whose learners define a prediction for unseen levels."""
    learners = getattr(model, "_learners_spec", None) or ()
    interactions = getattr(model, "_interactions", None) or ()
    derived_ok = set()
    allowed = set()
    for interaction in interactions:
        for margin in (interaction.left, interaction.right):
            if margin.kind in ("contrasts", "brandom", "byfactor"):
                allowed.add(margin.column)
                derived_ok.add(interaction.derived)
    # Include columns read only by Brandom/Btree or by factor-contrast interactions,
    # plus dummy-encoded columns in GLMBoostModel (where _learners_spec is empty).
    if not learners:
        recipe = getattr(model, "_transform_recipe", None)
        if recipe:
            for step in recipe.steps:
                if step.kind == "dummy":
                    allowed.add(step.source)
        return frozenset(allowed)
    from mboostrs.learners import Brandom, Btree, Buser

    coded = _multinomial_two_level_bols_columns(model)
    random_columns, other_columns = set(allowed) | set(coded), set()
    for spec in learners:
        if isinstance(spec, Buser) and getattr(spec, "name", None) in derived_ok:
            continue
        if getattr(spec, "name", None) in coded and getattr(spec, "by", None) is None:
            continue
        target = random_columns if isinstance(spec, (Brandom, Btree)) else other_columns
        for attribute in ("name", "name1", "name2"):
            value = getattr(spec, attribute, None)
            if isinstance(value, str):
                target.add(value)
        target.update(getattr(spec, "names", None) or ())
        if getattr(spec, "by", None) is not None and spec.by not in allowed:
            other_columns.add(spec.by)
    return frozenset(random_columns - other_columns)


def _multinomial_two_level_bols_columns(model):
    """Two-level factor columns that a Multinomial fit reads through ``bols``.

    The Kronecker (Multinomial) path fits ``bols(f)`` over a two-level factor
    on the factor's 0/1 code, so its design row is ``[1, code]``. A label the
    fit never saw gets the code the ``unseen_levels`` policy defines: 0.5, the
    mean of the two level rows, under ``"average"``, and 0, the reference
    level's row, under ``"zero_effect"``. Other families lower the same term to
    treatment contrasts and handle unseen labels there."""
    from mboostrs.families import Multinomial
    from mboostrs.learners import Bols

    if not isinstance(getattr(model, "_family", None), Multinomial):
        return frozenset()
    recipe = getattr(model, "_transform_recipe", None)
    if not recipe:
        return frozenset()
    two_level = {step.name for step in recipe.steps
                 if step.kind == "factor" and len(step.params[0]) == 2}
    return frozenset(spec.name for spec in getattr(model, "_learners_spec", None) or ()
                     if isinstance(spec, Bols) and getattr(spec, "name", None) in two_level)


def _brandom_only_columns(learners):
    """Columns read only by ``brandom`` and ``btree`` terms (and by no other
    term or ``by=``): an unseen level has a defined prediction there, a zero
    coefficient for ``brandom`` and the right branch of every split on that
    column for ``btree``."""
    from mboostrs.learners import Brandom, Btree

    random_columns, other_columns = set(), set()
    for spec in learners:
        target = random_columns if isinstance(spec, (Brandom, Btree)) else other_columns
        for attribute in ("name", "name1", "name2"):
            value = getattr(spec, attribute, None)
            if isinstance(value, str):
                target.add(value)
        target.update(getattr(spec, "names", None) or ())
        if getattr(spec, "by", None) is not None:
            other_columns.add(spec.by)
    return frozenset(random_columns - other_columns)


def _part_of(arrays, position, part):
    """``arrays[position]``, or its ``part`` (a slice) when one is given."""
    value = arrays[position]
    return value if part is None else np.asarray(value)[part]


def _merge_part(current, part, value):
    """A float64 array holding ``value`` in ``part`` of ``current``, or
    ``value`` itself when ``part`` is None. ``current`` is not modified."""
    if part is None:
        return np.ascontiguousarray(value, dtype=np.float64)
    merged = np.array(current, dtype=np.float64, copy=True)
    merged[part] = value
    return merged


def _tensor_margin_rows(model, source, interactions=None):
    """Range rows for the B-spline marginals of ``%X%`` terms against ``source``.

    A ``bbs(x) %X% bbs(z)`` term is a row-wise product of two B-spline bases,
    each built over the training range of its column. Each marginal whose
    column is in ``source`` gives one row, named by the term as written.
    A marginal fitted on ``log`` or ``sqrt`` of its column is measured on that
    transformed scale, which is the scale its boundary knots are on.

    Returns ``(rows, values, transforms)``: ``values`` is keyed by row
    position, and ``transforms`` holds each row's margin transform (``None``
    for an untransformed column), so a clamp can be taken back to raw values.
    """
    from mboostrs._extrapolation import row_for
    from mboostrs.interactions import _transformed

    rows, values, transforms = [], {}, []
    if source is None:
        return rows, values, transforms
    present = set(column_names(source))
    for interaction in (getattr(model, "_interactions", None) or ()
                        if interactions is None else interactions):
        for marginal in (interaction.left, interaction.right):
            if marginal.kind != "bbs" or marginal.column not in present:
                continue
            low, high = (float(v) for v in marginal.params["boundary_knots"])
            transform = marginal.params.get("transform")
            index = len(rows)
            # A margin fitted with na_action="impute" reads its training
            # median for a missing value, as the design does.
            from mboostrs.transforms import _column

            raw = _column(source, marginal.column)
            fill = marginal.params.get("impute_value")
            if fill is not None:
                raw = np.where(np.isfinite(raw), raw, fill)
            values[index] = np.asarray(_transformed(raw, transform), dtype=np.float64)
            transforms.append(transform)
            rows.append(row_for(interaction.name, marginal.column,
                                values[index], low, high))
    return rows, values, transforms


def _tensor_margin_clamp(model, newdata, policy, *, stacklevel=5):
    """Apply ``extrapolation=`` to the ``%X%`` B-spline marginals of ``newdata``.

    Returns ``{column: clamped values}`` for the columns the policy changes
    under ``"clip"``, or ``None``. The caller passes the mapping to
    :func:`_replay_interactions`, so only the marginal's basis sees the
    clamped values; other terms that read the same column keep the raw ones.
    """
    from mboostrs._extrapolation import POLICIES, apply_policy

    if policy not in POLICIES:
        raise ValueError(f"extrapolation must be one of {POLICIES}, got {policy!r}")
    if newdata is None or policy == "allow":
        return None
    rows, values, transforms = _tensor_margin_rows(model, newdata)
    if not rows:
        return None
    updated = apply_policy(rows, values, policy, stacklevel=stacklevel)
    if updated is values:
        return None
    clamp = {}
    for index, row in enumerate(rows):
        if np.array_equal(updated[index], values[index]):
            continue
        # The clamp is taken back to the raw column, because the replay
        # applies the margin's transform again.
        clamp[row.variable] = _raw_from_transformed(updated[index], transforms[index])
    return clamp or None


def _raw_from_transformed(values, transform):
    """Invert a margin transform: ``exp`` for ``log``, a square for ``sqrt``."""
    if not transform:
        return np.asarray(values, dtype=np.float64)
    kind, _lower = transform
    values = np.asarray(values, dtype=np.float64)
    return np.exp(values) if kind == "log" else np.square(values)


def _clamped_for(data, interaction, clamp):
    """``data`` with the clamped marginal columns of ``interaction`` replaced.

    The replacement is a new mapping; the frame the caller holds is unchanged.
    The clamp is computed from the raw column. Where that is missing, the value
    in ``data`` is kept, because the recipe may have imputed it since.
    """
    if not clamp:
        return data
    overrides = {column: np.where(np.isnan(clamp[column]),
                                  np.asarray(data[column], dtype=float), clamp[column])
                 for column in (interaction.left.column, interaction.right.column)
                 if column in clamp}
    return {**data, **overrides} if overrides else data


def _replay_model_fills(model, newdata):
    """Fill the model-based imputations of ``newdata`` before a tensor margin reads them.

    A tensor margin over a column fitted with ``na_action="impute_model"`` is
    rebuilt from the raw column, so the model's fill and that column's
    missing-value indicator are applied first. The rest of the recipe runs
    after the margins, as before. Nothing is applied for a model without
    model-based fills.
    """
    from mboostrs.transforms import TransformRecipe, apply_recipe

    recipe = getattr(model, "_transform_recipe", None)
    steps = tuple(recipe.steps) if recipe else ()
    targets = {s.name for s in steps if s.kind == "impute_model"}
    if not targets:
        return newdata
    pre = tuple(s for s in steps
                if s.kind == "impute_model"
                or (s.kind == "missing_indicator" and s.source in targets))
    return apply_recipe(TransformRecipe(pre), newdata)


def _replay_interactions(model, newdata, buser_newdata, stage=None,
                         unseen_levels="error", clamp=None):
    """Rebuild each %X% interaction's tensor design on prediction data.

    ``clamp`` maps a marginal column to the values its B-spline basis is
    evaluated at instead (see :func:`_tensor_margin_clamp`).

    Returns updated ``(newdata, buser_newdata)``. Each marginal design is
    rebuilt at the new rows and their row-wise tensor is supplied as the buser
    design for the interaction's derived column.

    The fit builds the two kinds at different points: a ``%X%`` tensor
    (derived column ``__ix<k>``) from the raw columns before the factor
    encoding, a factor ``by=`` (``__by<k>``) from the encoded columns after
    it. ``stage="raw"`` or ``"encoded"`` replays only that kind, so the
    caller can run the recipe between them; ``None`` replays both.

    ``unseen_levels`` is the predict policy. ``zero_effect`` codes a level
    the fit never saw to contribute nothing; ``average`` codes it as the mean
    of the level rows, so the term predicts it at the mean of its level
    effects. The two differ whenever those effects do not average to zero:
    a factor ``by=`` fits each level's difference from the reference level.
    """
    interactions = getattr(model, "_interactions", None)
    if interactions and stage is not None:
        prefix = "__ix" if stage == "raw" else "__by"
        interactions = [i for i in interactions if i.derived.startswith(prefix)]
    if newdata is None or not interactions:
        return newdata, buser_newdata
    if stage in (None, "raw"):
        newdata = _replay_model_fills(model, newdata)
    from mboostrs.interactions import build_tensor_design

    unseen = {"zero_effect": "zero", "average": "average"}.get(unseen_levels, "error")

    newdata = (
        dict(newdata)
        if isinstance(newdata, dict)
        else {c: np.asarray(newdata[c]) for c in newdata.columns}
    )
    buser_newdata = dict(buser_newdata) if buser_newdata else {}

    n_rows = None
    for interaction in interactions:
        design = build_tensor_design(
            interaction, _clamped_for(newdata, interaction, clamp), unseen=unseen)
        buser_newdata[interaction.derived] = design
        n_rows = design.shape[0]
    for interaction in interactions:
        if interaction.derived not in newdata:
            newdata[interaction.derived] = np.zeros(n_rows)
    return newdata, buser_newdata

def _missing_column_message(name: str, available: list) -> str:
    """Explain a missing column in terms of the model rather than the frame.

    Indexing a frame for a column the model needs raises the backend's own
    error — polars says only `"yearc" not found` — which does not say that a
    *model* wanted it, nor what else it will want. On the prediction path the
    caller usually has the training frame to hand and needs to know which
    columns to carry over.
    """
    close = [c for c in available if c.lower() == name.lower()]
    hint = f" Did you mean {close[0]!r}?" if close else ""
    shown = ", ".join(map(repr, available[:12]))
    if len(available) > 12:
        shown += f", ... ({len(available)} columns)"
    return (
        f"column {name!r} is required by the model but is not in the data."
        f"{hint} Available: {shown}"
    )


def _missing_column(name: str, available: list) -> MboostrsKeyError:
    """Raise a ``MboostrsKeyError`` for a column the model needs.

    A ``KeyError`` subclass, so existing ``except KeyError`` handlers keep
    working; carries ``code="missing_column"`` and ``subject=<name>`` for
    handlers that want the name without parsing the message.
    """
    return MboostrsKeyError(
        _missing_column_message(name, available),
        code="missing_column",
        subject=name,
        details=_missing_column_message(name, available),
    )


def _confint_groups(model, groups, n):
    """The group label of every training row for ``confint(groups=)``.

    ``groups`` is a column of the training data, by name, or one label per
    row. ``None`` means rows are resampled individually.
    """
    if groups is None:
        return None
    if isinstance(groups, str):
        data = getattr(model, "_data", None)
        if data is None:
            raise ValueError(
                f"groups={groups!r} names a column, but this model does not "
                f"carry its training data; pass the {n} group labels as an array")
        labels = np.asarray(_extract_column(data, groups))
    else:
        labels = np.asarray(groups)
    if labels.ndim != 1 or labels.shape[0] != n:
        raise ValueError(
            f"groups= needs one label per training row ({n}); got "
            f"{labels.shape[0] if labels.ndim else 0}")
    return labels


def _has_column(data, name: str) -> bool:
    """Whether `data` holds a column literally called `name`."""
    if hasattr(data, "columns"):
        return name in list(data.columns)
    if isinstance(data, dict):
        return name in data
    return False


def _frame_length(data, name: str) -> int:
    """Row count a pseudo-column must have: the length of the frame itself.

    A frame is a pandas/polars object with ``columns``, a mapping of column
    name to array, or a Series-like object. A mapping reports the number of
    its keys as ``len``, so its rows are read off the first value instead.
    """
    if hasattr(data, "columns"):
        return int(len(data))
    if isinstance(data, dict):
        if not data:
            raise MboostrsKeyError(
                f"column {name!r} is required by the model but the data is empty",
                code="missing_column", subject=name, details="empty data")
        first = next(iter(data.values()))
        return int(np.asarray(first).ravel().size or len(first))
    if hasattr(data, "to_numpy") or hasattr(data, "__len__"):
        return int(len(data))
    raise TypeError(f"Cannot extract column {name!r} from {type(data)}")


def _stack_columns(columns: list, n: int) -> np.ndarray:
    """Stack predictor columns into an ``(n, p)`` design, with ``p = 0`` when
    there are none (an offset-only ``y ~ 1`` model)."""
    if not columns:
        return np.empty((n, 0), dtype=np.float64)
    return np.column_stack(columns)


_SURVIVAL_RUST_NAMES = ("coxph", "coxph_counting", "weibull", "loglog", "lognormal",
                        "gehan", "cindex")


def _survival_y(data, response_name):
    """The engine's survival response for a ``Surv(...)`` name tuple.

    ``(time, status)`` becomes ``[time..., status...]``; the counting-process
    ``(start, stop, status)`` becomes ``[stop..., status..., start...]``, the
    layout of the ``coxph_counting`` family.
    """
    if len(response_name) == 3:
        start, stop, status = (_extract_column(data, name) for name in response_name)
        return np.concatenate([stop, status, start])
    return np.concatenate([_extract_column(data, response_name[0]),
                           _extract_column(data, response_name[1])])


def _counting_process_family(family, response_name):
    """The family a ``Surv(...)`` fit runs with.

    ``Surv(start, stop, status)`` is fitted only by ``CoxPH``, as its
    counting-process form; any other family refuses it. A two-name response
    keeps the family it was given.
    """
    from mboostrs.families import CoxPH, counting_process_cox, is_counting_process

    if not (isinstance(response_name, tuple) and len(response_name) == 3):
        return CoxPH() if is_counting_process(family) else family
    if not isinstance(family, CoxPH):
        raise ValueError(
            f"Surv(start, stop, status) is a counting-process response, which "
            f"only CoxPH() fits; {type(family).__name__} takes Surv(time, status) "
            f"with one row per subject")
    return family if is_counting_process(family) else counting_process_cox()


def _survival_fit_response(data, response_name, family, zero_time_families=()):
    """``(family, y, n)`` for a fit with a ``Surv(...)`` response.

    ``Surv(start, stop, status)`` switches ``CoxPH`` to its counting-process
    form (see :func:`_counting_process_family`). ``Surv(time, status)`` with
    ``CoxPH`` warns when another column looks like an ignored entry time. A
    zero time in one of `zero_time_families` is replaced by a tenth of the
    smallest positive time, as R's Weibull and Loglog do.
    """
    from mboostrs.families import CoxPH

    family = _counting_process_family(family, response_name)
    if len(response_name) == 3:
        y = _survival_y(data, response_name)
        return family, y, len(y) // 3
    time_name, event_name = response_name
    time_arr = _extract_column(data, time_name).copy()
    event_arr = _extract_column(data, event_name)
    if isinstance(family, zero_time_families) and np.any(time_arr == 0):
        nonzero = np.sort(np.unique(time_arr[time_arr > 0]))
        if len(nonzero) > 0:
            time_arr[time_arr == 0] = nonzero[0] / 10.0
    if isinstance(family, CoxPH):
        _warn_ignored_entry_times(data, response_name, stacklevel=4)
    return family, np.concatenate([time_arr, event_arr]), len(time_arr)


#: Share of the positive values of a candidate entry column that must be
#: matched by a censored row stopping at that value before a
#: ``Surv(time, status)`` fit is warned about it.
_ENTRY_CHAIN_SHARE = 0.9


def _chained_share(entry, time, status):
    """Share of the positive entries that a censored row stops at.

    When a subject is split into start-stop rows, each row but the last ends
    censored at the time the next one starts, so every positive start ``s``
    is matched by at least as many rows with ``time == s`` and status 0.
    """
    censored_stops = time[status == 0]
    stop_values, stop_counts = np.unique(censored_stops, return_counts=True)
    available = dict(zip(stop_values.tolist(), stop_counts.tolist(), strict=True))
    starts, start_counts = np.unique(entry[entry > 0], return_counts=True)
    matched = sum(count for value, count in zip(starts.tolist(), start_counts.tolist(),
                                                strict=True)
                  if available.get(value, 0) >= count)
    return matched / max(int(start_counts.sum()), 1)


def _warn_ignored_entry_times(data, response_name, stacklevel=3):
    """Warn when ``Surv(time, status)`` is fitted to start-stop rows.

    Counting-process rows chain: a subject's next interval starts where its
    previous one stopped, censored. A numeric column that is below the time
    on every row, takes several values, and whose positive values are each
    matched by censored rows stopping there is such an entry column. A
    two-name ``Surv`` treats every row as at risk from time zero, which biases
    a time-varying effect.
    """
    import warnings

    time_name, status_name = response_name
    time = _extract_column(data, time_name)
    status = _extract_column(data, status_name)
    for name in column_names(data):
        if name in response_name:
            continue
        try:
            values = np.asarray(data[name], dtype=np.float64).ravel()
        except (TypeError, ValueError, KeyError):
            continue
        if values.shape != time.shape or not np.all(np.isfinite(values)):
            continue
        if len(np.unique(values)) <= 2 or values.min() < 0 or np.any(values >= time):
            continue
        if not np.any(values > 0):
            continue
        chained = _chained_share(values, time, status)
        if chained >= _ENTRY_CHAIN_SHARE:
            warnings.warn(
                f"column {name!r} looks like an entry time: it is below "
                f"{time_name!r} on every row, and {chained:.0%} of its positive "
                f"values are where a censored row stops, as consecutive start-stop "
                f"rows of one subject are. Surv({time_name}, {status_name}) ignores "
                f"it and counts every row as at risk from time zero, which biases "
                f"a time-varying effect. Write Surv({name}, {time_name}, "
                f"{status_name}) to fit the counting-process Cox model.",
                UserWarning, stacklevel=stacklevel)
            return


def _is_binomial_cbind(family, response_name) -> bool:
    """Whether the response is Binomial ``cbind(successes, failures)``."""
    return (isinstance(family, Binomial) and isinstance(response_name, tuple)
            and len(response_name) == 2)


def _binomial_cbind_response(data, response_name):
    """Success proportion and trial count of ``cbind(successes, failures)``.

    The fit uses the proportion as its response and multiplies the trial
    count into the observation weights, which makes the model identical to
    ``p ~ ...`` fitted with ``weights=trials``.
    """
    success = _extract_column(data, response_name[0])
    failure = _extract_column(data, response_name[1])
    total = success + failure
    if np.any(total == 0):
        raise ValueError("Binomial cbind response has zero trials in some observations")
    return success / total, total


def _extract_response(data, response_name, family):
    """The response vector the engine fits.

    ``Surv(time, event)`` becomes the stacked ``[times..., events...]``
    vector, Binomial ``cbind(successes, failures)`` the success proportion
    (its trial counts are in the model's weights), and a single name its
    column.
    """
    if _is_binomial_cbind(family, response_name):
        return _binomial_cbind_response(data, response_name)[0]
    if _family_rust_name(family) in _SURVIVAL_RUST_NAMES and isinstance(response_name, tuple):
        return _survival_y(data, response_name)
    return _extract_column(data, response_name)


def _extract_column(data, name: str) -> np.ndarray:
    """Extract a numeric column by name from a pandas/polars DataFrame or dict.

    Selects the named column explicitly. (Relying on a DataFrame's
    ``__dataframe__`` attribute as a proxy is fragile — without it the whole
    frame would be returned instead of the column.)

    The name ``"1"`` is the formula intercept, as in R's ``y ~ 1``, but only
    when no column of the frame is actually called that — the convention
    :func:`~mboostrs.formula.expand_formula` documents: a real column named
    ``"1"`` keeps referring to the column, and the intercept is spelled
    differently or fitted through an LSS parameter formula, which is where an
    intercept-only right-hand side is meaningful.
    """
    if name == "1" and not _has_column(data, "1"):
        return np.ones(_frame_length(data, name), dtype=np.float64)
    if hasattr(data, "columns"):
        # pandas / polars DataFrame: index the named column, then to numpy.
        if name not in list(data.columns):
            raise _missing_column(name, list(data.columns))
        col = data[name]
        arr = col.to_numpy() if hasattr(col, "to_numpy") else np.asarray(col)
    elif isinstance(data, dict):
        if name not in data:
            raise _missing_column(name, list(data))
        arr = np.asarray(data[name])
    elif hasattr(data, "to_numpy"):
        # A Series-like object that already represents the column.
        arr = data.to_numpy()
    else:
        raise TypeError(f"Cannot extract column {name!r} from {type(data)}")
    try:
        result = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(_non_numeric_message(name, arr)) from exc
    if not np_all_finite(result):
        raise ValueError(_nonfinite_message(f"Column '{name}'", result))
    return result


def _cbind_proportion(data, response_name) -> np.ndarray:
    """The response vector a Binomial ``cbind(success, failure)`` fit reads.

    The fit itself reads the two columns as the proportion
    ``success / (success + failure)`` and folds the trial count into the
    weights, which the model keeps. Every path that rebuilds the response
    from the retained columns -- cross-validated risk, stability
    selection and the fingerprint
    of what it fits -- must rebuild this same one-row-per-observation
    vector, not stack the two raw columns: stacking is the layout a
    survival ``Surv(time, event)`` response is stored in, and handing it
    to the engine for a cbind fit pairs ``2 * n`` responses with ``n``
    design rows.
    """
    success = _extract_column(data, response_name[0])
    failure = _extract_column(data, response_name[1])
    total = success + failure
    if np.any(total == 0):
        raise ValueError("Binomial cbind response has zero trials in some observations")
    return success / total


def _non_numeric_message(name, arr) -> str:
    """Name the column and a few of its values when they will not convert.

    The bare numpy error names one value and neither the column nor the fix:
    ``could not convert string to float: 'high'``. This names the column,
    what it holds, and the two ways out.
    """
    seen: list[str] = []
    try:
        for value in np.asarray(arr).ravel().tolist():
            if value is None or value != value:
                continue
            text = repr(value)
            if text not in seen:
                seen.append(text)
            if len(seen) == 3:
                break
    except (TypeError, ValueError):
        seen = []
    example = ", ".join(seen) if seen else "its first rows are not numbers"
    return (
        f"Column {name!r} holds values that are not numbers (for example "
        f"{example}); supply the numeric values, or -- for a categorical "
        "response -- fit gamboost with family=Multinomial(), which encodes "
        "three or more class labels itself, or code two classes as 0/1 for "
        "family=Binomial()"
    )


def _nonfinite_message(subject: str, values: np.ndarray) -> str:
    """Describe where an input went non-finite.

    Names the kind, the count, and the first offending row, so the caller can
    go look at the data instead of bisecting the frame. `subject` is the
    already-formatted description of what failed, e.g. ``Column 'x'``.
    """
    nan_mask = np.isnan(values)
    inf_mask = np.isinf(values)
    n_nan = int(nan_mask.sum())
    n_inf = int(inf_mask.sum())

    parts = []
    if n_nan:
        parts.append(f"{n_nan} NaN")
    if n_inf:
        parts.append(f"{n_inf} Inf")
    counts = " and ".join(parts)

    first = int(np.flatnonzero(nan_mask | inf_mask)[0])
    remedy = "drop or impute these rows first."
    if n_nan and not n_inf and subject.startswith("Column"):
        # A missing predictor value has a built-in remedy; an infinite one,
        # or a missing weight, does not.
        remedy = ("pass na_action='impute' to the fit (median fill plus a "
                  "missing-value indicator term, replayed when predicting new "
                  "rows), na_action='impute_model' when the other covariates "
                  "predict the column (the same, with a model-based fill), or "
                  "na_action='omit' (drop those rows), or drop or impute them "
                  "yourself first.")
    return (
        f"{subject} contains {counts} value(s) out of {values.size} "
        f"(first at row {first}). Fitting and prediction require finite "
        f"values; {remedy}"
    )


def np_all_finite(arr: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(arr)))
