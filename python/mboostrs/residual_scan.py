"""What the residuals of a fitted model still follow."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from mboostrs._names import quote_name

__all__ = ["ResidualFinding", "ResidualScan", "scan_residuals"]


@dataclass(frozen=True)
class ResidualFinding:
    """One structure the residuals follow.

    ``gain`` is the mean squared error the structure removes on held-out rows,
    per row, and ``se`` its standard error over held-out blocks. ``share`` is
    the gain divided by the residual mean square the scan started from. ``z``
    is the gain in standard errors, adjusted for the number of blocks.
    For a group shift, ``z`` is instead the change in level in standard errors
    after allowing for the search over dates and groups; for a slope by two
    factors it is the held-out effect in standard errors after allowing for the
    combinations tried. ``se`` is then the gain divided by ``z``.
    ``terms`` are formula terms that express the structure; columns they need
    and the data lack are made by :meth:`ResidualScan.add_columns`.
    """

    kind: str
    columns: tuple[str, ...]
    meaning: str
    gain: float
    se: float
    share: float
    terms: tuple[str, ...]
    z: float
    notes: tuple[str, ...] = ()
    stand_ins: tuple[str, ...] = ()
    detail: dict = field(default_factory=dict, repr=False)


class ResidualScan(list):
    """:class:`ResidualFinding` rows in the order they were taken."""

    def __init__(self, rows, *, spread, carry_over, tested, rounds, share, untested, features,
                 formula, limits=()):
        super().__init__(rows)
        self.spread = spread
        self.carry_over = carry_over
        self.tested = tested
        self.rounds = rounds
        self.share = share
        self.untested = tuple(untested)
        self.formula = formula
        #: What the scan did not look for, as sentences.
        self.limits = tuple(limits)
        self._features = features

    def add_columns(self, data):
        """``data`` with the columns that the findings' terms name and it lacks.

        A lagged column looks up earlier rows of the same group, so rows to be
        predicted must be passed together with the history before them. Where a
        group has no earlier row, the column holds the value the original
        column rests on, or its median.
        """
        frame = data if isinstance(data, pl.DataFrame) else pl.DataFrame(data)
        for make in self._features.values():
            frame = frame.with_columns(make(frame))
        return frame

    def specifications(self, top=5, *, cumulative=False) -> dict[str, str]:
        """Right-hand sides for ``compare_specifications``: the scanned formula
        under ``"current"``, then the formula with each finding added on its
        own, or with ``cumulative=True`` with all findings up to that one."""
        if self.formula is None:
            raise ValueError("pass a fitted formula model to scan_residuals to get specifications; "
                             "for a plain residual, use the terms of each finding")
        from mboostrs.explore import split_terms

        out = {"current": self.formula}
        terms: list[str] = []
        # Learner and columns of the terms already there, whatever their options.
        present = {_term_key(t) for t in split_terms(self.formula)}
        for row in self[:top]:
            terms = [*terms, *row.terms] if cumulative else list(row.terms)
            new = [t for t in dict.fromkeys(terms) if _term_key(t) not in present]
            if new and row.terms:
                name = f"+ {' : '.join((row.kind, *row.columns))}"
                out[name] = " + ".join([self.formula, *new])
        return out

    def __repr__(self) -> str:
        if self:
            lines = [f"The residuals still follow {len(self)} structure"
                     f"{'s' if len(self) > 1 else ''}, strongest first at each step:"]
            for i, row in enumerate(self, 1):
                lines.append(f"{i:>2}. {row.meaning}")
                lines.append(f"    removes {row.share:.1%} of the residual mean square on held-out "
                             f"rows ({row.z:.1f} standard errors)")
                if row.terms:
                    lines.append(f"    term: {' + '.join(row.terms)}")
                lines += [f"    note: {note}" for note in row.notes]
                if row.stand_ins:
                    more = len(row.stand_ins) - 4
                    lines.append("    no longer needed after this: " + "; ".join(row.stand_ins[:4])
                                 + (f"; {more} more" if more > 0 else ""))
        else:
            lines = ["No structure found among the candidates tested."]
        lines += [f"Spread: {row['meaning']}" for row in self.spread[:3]]
        if self.carry_over and abs(self.carry_over["z"]) > 4:
            lines.append(f"Carry-over: what is left correlates {self.carry_over['correlation']:.2f} "
                         "with the previous step of the same group, so standard errors that treat "
                         "rows as independent are too small.")
        lines.append(f"{self.tested} candidates were tested in each of {self.rounds} rounds. A finding is "
                     "a lead: test it with compare_specifications, and confirm it on rows kept aside.")
        if self.untested:
            lines.append("Not tested, too few groups: " + ", ".join(self.untested))
        lines += [f"Not tested: {limit}" for limit in self.limits]
        return "\n".join(lines)

    __str__ = __repr__


def _term_key(term):
    from mboostrs.formula import term_variables

    learner = term.split("(", 1)[0].strip()
    return (learner, "%X%" in term, "by=" in term.replace(" ", ""), tuple(term_variables(term)))


def _number(value) -> str:
    return f"{value:.4g}"


def _steps(series):
    """Whole-number steps of a time column, and the size of one step."""
    kind = series.dtype
    if kind == pl.Date:
        raw = series.cast(pl.Int32).cast(pl.Int64)
    elif isinstance(kind, pl.Datetime) or kind == pl.Datetime:
        raw = series.cast(pl.Datetime("us")).cast(pl.Int64)
    elif kind.is_numeric():
        raw = series.cast(pl.Float64)
    else:
        raise ValueError(f"time column {series.name!r} has type {kind}; "
                         "use a date, a datetime or a number")
    if raw.null_count() or not np.isfinite(raw.cast(pl.Float64).to_numpy()).all():
        raise ValueError(f"time column {series.name!r} has missing values")
    values = raw.to_numpy()
    distinct = np.unique(values)
    if len(distinct) < 2:
        raise ValueError(f"time column {series.name!r} has one distinct value")
    gaps, counts = np.unique(np.diff(distinct), return_counts=True)
    step = gaps[np.argmax(counts)]
    return np.rint((values - distinct[0]) / step).astype(np.int64), distinct[0], step


def _lag_column(lag, window, group, time, column, largest, fill):
    """A function that makes an earlier value, or a summary of earlier values;
    ``fill`` stands where the group has no earlier row."""
    def make(frame, new):
        steps, _, _ = _steps(frame[time])
        base = pl.DataFrame({"g": frame[group].cast(pl.String), "t": steps})
        past = base.with_columns(v=frame[column])
        parts = []
        for k in (range(1, window + 1) if window else [lag]):
            parts.append(base.with_columns(t=pl.col("t") - k).join(
                past, on=["g", "t"], how="left", maintain_order="left")["v"].alias(f"v{k}"))
        table = pl.DataFrame(parts)
        if len(parts) == 1:
            return parts[0].fill_null(fill).alias(new)
        whole = pl.all_horizontal(pl.all().is_not_null())
        value = pl.max_horizontal(pl.all()) if largest else pl.mean_horizontal(pl.all())
        return table.select(pl.when(whole).then(value).otherwise(fill).alias(new))[new]
    return make


class _Columns:
    """The columns offered to the scan, as numbers and level codes."""

    def __init__(self, frame, skip, time):
        self.names: list[str] = []
        self.values: list[np.ndarray] = []
        self.levels: list[int] = []
        self.labels: list[list[str] | None] = []
        self.lag: list[bool] = []
        self.features: dict[str, Any] = {}
        self.skipped: list[str] = []
        for name in frame.columns:
            if name not in skip:
                self._add(name, frame[name], lag=True)
        if time is not None:
            series = frame[time]
            steps, _, _ = _steps(series)
            self._append(time, steps.astype(float), 0, None, False)
            if series.dtype in (pl.Date, pl.Datetime):
                taken = set(frame.columns)
                for suffix, part in (("weekday", lambda s: s.dt.weekday()),
                                     ("hour", lambda s: s.dt.hour())):
                    if suffix == "hour" and series.dtype == pl.Date:
                        continue
                    name = f"{time}_{suffix}"
                    code = part(series).cast(pl.Int64).to_numpy()
                    if name in taken or len(np.unique(code)) < 2:
                        continue
                    levels, coded = np.unique(code, return_inverse=True)
                    self._append(name, coded.astype(float), len(levels), [str(v) for v in levels], False)
                    self.features[name] = (
                        lambda f, part=part, name=name: part(f[time]).cast(pl.String).alias(name))

    def _append(self, name, values, levels, labels, lag):
        self.names.append(name)
        self.values.append(values)
        self.levels.append(levels)
        self.labels.append(labels)
        self.lag.append(lag)

    def _add(self, name, series, lag):
        kind = series.dtype
        if kind == pl.Boolean:
            series, kind = series.cast(pl.Int8), pl.Int8
        if kind.is_numeric():
            values = series.cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
            values[~np.isfinite(values)] = np.nan
            present = values[~np.isnan(values)]
            if len(present) and present.min() < present.max():
                self._append(name, values, 0, None, lag)
            return
        if kind in (pl.String, pl.Categorical, pl.Enum):
            labels = series.cast(pl.String).fill_null("(missing)")
            levels, coded = np.unique(labels.to_numpy().astype(str), return_inverse=True)
            if len(levels) > max(50, 0.05 * len(series)):
                self.skipped.append(f"{name} ({len(levels)} labels; pass it as groups=)")
            elif len(levels) > 1:
                self._append(name, coded.astype(float), len(levels), list(levels), False)
            return
        self.skipped.append(f"{name} (type {kind}; pass it as time= if it orders the rows)")


def _response_of(model, data):
    """The column of ``data`` that holds a direct fit's outcome."""
    y = np.asarray(model._y, dtype=float)
    for name in data.columns:
        kind = data[name].dtype
        if (kind.is_numeric() or kind == pl.Boolean) and len(y) == data.height and np.array_equal(
                data[name].cast(pl.Float64).to_numpy(), y, equal_nan=True):
            return name
    raise ValueError("pass response=, the name of the outcome column in data")


def _scaled_residual(model):
    """Response residuals of a direct fit, divided by the standard deviation
    that a family with a mean-dependent variance gives each row."""
    left = np.asarray(model.residuals(), dtype=float)
    mu = np.asarray(model._y, dtype=float) - left
    tiny = 1e-8
    if model.family == "Binomial":
        return left / np.sqrt(np.clip(mu * (1 - mu), tiny, None))
    if model.family == "Poisson":
        return left / np.sqrt(np.clip(mu, tiny, None))
    if model.family == "NBinomial":
        return left / np.sqrt(np.clip(mu + mu**2 / model.theta, tiny, None))
    if model.family in ("Gamma", "GammaReg"):
        return left / np.clip(mu, tiny, None)
    return left


def _is_relative(model, residual):
    """Whether the residual is ``y / mu - 1`` of a gamma model."""
    family = getattr(model, "family", None)
    names = {family if isinstance(family, str) else type(family).__name__,
             type(getattr(model, "_family", None)).__name__}
    return bool(names & {"Gamma", "GammaReg"}) and float(np.min(residual, initial=0.0)) > -1.0


def _model_parts(model, data, response):
    """``(residual, right-hand side, response name)`` of a fitted model."""
    from mboostrs._residuals import available_kinds, residuals
    from mboostrs.selection import GamRefit

    if isinstance(model, GamRefit):
        return (_scaled_residual(model), " + ".join(model.terms) or "1",
                response or _response_of(model, data))
    formula = getattr(model, "formula", None)
    if not isinstance(formula, str):
        raise TypeError(f"scan_residuals reads mb.gam, gamboost and glmboost models, not a "
                        f"{type(model).__name__}; pass its residuals as an array")
    left, _, right = formula.partition("~")
    left = left.strip().strip("`")
    response = response or (left if left in data.columns else None)
    if response is None:
        raise ValueError("pass response=, the name of the outcome column in data")
    kinds = available_kinds(model)
    kind = next((k for k in ("pearson", "deviance", "quantile", "response") if k in kinds), None)
    if kind is None:
        raise TypeError(f"cannot take residuals of this model (it offers {', '.join(kinds)}); "
                        "pass them as an array")
    return np.asarray(residuals(model, kind=kind), dtype=float), right.strip(), response


def scan_residuals(model, data, *, response=None, groups=None, time=None, exclude=(), max_lag=7,
                   threshold=3.5, max_findings=12, seed=0, max_event_lag=30) -> ResidualScan:
    """Scan the residuals of a fitted model for structure it leaves out.

    The scan tests, on the residuals:

    * every column, as a line, a single step and a curve, including columns
      the model does not use and, for a date, the weekday and the date itself;
    * every pair of columns, against the additive model of the two, so a pair
      is found when neither column matters on its own;
    * a numeric column's slope by the combinations of two factors, so a slope
      that applies only in one class on one kind of day is found;
    * with ``groups`` and ``time``, the values of each column 1 to ``max_lag``
      steps earlier in the same group (1 to ``max_event_lag`` for a column that
      marks events), and their maximum or mean over 3 and 7 steps;
    * with ``groups``, levels and slopes that differ between groups;
    * with ``groups`` and ``time``, a shift in the level of single groups,
      lasting or for a limited time, with its dates and the groups that share
      it.

    The printed result says which delays and combinations were not tested.

    Each candidate is fitted on four fifths of the rows and scored on the rest.
    Rows are held out in stretches of time when ``time`` is given, and whole
    groups are held out for a column that is constant within groups. The
    strongest candidate is then removed from the residuals and everything is
    tested again, until no candidate reaches ``threshold`` standard errors.
    Candidates that lose their gain when a finding is removed are listed with
    it: they stood in for it.

    The scan also reports columns that the size of the residuals depends on,
    measured by their absolute value (of the deviance residuals for a gamma
    model). The strongest is divided out before the
    next is searched for, so a column that only follows another is not listed.
    The last result is the correlation of what is left with the previous step of
    its group.

    Parameters
    ----------
    model : fitted model or array
        A model from `mb.gam`, `gamboost` or `glmboost`, or the residuals of
        any model, one per row of ``data``. Residuals from held-out rows
        (out-of-fold predictions) suit a flexible model best.
    data : DataFrame
        The rows the residuals belong to, including columns the model does not
        use.
    response : str, optional
        The outcome column, left out of the scan. Read from a formula model.
    groups : str, optional
        The column that names the unit observed repeatedly, such as a shop.
    time : str, optional
        A date, datetime or numeric column that orders the rows. One step is
        its most common spacing.
    exclude : sequence of str
        Columns to leave out, such as those recorded after the outcome.
    max_lag : int, default 7
        Largest number of steps back; 0 tests no earlier values.
    max_event_lag : int, default 30
        The same for a column that marks events: one that holds a single value
        in three quarters of the rows or more, such as a mailing that goes out
        now and then. Effects of events are often delayed by weeks.
    threshold : float, default 3.5
        Standard errors a gain must reach.
        A group shift and a slope by two factors need one less, because their
        ``z`` already allows for everything that was tried.
    max_findings : int, default 12
        Largest number of findings.
    seed : int, default 0
        Seed of the held-out blocks of rows and groups.

    Returns
    -------
    ResidualScan
        A list of :class:`ResidualFinding`. Printing it gives the report;
        ``specifications()`` and ``add_columns(data)`` prepare the findings
        for :func:`compare_specifications`.

    Examples
    --------
    >>> fit = mb.gam("sales ~ bbs(ads) + brandom(shop)", d)
    >>> found = mb.scan_residuals(fit, d, groups="shop", time="date")
    >>> print(found)
    >>> mb.compare_specifications(found.specifications(), found.add_columns(d), "sales",
    ...                           estimator="reml", folds=folds)
    """
    from mboostrs._rust import residual_scan

    frame = data if isinstance(data, pl.DataFrame) else (
        pl.from_pandas(data) if type(data).__module__.startswith("pandas") else pl.DataFrame(data))
    exclude = {exclude} if isinstance(exclude, str) else set(exclude)
    for what, names in (("groups", {groups}), ("time", {time}), ("exclude", exclude),
                        ("response", {response})):
        if unknown := sorted(n for n in names if n is not None and n not in frame.columns):
            raise ValueError(f"{what} names no column of data: {', '.join(map(repr, unknown))}")
    formula = None
    relative = False
    if hasattr(model, "predict"):
        residual, formula, response = _model_parts(model, frame, response)
        relative = _is_relative(model, residual)
    else:
        residual = np.asarray(model, dtype=float).ravel()
    if len(residual) != frame.height:
        raise ValueError(f"there are {len(residual)} residuals and {frame.height} rows of data; "
                         "pass the rows the model was fitted on")
    if not np.isfinite(residual).all():
        raise ValueError("the residuals have missing values; drop those rows from data and residuals")

    columns = _Columns(frame, exclude | {response, groups, time}, time)
    if not columns.names and groups is None:
        raise ValueError("data has no columns to scan")
    codes = None
    labels: np.ndarray | list[str] = []
    if groups is not None:
        labels, coded = np.unique(frame[groups].cast(pl.String).fill_null("(missing)")
                                  .to_numpy().astype(str), return_inverse=True)
        codes = coded.astype(np.uint32).tolist()
    steps, first, step = _steps(frame[time]) if time is not None else (None, None, None)
    if groups is not None and time is not None and max_lag > 0:
        double = pl.DataFrame({"g": frame[groups], "t": steps}).is_duplicated().any()
        if double:
            raise ValueError(f"{groups!r} has more than one row at the same {time!r}, so earlier values "
                             "are not defined; aggregate the rows, or leave out groups= or time=")
    x = np.column_stack(columns.values) if columns.names else np.zeros((frame.height, 0))
    raw = json.loads(residual_scan(
        np.ascontiguousarray(residual), np.ascontiguousarray(x), columns.levels, columns.lag,
        columns.names.index(time) if time is not None else None, codes,
        len(labels), None if steps is None else steps.tolist(), int(max_lag),
        int(max_event_lag), float(threshold),
        int(max_findings), int(seed), relative))
    words = _Words(frame, columns, groups, labels, time, first, step, formula)
    rows = [words.finding(row) for row in raw["findings"]]
    spread = [{"column": columns.names[r["columns"][0]], "ratio": r["ratio"],
               "z": r["z"], "meaning": words.spread(r)} for r in raw["spread"]]
    limits = _limits(raw, columns, groups, time, max_lag, max_event_lag)
    untested = [*columns.skipped, *(columns.names[j] for j in raw["untestable"])]
    return ResidualScan(rows, spread=spread, carry_over=raw["carry_over"], tested=raw["tested"],
                        rounds=raw["rounds"], share=raw["share"], untested=untested,
                        features=words.features, formula=formula, limits=limits)


def _limits(raw, columns, groups, time, max_lag, max_event_lag):
    """What the scan did not look for, as phrases that follow "Not tested:"."""
    out = []
    if not raw["panel"]:
        missing = [n for n, v in (("groups", groups), ("time", time)) if v is None]
        out.append("earlier values and shifts of single groups"
                   + (f" (they need {' and '.join(f'{n}=' for n in missing)})" if missing else ""))
    elif max_lag <= 0:
        out.append("earlier values (max_lag=0)")
    else:
        events = [columns.names[j] for j in raw["event_columns"]]
        rest = f"; more than {max_event_lag} for {', '.join(events)}" if events else ""
        out.append(f"effects delayed by more than {max_lag} steps{rest} "
                   "(max_lag=, max_event_lag=)")
    combinations = "combinations of three numeric columns"
    out.append(combinations if raw["triples"] else
               f"{combinations}, and slopes by the combinations of two factors")
    return out


class _Words:
    """Turns the scan's numbers into sentences, terms and columns."""

    def __init__(self, frame, columns, groups, labels, time, first, step, formula):
        self.frame, self.columns, self.groups, self.labels = frame, columns, groups, labels
        self.time, self.first, self.step, self.formula = time, first, step, formula
        self.features: dict[str, Any] = {}
        self.joined: dict[tuple[int, int], str] = {}

    def date(self, slot):
        value = self.first + slot * self.step
        kind = self.frame[self.time].dtype
        if kind.is_numeric():
            return int(value) if float(value).is_integer() else value
        return pl.Series([int(value)]).cast(pl.Int32 if kind == pl.Date else pl.Int64).cast(
            pl.Date if kind == pl.Date else pl.Datetime("us"))[0]

    def new(self, name, make):
        while name in self.frame.columns or name in self.features:
            name += "_"
        self.features[name] = lambda frame, name=name: make(frame, name)
        return quote_name(name)

    def term(self, j):
        name = self.columns.names[j]
        if name in self.columns.features:
            self.features[name] = self.columns.features[name]
        return quote_name(name)

    def short(self, row):
        names = [self.columns.names[j] for j in row["columns"]]
        kind, lag = row["kind"], row["lag"]
        return {"column": lambda: names[0], "pair": lambda: f"{names[0]} with {names[1]}",
                "lag": lambda: f"{names[0]} {lag} earlier",
                "recent": lambda: f"{names[0]} over the last {lag}",
                "group slope": lambda: f"{names[0]} by {self.groups}",
                "group level": lambda: f"level of {self.groups}",
                "group shift": lambda: f"shifts in {self.groups}",
                "group episode": lambda: f"temporary shifts in {self.groups}",
                "slope by two factors": lambda: f"{names[0]} by {names[1]} and {names[2]}"}[kind]()

    def spread(self, row):
        name, detail = self.columns.names[row["columns"][0]], row["detail"]
        where = (f" from {_number(detail['from'])} up, by a factor of {detail['factor']:.2f}"
                 if row["form"] == "step" else f"; the largest is {row['ratio']:.2f} times the smallest")
        return f"the size of the residuals changes with {name}{where}"

    def finding(self, row):
        names = tuple(self.columns.names[j] for j in row["columns"])
        meaning, terms, notes = getattr(self, "_" + row["kind"].replace(" ", "_"))(row, names)
        return ResidualFinding(
            kind=row["kind"], columns=names, meaning=meaning, gain=row["gain"], se=row["se"],
            share=row["share"], terms=tuple(terms), z=row["z"], notes=tuple(notes),
            stand_ins=tuple(self.short(r) for r in row["stand_ins"]),
            detail={"form": row["form"], "lag": row["lag"], **(row["detail"] or {})})

    def _column(self, row, names):
        j, name = row["columns"][0], names[0]
        if self.columns.levels[j]:
            return f"{name}: its levels differ", [f"bols({self.term(j)})"], []
        detail = row["detail"]
        if row["form"] == "step":
            cut, below, effect = detail["from"], detail["below"], detail["effect"]
            if name == self.time:
                day = self.date(cut)
                made = self.new(f"{name}_from_step", lambda f, new: (
                    f[name] >= day).cast(pl.Int8).alias(new))
                return f"{name}: a step of {effect:+.3g} from {day}", [f"bols({made})"], []
            made = self.new(f"{name}_from_{_number(cut)}".replace(".", "p").replace("-", "m"),
                            lambda f, new: (f[name] >= cut).cast(pl.Int8).alias(new))
            return (f"{name}: a step of {effect:+.3g} between {_number(below)} and {_number(cut)}, "
                    "flat on either side"), [f"bols({made})"], []
        if row["form"] == "line and step" and name != self.time and "from" in detail:
            cut, below = detail["from"], detail["below"]
            made = self.new(f"{name}_from_{_number(cut)}".replace(".", "p").replace("-", "m"),
                            lambda f, new: (f[name] >= cut).cast(pl.Int8).alias(new))
            return (f"{name}: a jump of {detail['effect']:+.3g} between {_number(below)} and "
                    f"{_number(cut)}, beside a straight line"), \
                [f"bols({quote_name(name)})", f"bols({made})"], []
        if name == self.time:
            made = self.new(f"{name}_step", lambda f, new: self._elapsed(f, new))
            learner = "bols" if row["form"] == "line" else "bbs"
            return f"{name}: a {'trend' if learner == 'bols' else 'slow movement'} over time", \
                [f"{learner}({made})"], []
        learner = "bols" if row["form"] == "line" else "bbs"
        if len(np.unique(self.columns.values[j][~np.isnan(self.columns.values[j])])) < 6:
            learner = "bols"
        shape = "a straight line" if row["form"] == "line" else "a curve"
        return f"{name}: {shape}", [f"{learner}({quote_name(name)})"], []

    def _elapsed(self, frame, new):
        raw = frame[self.time]
        if raw.dtype == pl.Date:
            raw = raw.cast(pl.Int32)
        elif not raw.dtype.is_numeric():
            raw = raw.cast(pl.Datetime("us")).cast(pl.Int64)
        return ((raw.cast(pl.Float64) - float(self.first)) / float(self.step)).alias(new)

    def _pair(self, row, names):
        from mboostrs.explore import pair_terms_for

        (a, b), notes = row["columns"], []
        if row["form"] == "product":
            fit = row["detail"]["cells"]
            sign = "higher" if fit[0] + fit[-1] > 0 else "lower"
            meaning = (f"{names[0]} with {names[1]}: their product matters; the outcome is {sign} "
                       "when both are high or both are low")
        else:
            meaning = f"{names[0]} with {names[1]}: the effect of one depends on the other"
        left, right = self.term(a), self.term(b)
        factors = [self.columns.levels[j] > 0 for j in (a, b)]
        two = [len(np.unique(self.columns.values[j])) == 2 for j in (a, b)]
        if all(factors):
            made = self._joined(a, b)
            return meaning, [f"bols({made})"], notes
        if any(factors):
            x, f = (right, left) if factors[0] else (left, right)
            number = b if factors[0] else a
            learner = "bols" if len(np.unique(self.columns.values[number])) < 6 else "bbs"
            return meaning, [f"bols({f})", f"{learner}({x}, by={f})"], notes
        if row["form"] == "product" or any(two):
            x, by = (left, right) if not two[0] else (right, left)
            if row["form"] == "product" or all(two):
                return meaning, [f"bols({x})", f"bols({by})", f"bols({x}, by={by})"], notes
            return meaning, [f"bols({by})", f"bbs({x})", f"bbs({x}, by={by})"], notes
        return meaning, [pair_terms_for(names[0], names[1])[0]], notes

    def _earlier(self, row, names, new, words, make):
        name = names[0]
        made = self.new(new, make)
        notes = []
        if row["lead_gain"] > 0.5 * row["gain"]:
            notes.append("a later value fits about as well, so this may be shared timing and not a delay")
        few = len(np.unique(self.columns.values[row["columns"][0]])) < 6
        now = quote_name(name)
        terms = [f"bols({now})", f"bols({made})"] if few else [
            f"bbs({now})", f"bbs({made})", f"bbs({now}, knots=5) %X% bbs({made}, knots=5)"]
        return (f"{name}, {words}: the outcome follows it beyond the value of the day itself"
                .replace("of the day itself", "at the time itself")), \
            terms, notes

    def usual(self, name):
        """The most common value of a column that rests on one, else its median."""
        values = self.frame[name].cast(pl.Float64).drop_nulls().to_numpy()
        distinct, counts = np.unique(values, return_counts=True)
        if counts.max() >= 0.5 * len(values):
            return float(distinct[np.argmax(counts)])
        return float(np.median(values))

    def _lag(self, row, names):
        lag = row["lag"]
        maker = _lag_column(lag, 0, self.groups, self.time, names[0], False, self.usual(names[0]))
        return self._earlier(row, names, f"{names[0]}_lag{lag}",
                             f"{lag} step{'s' if lag > 1 else ''} earlier",
                             maker)

    def _recent(self, row, names):
        window = row["lag"]
        values = self.columns.values[row["columns"][0]]
        _, counts = np.unique(values, return_counts=True)
        largest = counts.max() >= 0.5 * len(values)
        maker = _lag_column(0, window, self.groups, self.time, names[0], largest, self.usual(names[0]))
        what = "largest" if largest else "mean"
        return self._earlier(row, names, f"{names[0]}_{what}_last{window}",
                             f"{what} of the {window} steps before",
                             maker)

    def _group_level(self, row, names):  # noqa: ARG002
        return f"{self.groups}: its groups differ in level", [f"brandom({quote_name(self.groups)})"], []

    def _group_slope(self, row, names):
        slopes = np.asarray(row["detail"]["slopes"])
        order = np.argsort(slopes)
        weak = ", ".join(self.labels[g] for g in order[:3])
        strong = ", ".join(self.labels[g] for g in order[::-1][:3])
        group, x = quote_name(self.groups), quote_name(names[0])
        return (f"{names[0]}: its effect differs between {self.groups} groups "
                f"(lowest slopes {weak}; highest {strong})"), \
            [f"brandom({group})", f"brandom({group}, by={x})"], []

    def _slope_by_two_factors(self, row, names):
        (_, a, b), x = row["columns"], quote_name(names[0])
        detail, right = row["detail"], len(self.levels(b))
        excess = np.where(detail["used"], np.subtract(detail["slopes"], detail["additive"]), 0.0)
        cell = int(np.argmax(np.abs(excess)))
        where = (f"{names[1]} {self.levels(a)[cell // right]} and "
                 f"{names[2]} {self.levels(b)[cell % right]}")
        made = self._joined(a, b)
        return (f"{names[0]}: its slope depends on {names[1]} and {names[2]} together; it departs "
                f"most from the sum of the two at {where} ({excess[cell]:+.3g} per unit)"), \
            [f"bols({made})", f"bols({x})", f"bols({x}, by={made})"], []

    def levels(self, j):
        """Labels of a factor's classes, in the order of its codes."""
        if self.columns.levels[j]:
            return list(self.columns.labels[j])
        values = self.columns.values[j]
        found = [_number(v) for v in np.unique(values[~np.isnan(values)])]
        return [*found, "(missing)"] if np.isnan(values).any() else found

    def _joined(self, a, b):
        """The name of the column with the combinations of two factors."""
        if (a, b) in self.joined:
            return self.joined[a, b]
        names = [self.columns.names[j] for j in (a, b)]
        makers = [self.columns.features.get(name) for name in names]

        def make(frame, new):
            parts = [frame.select(maker(frame)).to_series() if maker else frame[name]
                     for name, maker in zip(names, makers, strict=True)]
            return (parts[0].cast(pl.String) + ":" + parts[1].cast(pl.String)).alias(new)
        self.joined[a, b] = self.new("_".join(names), make)
        return self.joined[a, b]

    def _group_shift(self, row, names):  # noqa: ARG002
        parts, terms, key = [], [], self.groups
        for event in row["detail"]["events"]:
            day, members = self.date(event["time"]), [self.labels[g] for g in event["groups"]]
            event["date"], event["labels"] = day, members
            end = None if event["until"] is None else self.date(event["until"])
            event["end"] = end
            shown = ", ".join(members[:12]) + (f" and {len(members) - 12} more" if len(members) > 12 else "")
            parts.append(f"{shown} move by {np.mean(event['sizes']):+.3g} from {day}"
                         + (f" until {end}" if end is not None else ""))
            label = str(day).replace(" ", "_").replace("-", "").replace(":", "").replace(".", "p")

            def make(f, new, day=day, end=end, members=members):
                inside = f[key].cast(pl.String).is_in(members) & (f[self.time] >= day)
                if end is not None:
                    inside &= f[self.time] < end
                return inside.cast(pl.Int8).alias(new)
            made = self.new(f"{'shift' if end is None else 'episode'}_{label}", make)
            terms.append(f"bols({made})")
        return f"{key}: " + "; ".join(parts) + ", relative to the median group", terms, []

    _group_episode = _group_shift
