"""Annotated great_tables tables for the benchmark pages.

The PDF build converts a table's HTML into a LaTeX tabular and keeps text
and bold but not cell fills, so the best value in a column is marked in bold
inside the cell and nothing a reader needs is carried by colour alone.
"""

import polars as pl
from great_tables import GT, loc, style


def _format_num(value, column, *, decimals=3, formats=None,
                percent=(), signed_percent=()):
    """Format a single numeric cell as plain decimal, percentage, or signed gap."""
    if value is None:
        return "–"
    fmt_map = formats or {}
    if column in signed_percent:
        digits = fmt_map.get(column, 1)
        pct = float(value) * 100.0
        if abs(pct) < 0.5 * (10.0 ** (-digits)):
            return f"0.{'0' * digits}%" if digits > 0 else "0%"
        sign = "+" if pct > 0 else "−"
        return f"{sign}{abs(pct):.{digits}f}%"
    if column in percent:
        digits = fmt_map.get(column, 0)
        return f"{float(value) * 100.0:.{digits}f}%"
    digits = fmt_map.get(column, decimals)
    return f"{float(value):.{digits}f}"


def bold_best(gt, frame, better, decimals=3, formats=None,
              percent=(), signed_percent=()):
    """Format ``better``'s columns to ``decimals`` places, the best in bold.

    ``better`` maps a column name to ``"max"``, ``"min"`` or a number, the
    target a value is best closest to; ``formats`` may give a column its own
    number of decimals. Ties at the displayed precision are all bold.
    """
    for column, direction in better.items():
        values = frame[column].drop_nulls()
        if values.is_empty():
            continue
        best = _best(values, direction)
        best_shown = _format_num(
            best, column, decimals=decimals, formats=formats,
            percent=percent, signed_percent=signed_percent,
        )

        def cell(value, column=column, best_shown=best_shown):
            if value is None:
                return "–"
            shown = _format_num(
                value, column, decimals=decimals, formats=formats,
                percent=percent, signed_percent=signed_percent,
            )
            return f"<strong>{shown}</strong>" if shown == best_shown else shown

        gt = gt.fmt(cell, columns=column)
    return gt


def _best(values, direction):
    """The best of ``values``: largest, smallest, or closest to a target."""
    if direction == "max":
        return values.max()
    if direction == "min":
        return values.min()
    return min(values.to_list(), key=lambda v: abs(v - float(direction)))


def shade_mboostrs(gt, column="method"):
    """Shade mboostrs rows on the site (the PDF shows no fills)."""
    return gt.tab_style(style.fill(color="#e8f0fb"),
                        loc.body(rows=pl.col(column).str.starts_with("mboostrs")))


def table(frame, *, title, subtitle, stub="method", stubhead="Method", labels=None,
          spanners=None, better=None, better_row=None, better_row_cols=None,
          decimals=3, formats=None, percent=None, signed_percent=None,
          notes=(), group=None):
    """An annotated comparison table.

    ``labels`` renames columns; ``spanners`` maps a spanner label to its
    columns; ``better`` maps each scored column to ``"max"`` or ``"min"``
    and puts that column's best value in bold (per ``group`` when given, so
    each block of rows has its own best); ``better_row`` (``"min"`` or
    ``"max"``) puts the best value in each row in bold across
    ``better_row_cols`` (or all non-stub, non-group columns); ``formats`` maps
    a column to its number of decimals; ``percent`` formats proportions (0..1)
    as percentages (``72%``); ``signed_percent`` formats relative differences
    (``-0.042`` -> ``−4.2%``, ``+0.009`` -> ``+0.9%``); ``notes`` are source
    notes, one per paragraph.
    """
    better = better or {}
    pct_cols = set(percent or ())
    signed_pct_cols = set(signed_percent or ())
    row_cols = (
        list(better_row_cols) if better_row_cols is not None
        else [c for c in frame.columns if c not in (stub, group)]
    ) if better_row is not None else []
    gt = GT(frame, rowname_col=stub, groupname_col=group).tab_header(
        title=title, subtitle=subtitle).tab_stubhead(stubhead)
    for label, columns in (spanners or {}).items():
        gt = gt.tab_spanner(label, columns)
    if labels:
        gt = gt.cols_label(labels)
    formats = dict(formats or {})
    # Every other float column that is not scored gets the table's decimals.
    for column, dtype in frame.schema.items():
        if (dtype.is_float() and column not in better and column not in row_cols
                and column not in formats and column not in pct_cols
                and column not in signed_pct_cols):
            formats[column] = decimals
    for column in list(frame.columns):
        if column in better or column in row_cols:
            continue
        if column in pct_cols or column in signed_pct_cols:
            gt = gt.fmt(
                lambda v, col=column: _format_num(
                    v, col, decimals=decimals, formats=formats,
                    percent=pct_cols, signed_percent=signed_pct_cols,
                ),
                columns=column,
            )
        elif column in formats:
            gt = gt.fmt_number(columns=column, decimals=formats[column])
    if group is None:
        gt = bold_best(gt, frame, better, decimals, formats, pct_cols, signed_pct_cols)
    else:
        gt = _bold_best_by_group(
            gt, frame, better, decimals, group, formats, pct_cols, signed_pct_cols
        )
    if better_row is not None and row_cols:
        gt = _bold_best_by_row(
            gt, frame, better_row, decimals, formats, row_cols, pct_cols, signed_pct_cols
        )
    gt = gt.sub_missing(missing_text="–")
    if stub in frame.columns and frame[stub].dtype == pl.String:
        gt = shade_mboostrs(gt, stub)
    for note in notes:
        gt = gt.tab_source_note(note)
    return gt


def _as_float(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _bold_best_by_row(gt, frame, direction, decimals, formats, cols,
                      percent=(), signed_percent=()):
    """Format ``cols`` and put each row's best numeric value in bold."""
    for i in range(frame.height):
        nums = []
        raw_vals = {}
        for col in cols:
            val = frame[col][i]
            raw_vals[col] = val
            num = _as_float(val)
            if num is not None:
                nums.append(num)
        best = _best(pl.Series(nums), direction) if nums else None
        for col in cols:
            val = raw_vals[col]
            dtype = frame.schema[col]
            if val is None:
                shown = "–"
            elif dtype.is_float() or col in percent or col in signed_percent:
                s = _format_num(
                    val, col, decimals=decimals, formats=formats,
                    percent=percent, signed_percent=signed_percent,
                )
                best_s = (
                    _format_num(
                        best, col, decimals=decimals, formats=formats,
                        percent=percent, signed_percent=signed_percent,
                    )
                    if best is not None else None
                )
                shown = f"<strong>{s}</strong>" if best_s is not None and s == best_s else s
            else:
                s = str(val)
                num = _as_float(val)
                is_best = best is not None and num is not None and abs(num - best) <= 1e-12
                shown = f"<strong>{s}</strong>" if is_best else s
            gt = gt.fmt(lambda _v, shown=shown: shown, columns=col, rows=[i])
    return gt


def _bold_best_by_group(gt, frame, better, decimals, group, formats,
                        percent=(), signed_percent=()):
    """``bold_best`` with the best taken within each ``group`` of rows."""
    for column, direction in better.items():
        best = {g: _best(part[column].drop_nulls(), direction)
                for (g,), part in frame.group_by(group)
                if part[column].drop_nulls().len() > 0}
        marked = []
        for g, v in zip(frame[group], frame[column], strict=True):
            if v is None:
                marked.append(None)
            else:
                s = _format_num(
                    v, column, decimals=decimals, formats=formats,
                    percent=percent, signed_percent=signed_percent,
                )
                bs = (
                    _format_num(
                        best[g], column, decimals=decimals, formats=formats,
                        percent=percent, signed_percent=signed_percent,
                    )
                    if best.get(g) is not None else None
                )
                marked.append(f"<strong>{s}</strong>" if bs is not None and s == bs else s)
        # fmt sees one value at a time and not its row, so format by position.
        for i, shown in enumerate(marked):
            gt = gt.fmt(lambda _v, shown=shown: "–" if shown is None else shown,
                        columns=column, rows=[i])
    return gt
