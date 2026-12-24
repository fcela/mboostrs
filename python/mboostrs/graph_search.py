"""Read a candidate causal graph as a set of testable model specifications."""
from __future__ import annotations

import json
import time
import warnings
from collections import defaultdict
from typing import Any

import numpy as np
import polars as pl

from mboostrs._names import quote_name
from mboostrs.folds import FoldScheme


def _parts(graph, columns):
    record = graph.to_dict() if hasattr(graph, "to_dict") else graph
    if not isinstance(record, dict):
        raise TypeError("graph must be a mapping of edges or a Kumo CausalGraph")
    declared = [node.get("node") if isinstance(node, dict) else node for node in record.get("nodes", ())]
    if missing := set(declared) - set(columns):
        raise ValueError(f"graph nodes are not data columns: {sorted(missing)}")
    directed = [tuple(pair) for pair in record.get("directed", ())]
    undirected = [tuple(pair) for pair in record.get("undirected", ())]
    for edge in record.get("edges", ()):
        store = directed if edge.get("directed", True) else undirected
        store.append((edge["source"], edge["target"]))
    return directed, undirected


def _splits(frame, target, folds, seed):
    from mboostrs.staged import _make_kfold_splits, _resolve_fold_splits

    y = frame[target].to_numpy()
    if isinstance(folds, FoldScheme):
        return _resolve_fold_splits(frame, y, folds=folds, groups=(), time_col=None,
                                    stratified=False, seed=seed, weights=None)[0]
    return _make_kfold_splits(y, folds=folds, stratified=False, seed=seed)


def _formula(target, columns, learners):
    terms = [learners[col] for col in columns]
    return f"{quote_name(target)} ~ " + (" + ".join(terms) or "1")


def _score(model, frame, y):
    from mboostrs._rust import crps_normal

    prediction = model.predict(frame, type="response", extrapolation="clip", unseen_levels="average")
    residuals = np.asarray(model.residuals(type="response"), dtype=float)
    scale = max(float(np.sqrt(np.mean(residuals**2))), np.finfo(float).eps)
    return float(np.mean(crps_normal(y, prediction, np.full(y.size, scale))))


def _uses(model, variable):
    """Whether a boosted model selected a term of ``variable``; a REML fit
    contains every term of its formula."""
    from mboostrs.formula import term_variables

    selected = getattr(model, "selected", None)
    if selected is None:
        return True
    names = selected() if callable(selected) else selected
    return any(variable in term_variables(str(name)) for name in set(map(str, names)))


def _fit_candidates(train, test, target, specification, *, exposure, mstop, contrast):
    from mboostrs._control import boost_control
    from mboostrs.gamboost import gamboost
    from mboostrs.terms import classify_columns

    y = test[target].cast(pl.Float64).to_numpy()
    columns = sorted(col for col in train.columns if col != target)
    learners = {item.name: item.term for item in classify_columns(train, response=target)}
    learners = {col: learners.get(col) or f"bols({quote_name(col)})" for col in columns}
    marked = {entry["column"] for entry in specification["variables"]}
    if exposure is None:
        candidate_sets = [tuple(sorted(marked))]
    else:
        candidate_sets = [tuple(sorted({exposure, *adjustment})) for adjustment in specification["adjustment_sets"]]
    cache = {}

    def fit_terms(formula):
        if mstop is not None or formula.endswith(" ~ 1"):  # gam needs a term
            return gamboost(formula, train, control=boost_control(mstop or 1), na_action="impute")
        from mboostrs.direct_gam import gam

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return gam(formula, train, na_action="impute")

    def fitted(selected):
        selected = tuple(sorted(selected))
        if selected not in cache:
            formula = _formula(target, selected, learners)
            note = None
            try:
                fit = fit_terms(formula)
            except ValueError as error:
                # A column constant within the levels of another (floor area
                # beside the shop) adds nothing REML can estimate.
                if mstop is not None or "reproduced entirely" not in str(error):
                    raise
                fit, note = None, str(error)
            cache[selected] = {"formula": formula, "model": fit, "note": note,
                               "held_out_crps": None if fit is None else _score(fit, test, y)}
        return cache[selected]

    fits = []
    links = []
    for candidate in candidate_sets or [tuple(sorted(marked))]:
        result = fitted(candidate)
        fit = result["model"]
        record = {"columns": list(candidate), "formula": result["formula"],
                  "held_out_crps": result["held_out_crps"]}
        if fit is None:
            record["note"] = result["note"]
        elif exposure is not None and candidate_sets:
            ref, alt = contrast or (float(train[exposure].quantile(.1)), float(train[exposure].quantile(.9)))
            low = test.with_columns(pl.lit(ref).alias(exposure))
            high = test.with_columns(pl.lit(alt).alias(exposure))
            delta = fit.predict(high, extrapolation="clip") - fit.predict(low, extrapolation="clip")
            record.update(contrast=float(np.mean(delta)), endpoints=[ref, alt])
        elif exposure is not None:
            record["contrast_note"] = "No compatible adjustment set for the stated exposure."
        fits.append(record)
        for variable in columns:
            rest = set(candidate) - {variable}
            without, with_var = fitted(rest), fitted(rest | {variable})
            link = {"variable": variable, "graph_link": variable in marked,
                    "controls": sorted(rest), "change": None,
                    "without": without["held_out_crps"], "with": with_var["held_out_crps"]}
            if with_var["model"] is None or without["model"] is None:
                link["note"] = ("not compared: a term is reproduced by the other terms: "
                                + (with_var["note"] or without["note"]))
            elif not _uses(with_var["model"], variable):
                link["note"] = (f"not compared: {variable} was never selected in {mstop} boosting "
                                "steps; raise mstop, or leave it out to fit by REML")
            else:
                link["change"] = with_var["held_out_crps"] - without["held_out_crps"]
            links.append(link)
    # A graph-independent screen, compared on the same held-out rows.
    reference = fitted(())["held_out_crps"]
    screen = {}
    for var in columns:
        alone = fitted((var,))["held_out_crps"]
        screen[var] = 0.0 if alone is None else (reference - alone) / max(
            abs(reference), np.finfo(float).eps)
    return fits, links, screen, [fit["formula"] for fit in cache.values()]


def _merge_links(folds, min_gain):
    by_variable = defaultdict(list)
    for fold in folds:
        for link in fold["links"]:
            by_variable[link["variable"]].append((fold["fold"], link))
    result = []
    for name, records in sorted(by_variable.items()):
        ids = {key for key, _ in records}
        graph = {key for key, link in records if link["graph_link"]}
        stable = {key for key in ids if all(
            row["change"] is not None and row["change"] <= -min_gain * max(abs(row["without"]), np.finfo(float).eps)
            for fold, row in records if fold == key)}
        screen = {fold["fold"] for fold in folds if fold["independent_screen"].get(name, 0) >= min_gain}
        result.append({"variable": name, "graph_folds": len(graph), "assessed_folds": len(ids),
                       "improved_folds": len(stable), "graph_proposed": 2 * len(graph) > len(ids),
                       "independent_screen": 2 * len(screen) > len(folds),
                       "supported": 2 * len(stable) > len(ids), "fold_comparisons": [x for _, x in records]})
    return result


def graph_search(data: Any, target: str, *, graph="kumo", exposure: str | None = None,
                 temporal_order=(), required_edges=(), forbidden_edges=(), folds=5,
                 seed: int = 0, mstop: int | None = None, min_gain: float = .01,
                 contrast: tuple[float, float] | None = None, orientation_budget: int = 4096,
                 graph_options: dict | None = None) -> dict:
    """Fit and test graph-based specifications on common outer folds.

    A supplied graph may be a Kumo CausalGraph or a mapping with directed
    and undirected edge lists. With ``graph="kumo"``, each training fold has
    its own discovered graph. Temporal order and required or forbidden edges
    constrain the candidate specifications. The report retains every formula,
    paired predictive scores for each link and exposure contrasts across the
    allowed adjustment sets. Models are fitted by REML (:func:`gam`), so every
    term is in the fit; ``mstop`` fits them by boosting with that many steps
    instead. A link's ``change`` is ``None``, with a ``note``, when the model
    could not test it. Predictive scores test associations. Directions
    and adjustment sets depend on the graph and its causal assumptions.
    """
    from mboostrs._rust import causal_graph_candidates
    from mboostrs.staged import _to_polars

    frame = _to_polars(data)
    if target not in frame.columns or exposure is not None and exposure not in frame.columns:
        raise ValueError("target and exposure must name columns of data")
    if not 0 <= min_gain < 1 or (mstop is not None and mstop < 1) or orientation_budget < 1:
        raise ValueError("use a relative min_gain in [0, 1), positive mstop and positive orientation budget")
    if isinstance(graph, str):
        if graph != "kumo":
            raise ValueError("graph must be 'kumo', a Kumo model, or a candidate graph")
        from onceover_kumo import KumoModel

        graph = KumoModel()
    runner = getattr(graph, "discover_causal_graph", None)
    records = []
    for k, (train_idx, test_idx) in enumerate(_splits(frame, target, folds, seed)):
        train, test = frame[train_idx.tolist()], frame[test_idx.tolist()]
        start = time.perf_counter()
        drawn = graph if runner is None else runner(
            train, target=target, temporal_order=list(temporal_order) or None,
            required_edges=list(required_edges) or None, forbidden_edges=list(forbidden_edges) or None,
            **{**(graph_options or {}), "seed": seed + k})
        graph_time = None if runner is None else time.perf_counter() - start
        directed, undirected = _parts(drawn, frame.columns)
        proposal = json.loads(causal_graph_candidates(
            frame.columns, directed, undirected, target, exposure, list(temporal_order),
            list(required_edges), list(forbidden_edges), orientation_budget))
        candidates, links, screen, formulas = _fit_candidates(
            train, test, target, proposal, exposure=exposure, mstop=mstop, contrast=contrast)
        records.append({"fold": k + 1, "training_rows": train_idx.tolist(), "assessment_rows": test_idx.tolist(),
                        "graph": proposal, "candidates": candidates, "links": links,
                        "independent_screen": screen, "fit_formulas": formulas, "graph_seconds": graph_time})
    links = _merge_links(records, min_gain)
    return {"target": target, "exposure": exposure, "metric": "CRPS",
            "min_relative_gain": min_gain, "folds": records, "links": links,
            "graph_only": [link["variable"] for link in links if link["graph_proposed"]],
            "screen_only": [link["variable"] for link in links if link["independent_screen"]],
            "supported_links": [link["variable"] for link in links if link["supported"]],
            "combined": [link["variable"] for link in links if link["graph_proposed"] or link["supported"]],
            "assumptions": "Adjustment sets condition on the proposed graph and may miss unobserved causes."}
