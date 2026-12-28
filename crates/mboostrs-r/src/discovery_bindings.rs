//! R adapters for the same discovery kernels used by the Python frontend.

use extendr_api::prelude::*;
use mboostrs_core::{ale, double_model, graph_search, preexplore, scoring, table_exploration};
use serde_json::{json, Value};

fn index(values: &[i32], offset: i32) -> Vec<usize> {
    values
        .iter()
        .map(|&v| {
            v.checked_sub(offset)
                .and_then(|j| usize::try_from(j).ok())
                .unwrap_or_else(|| throw_r_error("Invalid row or fold index"))
        })
        .collect()
}

fn matrix(values: &RMatrix<f64>) -> ndarray::Array2<f64> {
    ndarray::Array2::from_shape_fn((values.nrows(), values.ncols()), |(i, j)| values[[i, j]])
}

fn into_r(value: Value) -> Robj {
    match value {
        Value::Null => r!(NULL),
        Value::Bool(x) => r!(x),
        Value::Number(x) => r!(x.as_f64().unwrap_or(f64::NAN)),
        Value::String(x) => r!(x),
        Value::Array(xs) => List::from_values(xs.into_iter().map(into_r)).into(),
        Value::Object(xs) => {
            let (names, values): (Vec<_>, Vec<_>) =
                xs.into_iter().map(|(k, v)| (k, into_r(v))).unzip();
            List::from_names_and_values(names, values)
                .unwrap_or_else(|e| throw_r_error(e.to_string()))
                .into()
        }
    }
}

fn edges(pairs: List) -> Vec<(String, String)> {
    pairs
        .values()
        .map(|pair| {
            let columns = pair
                .as_str_vector()
                .filter(|columns| columns.len() == 2)
                .unwrap_or_else(|| throw_r_error("Graph edges must join two column names"));
            (columns[0].to_owned(), columns[1].to_owned())
        })
        .collect()
}

#[extendr]
fn r_ale_design(values: &[f64], weights: &[f64], bins: i32) -> List {
    let bins = usize::try_from(bins).unwrap_or_else(|_| throw_r_error("Invalid ALE bin count"));
    let d = ale::design(values, weights, bins).unwrap_or_else(|e| throw_r_error(e));
    list!(
        edges = d.edges,
        index = d
            .index
            .into_iter()
            .map(|i| i as i32 + 1)
            .collect::<Vec<_>>(),
        rows = d.rows.into_iter().map(|i| i as i32 + 1).collect::<Vec<_>>(),
        low = d.low,
        high = d.high
    )
}

#[extendr]
fn r_ale_integrate(
    edges: &[f64],
    groups: &[i32],
    weights: &[f64],
    low: &[f64],
    high: &[f64],
) -> List {
    let c = ale::integrate(edges, &index(groups, 1), weights, low, high)
        .unwrap_or_else(|e| throw_r_error(e));
    list!(
        local_change = c.local,
        effect = c.effect,
        counts = c.counts.into_iter().map(|n| n as i32).collect::<Vec<_>>(),
        weight_totals = c.mass
    )
}

#[extendr]
fn r_ale_shape(edges: &[f64], change: &[f64], shape: &str, low: f64, high: f64) -> List {
    let (violations, contrast) =
        ale::shape_evidence(edges, change, shape, low, high).unwrap_or_else(|e| throw_r_error(e));
    let ranges = RMatrix::new_matrix(violations.len(), 2, |i, j| {
        if j == 0 {
            violations[i].0
        } else {
            violations[i].1
        }
    });
    list!(violation_ranges = ranges, contrast = contrast)
}

#[extendr]
fn r_graph_candidates(
    nodes: Vec<String>,
    directed: List,
    undirected: List,
    target: &str,
    exposure: Option<String>,
    temporal: Vec<String>,
    required: List,
    forbidden: List,
    budget: i32,
) -> Robj {
    let budget =
        usize::try_from(budget).unwrap_or_else(|_| throw_r_error("Invalid orientation budget"));
    into_r(
        graph_search::graph_candidates(
            &nodes,
            &edges(directed),
            &edges(undirected),
            target,
            exposure.as_deref(),
            &temporal,
            &edges(required),
            &edges(forbidden),
            budget,
        )
        .unwrap_or_else(|e| throw_r_error(e)),
    )
}

#[extendr]
fn r_table_exploration(
    names: Vec<String>,
    values: RMatrix<f64>,
    categorical: &[i32],
    halves: &[i32],
    folds: &[i32],
    min_correlation: f64,
    seed: i32,
) -> Robj {
    let data = matrix(&values);
    let columns: Vec<_> = data.columns().into_iter().map(|v| v.to_vec()).collect();
    let encoded: Vec<_> = categorical.iter().map(|&x| x == 1).collect();
    let mut report = table_exploration::explore(
        &names,
        &columns,
        &encoded,
        &index(halves, 1),
        min_correlation,
    )
    .unwrap_or_else(|e| throw_r_error(e));
    let levels: Vec<_> = categorical.iter().map(|&x| usize::from(x == 1)).collect();
    let scores = preexplore::table_predictability(&data, &levels, &index(folds, 1), seed as u64)
        .unwrap_or_else(|e| throw_r_error(e.to_string()));
    report["predictability"] = Value::Array(names.iter().zip(scores).zip(encoded).map(|((name, fit), cat)| {
        let metric = if cat { "classification_error" } else { "rmse" };
        match fit {
            Some((n, error, skill)) => json!({"column":name,"held_out_rows":n,"error":error,
                                              "skill":skill,"metric":metric}),
            None => json!({"column":name,"held_out_rows":0,"error":null,"skill":null,"metric":metric}),
        }
    }).collect());
    into_r(report)
}

#[extendr]
fn r_graph_crps(y: &[f64], mu: &[f64], scale: &[f64]) -> Vec<f64> {
    scoring::crps_normal(y, mu, scale).unwrap_or_else(|e| throw_r_error(e.to_string()))
}

#[extendr]
fn r_double_spread_target(family: &str, observed: &[f64], mean: &[f64]) -> Vec<f64> {
    double_model::spread_target(family, observed, mean).unwrap_or_else(|e| throw_r_error(e))
}

#[extendr]
fn r_double_mean_weights(prior: &[f64], spread: &[f64]) -> Vec<f64> {
    double_model::mean_weights(prior, spread).unwrap_or_else(|e| throw_r_error(e))
}

#[extendr]
fn r_declaration_restriction_cost(
    restricted: &[f64],
    unrestricted: &[f64],
    relative_cutoff: f64,
) -> List {
    let (mean, se, verdict) = ale::restriction_cost(restricted, unrestricted, relative_cutoff)
        .unwrap_or_else(|e| throw_r_error(e));
    list!(mean = mean, se = se, verdict = verdict)
}

/// The scan of a residual for structure, shared with Python's `scan_residuals`.
/// Level and group codes start at zero.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_residual_scan(
    residual: &[f64],
    x: RMatrix<f64>,
    levels: &[i32],
    lagged: &[i32],
    time_column: i32,
    group: &[i32],
    groups: i32,
    time: &[f64],
    max_lag: i32,
    max_event_lag: i32,
    threshold: f64,
    max_findings: i32,
    seed: i32,
    relative: bool,
) -> Robj {
    use mboostrs_core::residual_scan::{residual_scan, ScanColumn, ScanOptions};
    let columns: Vec<ScanColumn> = (0..x.ncols())
        .map(|j| ScanColumn {
            values: (0..x.nrows())
                .map(|i| {
                    let v = x[[i, j]];
                    if v.is_finite() {
                        v
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
            levels: levels[j] as usize,
            lag: lagged[j] != 0,
            is_time: time_column == j as i32,
        })
        .collect();
    let codes: Vec<u32> = group.iter().map(|&g| g as u32).collect();
    let steps: Vec<i64> = time.iter().map(|&t| t as i64).collect();
    let options = ScanOptions {
        max_lag: max_lag as usize,
        max_event_lag: max_event_lag as usize,
        threshold,
        max_findings: max_findings as usize,
        seed: seed as u64,
        relative,
    };
    let found = residual_scan(
        residual,
        &columns,
        (!codes.is_empty()).then_some((codes.as_slice(), groups as usize)),
        (!steps.is_empty()).then_some(steps.as_slice()),
        &options,
    )
    .unwrap_or_else(|e| throw_r_error(e.to_string()));
    into_r(found)
}

extendr_module! {
    mod discovery_bindings;
    fn r_residual_scan;
    fn r_ale_design;
    fn r_ale_integrate;
    fn r_ale_shape;
    fn r_graph_candidates;
    fn r_table_exploration;
    fn r_graph_crps;
    fn r_double_spread_target;
    fn r_double_mean_weights;
    fn r_declaration_restriction_cost;
}
