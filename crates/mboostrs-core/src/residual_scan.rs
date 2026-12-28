//! What the residuals of a fitted model still follow.
//!
//! [`residual_scan`] tests a fixed list of candidate structures on a residual:
//! single columns, pairs of columns, earlier values of a column within a
//! group, slopes and levels that differ between groups, slopes that depend on
//! two factors at once, and level shifts in single groups, lasting or for a
//! limited time. Each candidate is a small regression of the
//! residual, fitted on part of the rows and scored on the rest. Its *gain* is
//! the mean squared error it removes there, per row, against the simpler model
//! it extends (for a pair, the additive model of the two columns).
//!
//! The scan is sequential. The candidate with the largest gain among those
//! above the threshold is taken, its fitted values are subtracted from the
//! residual, and all candidates are tested again. A candidate that only stood
//! in for the one taken (floor area for the location of a shop, say) loses its
//! gain in the next round and is listed as a stand-in of that finding.
//!
//! Held-out rows come in blocks: contiguous stretches of time when a time
//! index is given, random sets of rows otherwise. A column that is constant
//! within groups is scored on held-out groups, because rows of one group
//! repeat a single observation of it. A pair of a group-constant and a
//! time-varying column is scored both ways and the weaker result is used.
//! Standard errors are taken over blocks.

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;

use crate::MboostrsError;

const FOLDS: usize = 5;
const MAIN_BINS: usize = 16;
const PAIR_BINS: usize = 6;
const MAX_PAIR_LEVELS: usize = 12;
/// Groups needed before a group-constant column can be scored on groups.
const MIN_GROUPS: usize = 15;
/// Standard errors one group's shift must reach to be considered. The scan's
/// threshold applies to each date after its search.
const GROUP_MARGIN: f64 = 3.0;
/// The same for one group's temporary shift, whose start and end are both
/// chosen.
const EPISODE_MARGIN: f64 = 4.0;
/// Starts and ends tried for a temporary shift before the best is refined.
const EPISODE_GRID: usize = 240;
/// Slopes by two factors are offered up to this many combinations of columns.
const MAX_TRIPLES: usize = 3000;
/// Share of rows at the most common value from which a column marks events.
const EVENT_SHARE: f64 = 0.75;
/// A simpler form is reported when it keeps this share of the best form's gain.
const SIMPLER: f64 = 0.95;

/// One column offered to the scan.
#[derive(Clone, Debug)]
pub struct ScanColumn {
    /// One value per row, or the level code; NaN when missing.
    pub values: Vec<f64>,
    /// Number of level codes, or 0 for a numeric column.
    pub levels: usize,
    /// Whether earlier values of the column are tested.
    pub lag: bool,
    /// Whether the column is the time index itself. Its slopes by group are not
    /// offered: a group that moves is described by the shift candidate.
    pub is_time: bool,
}

/// Options of [`residual_scan`].
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// Largest number of steps back.
    pub max_lag: usize,
    /// Largest number of steps back for a column that marks events: one that
    /// holds a single value in three quarters of the rows or more.
    pub max_event_lag: usize,
    /// Gains below this many standard errors are not reported.
    pub threshold: f64,
    /// Largest number of findings.
    pub max_findings: usize,
    /// Seed of the held-out blocks of rows and groups.
    pub seed: u64,
    /// Whether the residual is `y / mu - 1` of a positive outcome. The size of
    /// such a residual is skewed, so the spread is then measured on gamma
    /// deviance residuals.
    pub relative: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Candidate {
    Column(usize),
    Pair(usize, usize),
    Lag(usize, usize),
    Recent(usize, usize),
    Slope(usize),
    Level,
    Shift,
    Episode,
    /// A numeric column's slope by the combinations of two factors.
    Triple(usize, usize, usize),
}

struct Binned {
    code: Vec<u32>,
    count: usize,
    /// Mean of the standardized column in each bin.
    score: Vec<f64>,
}

/// Rows in held-out blocks; block `b` is held out in fold `b % FOLDS`.
struct Blocks {
    of: Vec<u32>,
    count: usize,
}

/// Counts and residual sums by block and cell.
struct Cells {
    blocks: usize,
    cells: usize,
    n: Vec<f64>,
    s: Vec<f64>,
}

impl Cells {
    fn new(blocks: &Blocks, code: &[u32], cells: usize, r: &[f64]) -> Self {
        let mut n = vec![0.0; blocks.count * cells];
        let mut s = vec![0.0; blocks.count * cells];
        for i in 0..r.len() {
            let at = blocks.of[i] as usize * cells + code[i] as usize;
            n[at] += 1.0;
            s[at] += r[i];
        }
        Cells {
            blocks: blocks.count,
            cells,
            n,
            s,
        }
    }

    /// Totals over the blocks outside `held` (all blocks for `None`).
    fn totals(&self, held: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let (mut n, mut s) = (vec![0.0; self.cells], vec![0.0; self.cells]);
        for b in 0..self.blocks {
            if held == Some(b % FOLDS) {
                continue;
            }
            for c in 0..self.cells {
                n[c] += self.n[b * self.cells + c];
                s[c] += self.s[b * self.cells + c];
            }
        }
        (n, s)
    }

    /// Fall in squared error from `base` to `fit` in every block of a fold.
    fn falls(&self, fold: usize, base: &[f64], fit: &[f64], out: &mut [f64]) {
        for b in (fold..self.blocks).step_by(FOLDS) {
            out[b] = (0..self.cells)
                .map(|c| {
                    let (n, s) = (self.n[b * self.cells + c], self.s[b * self.cells + c]);
                    n * (base[c] * base[c] - fit[c] * fit[c]) + 2.0 * s * (fit[c] - base[c])
                })
                .sum();
        }
    }
}

#[derive(Clone, Copy)]
enum Base {
    Zero,
    /// Cells are `rows x columns`; the base is one mean per row.
    Rows(usize),
    /// Cells are `rows x columns`; the base is additive in both.
    Additive(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Line,
    Step,
    /// A line and a step at the same time.
    Break,
    Curve,
    Product,
    Surface,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Form::Line => "line",
            Form::Step => "step",
            Form::Break => "line and step",
            Form::Curve => "curve",
            Form::Product => "product",
            Form::Surface => "surface",
        }
    }
}

#[derive(Clone)]
struct Scored {
    gain: f64,
    se: f64,
    /// Blocks behind the standard error, less one.
    df: f64,
    /// Gains up to this size are rounding error.
    floor: f64,
    form: Option<Form>,
    fitted: Vec<f64>,
    detail: Value,
    /// The ratio after a search over dates and groups, or over combinations of
    /// columns, where there was one.
    searched: Option<f64>,
}

impl Scored {
    fn none(n: usize) -> Self {
        Scored {
            gain: 0.0,
            se: 0.0,
            df: 1.0,
            floor: 0.0,
            form: None,
            fitted: vec![0.0; n],
            detail: Value::Null,
            searched: None,
        }
    }
    /// The gain in standard errors, on the scale of a normal variable. The
    /// standard error comes from few blocks, so the ratio follows a t
    /// distribution; Wallace's (1959) approximation maps it to the normal
    /// value of the same tail probability.
    fn z(&self) -> f64 {
        if self.gain <= self.floor || self.se <= 0.0 {
            return 0.0;
        }
        self.searched
            .unwrap_or_else(|| wallace(self.gain / self.se, self.df))
    }

    fn passes(&self, threshold: f64) -> bool {
        self.z() >= threshold - self.searched.map_or(0.0, |_| SEARCHED)
    }
}

/// How much less a shift's `z` must reach than the threshold: it already allows
/// for every date and group tried, and the others' `z` allows for no search.
const SEARCHED: f64 = 1.0;

/// Normal value with the tail probability of a t ratio.
fn wallace(t: f64, df: f64) -> f64 {
    (df * (t * t / df).ln_1p()).sqrt()
}

/// Normal value left of a shift's `z` after the search that produced it.
///
/// The date is the best of all dates with at least [`EDGE`] rows of the
/// `rows` on either side. The tail of such a maximum of squared ratios `x` is
/// `sqrt(x / 2) exp(-x / 2) / gamma(1 / 2) * ((1 - 1 / x) log(l) + 2 / x)`
/// with `l` the odds ratio of the first and last date (DeLong 1981; Estrella
/// 2003). The probability is multiplied by the number of ways to choose the
/// `chosen` groups that move among `groups`.
fn after_search(z: f64, rows: usize, chosen: usize, groups: usize) -> f64 {
    let x = z * z;
    if x <= 2.0 || rows <= 2 * EDGE {
        return 0.0;
    }
    let odds = 2.0 * ((rows - EDGE) as f64 / EDGE as f64).ln();
    let sets: f64 = (0..chosen)
        .map(|k| ((groups - k) as f64 / (k + 1) as f64).ln())
        .sum();
    let log_p = 0.5 * (x / 2.0).ln() - x / 2.0 - 0.5 * std::f64::consts::PI.ln()
        + ((1.0 - 1.0 / x) * odds + 2.0 / x).ln()
        + sets;
    normal_with_tail(log_p, z)
}

/// The value at most `z` whose upper normal tail has log probability `log_p`.
fn normal_with_tail(log_p: f64, z: f64) -> f64 {
    let (mut low, mut high) = (0.0f64, z.clamp(0.0, 37.0));
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if (0.5 * libm::erfc(middle / std::f64::consts::SQRT_2)).ln() > log_p {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// Normal value left of the best `z` among `tries` candidates.
fn after_tries(z: f64, tries: usize) -> f64 {
    let log_p = (0.5 * libm::erfc(z.min(37.0) / std::f64::consts::SQRT_2)).ln();
    normal_with_tail(log_p + (tries.max(1) as f64).ln(), z)
}

/// [`after_search`] for a temporary shift, whose start and end are the best of
/// all with at least [`EDGE`] rows inside, before and after, and at most half
/// of the rows inside. The tail of the maximum over intervals is Siegmund's
/// (1988) `b^3 phi(b) / 2` times the integral over the share `t` of rows inside
/// of `nu(b / sqrt(m t (1 - t)))^2 (1 - t) / (t (1 - t))^2`, with
/// `nu(x) = exp(-0.583 x)` for the discreteness of the steps.
fn after_interval_search(z: f64, rows: usize, chosen: usize, groups: usize) -> f64 {
    if z <= 2.0 || rows <= 4 * EDGE {
        return 0.0;
    }
    let (m, edge) = (rows as f64, EDGE as f64 / rows as f64);
    let steps = 200;
    let width = (0.5 - edge) / steps as f64;
    let integral: f64 = (0..steps)
        .map(|k| {
            let t = edge + (k as f64 + 0.5) * width;
            let inside = t * (1.0 - t);
            let nu = (-0.583 * z / (m * inside).sqrt()).exp();
            nu * nu * (1.0 - t - 2.0 * edge).max(0.0) / (inside * inside) * width
        })
        .sum();
    let sets: f64 = (0..chosen)
        .map(|k| ((groups - k) as f64 / (k + 1) as f64).ln())
        .sum();
    let log_p = 3.0 * z.ln() - z * z / 2.0 - 0.5 * std::f64::consts::TAU.ln()
        + (0.5 * integral).max(1e-300).ln()
        + sets;
    normal_with_tail(log_p, z)
}

/// Mean and standard error, per row, of block totals.
fn gain_se(falls: &[f64], n: usize) -> (f64, f64) {
    let b = falls.len() as f64;
    let mean = falls.iter().sum::<f64>() / b;
    let var = falls.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (b - 1.0).max(1.0);
    (mean * b / n as f64, (var * b).sqrt() / n as f64)
}

/// Bins of a column: its values when there are few, otherwise quantile bins,
/// with a value held by a fifth of the rows or more in a bin of its own.
/// Missing values form the last bin.
fn bin_column(column: &ScanColumn, max_bins: usize) -> Binned {
    let x = &column.values;
    let missing = x.iter().any(|v| !v.is_finite());
    let mut sorted: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut distinct: Vec<(f64, usize)> = Vec::new();
    for &v in &sorted {
        match distinct.last_mut() {
            Some(last) if last.0 == v => last.1 += 1,
            _ => distinct.push((v, 1)),
        }
    }
    let uppers: Vec<f64> = if distinct.len() <= max_bins || column.levels > 0 {
        distinct.iter().map(|d| d.0).collect()
    } else {
        let mut uppers = vec![distinct[distinct.len() - 1].0];
        let mut rest = sorted.len();
        let heavy: Vec<usize> = (0..distinct.len())
            .filter(|&i| distinct[i].1 * 5 >= sorted.len())
            .collect();
        for &i in &heavy {
            uppers.push(distinct[i].0);
            if i > 0 {
                uppers.push(distinct[i - 1].0);
            }
            rest -= distinct[i].1;
        }
        let bins = (max_bins - heavy.len().min(max_bins - 2)).max(2);
        let (mut seen, mut next) = (0usize, 1usize);
        for (i, &(v, count)) in distinct.iter().enumerate() {
            if heavy.contains(&i) {
                continue;
            }
            seen += count;
            while next < bins && seen * bins >= next * rest {
                uppers.push(v);
                next += 1;
            }
        }
        uppers.sort_unstable_by(f64::total_cmp);
        uppers.dedup();
        uppers
    };
    let present = uppers.len();
    let count = (present + usize::from(missing)).max(1);
    let code: Vec<u32> = x
        .iter()
        .map(|v| {
            if v.is_finite() {
                uppers.partition_point(|u| u < v) as u32
            } else {
                present as u32
            }
        })
        .collect();
    let m = sorted.len().max(1) as f64;
    let mean = sorted.iter().sum::<f64>() / m;
    let sd = (sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m).sqrt();
    let (mut total, mut size) = (vec![0.0; count], vec![0.0; count]);
    for (v, &c) in x.iter().zip(&code) {
        if v.is_finite() && sd > 0.0 {
            total[c as usize] += (v - mean) / sd;
        }
        size[c as usize] += 1.0;
    }
    let score = total
        .iter()
        .zip(&size)
        .map(|(t, s): (&f64, &f64)| t / s.max(1.0))
        .collect();
    Binned { code, count, score }
}

/// Fitted base values of every cell from cell totals.
fn fit_base(base: Base, n: &[f64], s: &[f64]) -> Vec<f64> {
    match base {
        Base::Zero => vec![0.0; n.len()],
        Base::Rows(width) => {
            let mut out = vec![0.0; n.len()];
            for row in 0..n.len() / width {
                let span = row * width..(row + 1) * width;
                let total: f64 = n[span.clone()].iter().sum();
                let mean = s[span.clone()].iter().sum::<f64>() / total.max(1.0);
                out[span].fill(mean);
            }
            out
        }
        Base::Additive(width) => {
            let rows = n.len() / width;
            let (mut a, mut b) = (vec![0.0; rows], vec![0.0; width]);
            for _ in 0..25 {
                for i in 0..rows {
                    let (mut top, mut low) = (0.0, 0.0);
                    for j in 0..width {
                        top += s[i * width + j] - n[i * width + j] * b[j];
                        low += n[i * width + j];
                    }
                    a[i] = if low > 0.0 { top / low } else { 0.0 };
                }
                for j in 0..width {
                    let (mut top, mut low) = (0.0, 0.0);
                    for i in 0..rows {
                        top += s[i * width + j] - n[i * width + j] * a[i];
                        low += n[i * width + j];
                    }
                    b[j] = if low > 0.0 { top / low } else { 0.0 };
                }
            }
            (0..n.len()).map(|c| a[c / width] + b[c % width]).collect()
        }
    }
}

/// Cell means of what `base` leaves, shrunk by the between-cell variance that
/// exceeds what noise of variance `noise` produces.
fn shrunk_cells(base: &[f64], n: &[f64], s: &[f64], noise: f64, df: f64) -> Vec<f64> {
    let total: f64 = n.iter().sum();
    let spread: f64 = (0..n.len())
        .filter(|&c| n[c] > 0.0)
        .map(|c| (s[c] - n[c] * base[c]).powi(2) / n[c])
        .sum();
    let between = (spread - df * noise).max(0.0) / total.max(1.0);
    (0..n.len())
        .map(|c| {
            if n[c] == 0.0 || between == 0.0 {
                return base[c];
            }
            let mean = s[c] / n[c] - base[c];
            base[c] + mean * between / (between + noise / n[c])
        })
        .collect()
}

/// `base + b * direction` with the least-squares `b`.
fn along(base: &[f64], direction: &[f64], n: &[f64], s: &[f64]) -> Vec<f64> {
    let (mut top, mut low) = (0.0, 0.0);
    for c in 0..n.len() {
        top += direction[c] * (s[c] - n[c] * base[c]);
        low += n[c] * direction[c] * direction[c];
    }
    let b = if low > 0.0 { top / low } else { 0.0 };
    (0..n.len()).map(|c| base[c] + b * direction[c]).collect()
}

/// Best split of ordered cells into two means.
fn step_cells(order: &[usize], n: &[f64], s: &[f64]) -> Vec<f64> {
    let (total_n, total_s): (f64, f64) = (n.iter().sum(), s.iter().sum());
    let (mut left_n, mut left_s) = (0.0, 0.0);
    let mut best = (0.0, 0usize, 0.0, 0.0);
    for (k, &c) in order.iter().enumerate().take(order.len().saturating_sub(1)) {
        left_n += n[c];
        left_s += s[c];
        let right_n = total_n - left_n;
        if left_n < 5.0 || right_n < 5.0 {
            continue;
        }
        let value = left_s * left_s / left_n + (total_s - left_s).powi(2) / right_n;
        if value > best.0 {
            best = (value, k + 1, left_s / left_n, (total_s - left_s) / right_n);
        }
    }
    let mut out = vec![0.0; n.len()];
    if best.1 > 0 {
        for (k, &c) in order.iter().enumerate() {
            out[c] = if k < best.1 { best.2 } else { best.3 };
        }
    }
    out
}

/// Best line plus one step over ordered cells.
fn break_cells(order: &[usize], score: &[f64], n: &[f64], s: &[f64]) -> Vec<f64> {
    let total: f64 = n.iter().sum::<f64>().max(1.0);
    let mean = |v: &dyn Fn(usize) -> f64| (0..n.len()).map(|c| n[c] * v(c)).sum::<f64>() / total;
    let (mx, my) = (mean(&|c| score[c]), s.iter().sum::<f64>() / total);
    let sxx: f64 = (0..n.len()).map(|c| n[c] * (score[c] - mx).powi(2)).sum();
    let sxy: f64 = (0..n.len())
        .map(|c| (score[c] - mx) * (s[c] - n[c] * my))
        .sum();
    let mut best = (if sxx > 0.0 { sxy * sxy / sxx } else { 0.0 }, 0usize, 0.0);
    let (mut above_n, mut above_x, mut above_s) = (total, total * mx, my * total);
    for k in 1..order.len() {
        let c = order[k - 1];
        above_n -= n[c];
        above_x -= n[c] * score[c];
        above_s -= s[c];
        if above_n < 5.0 || total - above_n < 5.0 {
            continue;
        }
        let share = above_n / total;
        let szz = above_n * (1.0 - share);
        let sxz = above_x - mx * above_n;
        let szy = above_s - my * above_n;
        let det = sxx * szz - sxz * sxz;
        if det <= 1e-9 * sxx * szz {
            continue;
        }
        let line = (szz * sxy - sxz * szy) / det;
        let step = (sxx * szy - sxz * sxy) / det;
        let value = line * sxy + step * szy;
        if value > best.0 {
            best = (value, k, step);
        }
    }
    let mut z = vec![0.0; n.len()];
    for &c in &order[best.1..] {
        z[c] = if best.1 > 0 { best.2 } else { 0.0 };
    }
    let (mz, mut top) = (mean(&|c| z[c]), 0.0);
    for c in 0..n.len() {
        top += (score[c] - mx) * (s[c] - n[c] * (my + z[c] - mz));
    }
    let slope = if sxx > 0.0 { top / sxx } else { 0.0 };
    (0..n.len())
        .map(|c| my + slope * (score[c] - mx) + z[c] - mz)
        .collect()
}

struct CellModel<'a> {
    base: Base,
    forms: &'a [Form],
    /// Direction of the line or product form, by cell.
    direction: Vec<f64>,
    /// Cells in the order of the column, for the step form.
    order: Vec<usize>,
}

impl CellModel<'_> {
    fn fit(&self, form: Form, base: &[f64], n: &[f64], s: &[f64], noise: f64) -> Vec<f64> {
        match form {
            Form::Line | Form::Product => {
                // The direction less what the base can express, so that the
                // coefficient is the partial one.
                let weighted: Vec<f64> = (0..n.len()).map(|c| n[c] * self.direction[c]).collect();
                let inside = match self.base {
                    Base::Zero => {
                        let mean = weighted.iter().sum::<f64>() / n.iter().sum::<f64>().max(1.0);
                        vec![mean; n.len()]
                    }
                    other => fit_base(other, n, &weighted),
                };
                let direction: Vec<f64> = (0..n.len())
                    .map(|c| self.direction[c] - inside[c])
                    .collect();
                along(base, &direction, n, s)
            }
            Form::Step => step_cells(&self.order, n, s),
            Form::Break => break_cells(&self.order, &self.direction, n, s),
            Form::Curve | Form::Surface => {
                let filled = n.iter().filter(|&&v| v > 0.0).count() as f64;
                let used = match self.base {
                    Base::Zero => 1.0,
                    Base::Rows(width) => (n.len() / width) as f64,
                    Base::Additive(width) => (n.len() / width + width) as f64 - 1.0,
                };
                shrunk_cells(base, n, s, noise, (filled - used).max(1.0))
            }
        }
    }

    /// Held-out gain of every form; the simplest one close to the best.
    fn score(&self, cells: &Cells, noise: f64, rows: usize) -> Option<(Form, f64, f64)> {
        let mut falls = vec![vec![0.0; cells.blocks]; self.forms.len()];
        for fold in 0..FOLDS {
            let (n, s) = cells.totals(Some(fold));
            let base = fit_base(self.base, &n, &s);
            for (form, out) in self.forms.iter().zip(falls.iter_mut()) {
                let fit = self.fit(*form, &base, &n, &s, noise);
                cells.falls(fold, &base, &fit, out);
            }
        }
        let scored: Vec<(Form, f64, f64)> = self
            .forms
            .iter()
            .zip(&falls)
            .map(|(form, f)| {
                let (gain, se) = gain_se(f, rows);
                (*form, gain, se)
            })
            .collect();
        let best = scored.iter().map(|v| v.1).fold(0.0, f64::max);
        if best <= 0.0 {
            return None;
        }
        scored.into_iter().find(|v| v.1 >= SIMPLER * best)
    }
}

impl CellModel<'_> {
    /// Slope of the held-out residual on what the last form predicts beyond the
    /// base there, over its standard error from the blocks. Unlike the gain over
    /// its standard error, it does not fall when a few blocks hold most of the
    /// information, such as the warm weeks for a slope in temperature.
    fn held_out_ratio(&self, cells: &Cells, noise: f64) -> f64 {
        let form = self.forms[self.forms.len() - 1];
        let mut parts = vec![(0.0, 0.0); cells.blocks];
        for fold in 0..FOLDS {
            let (n, s) = cells.totals(Some(fold));
            let base = fit_base(self.base, &n, &s);
            let fit = self.fit(form, &base, &n, &s, noise);
            for b in (fold..cells.blocks).step_by(FOLDS) {
                for c in 0..cells.cells {
                    let at = b * cells.cells + c;
                    let more = fit[c] - base[c];
                    parts[b].0 += more * (cells.s[at] - cells.n[at] * base[c]);
                    parts[b].1 += more * more * cells.n[at];
                }
            }
        }
        let (top, low) = parts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
        if low <= 0.0 {
            return 0.0;
        }
        let slope = top / low;
        let left: f64 = parts.iter().map(|p| (p.0 - slope * p.1).powi(2)).sum();
        let blocks = cells.blocks as f64;
        top / (left * blocks / (blocks - 1.0)).max(1e-300).sqrt()
    }
}

/// Edge and size of the step in a fitted line-and-step.
fn break_edge(x: &[f64], bins: &Binned, scored: &Scored) -> Option<(f64, f64, f64)> {
    let mut fit = vec![0.0; bins.count];
    let (mut low, mut high) = (
        vec![f64::INFINITY; bins.count],
        vec![f64::NEG_INFINITY; bins.count],
    );
    for (i, &c) in bins.code.iter().enumerate() {
        let c = c as usize;
        fit[c] = scored.fitted[i];
        if x[i].is_finite() {
            low[c] = low[c].min(x[i]);
            high[c] = high[c].max(x[i]);
        }
    }
    let used: Vec<usize> = (0..bins.count).filter(|&c| low[c].is_finite()).collect();
    let slopes: Vec<(f64, f64)> = used
        .windows(2)
        .map(|w| (fit[w[1]] - fit[w[0]], bins.score[w[1]] - bins.score[w[0]]))
        .collect();
    let mut rates: Vec<f64> = slopes.iter().map(|(d, w)| d / w).collect();
    if rates.is_empty() {
        return None;
    }
    let rate = median(&mut rates);
    let excess = |k: usize| slopes[k].0 - rate * slopes[k].1;
    let k = (0..slopes.len()).max_by(|&a, &b| excess(a).abs().total_cmp(&excess(b).abs()))?;
    Some((high[used[k]], low[used[k + 1]], excess(k)))
}

struct Panel {
    group: Vec<u32>,
    groups: usize,
    time: Vec<i64>,
    /// Row of each `(group, time)`.
    at: HashMap<(u32, i64), u32>,
}

struct Scan<'a> {
    columns: &'a [ScanColumn],
    group: Option<(&'a [u32], usize)>,
    time: Option<&'a [i64]>,
    panel: Option<Panel>,
    rows: Blocks,
    by_group: Option<Blocks>,
    main: Vec<Binned>,
    pair: Vec<Binned>,
    group_constant: Vec<bool>,
    /// Steps back tested for each column.
    lags: Vec<usize>,
    /// Number of slopes by two factors tested.
    tries: usize,
    threshold: f64,
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    order
}

impl Scan<'_> {
    /// Columns that split the rows into a few classes.
    fn factors(&self) -> Vec<usize> {
        (0..self.columns.len())
            .filter(|&c| {
                let levels = self.columns[c].levels;
                !self.columns[c].is_time
                    && if levels > 0 {
                        (2..=MAX_PAIR_LEVELS).contains(&self.pair[c].count)
                    } else {
                        self.main[c].count == 2
                    }
            })
            .collect()
    }

    /// Every numeric column with every pair of factors.
    fn triples(&self) -> Vec<Candidate> {
        let factors = self.factors();
        let mut out = Vec::new();
        for x in (0..self.columns.len()).filter(|&c| {
            self.columns[c].levels == 0 && !self.columns[c].is_time && self.main[c].count > 2
        }) {
            for (k, &a) in factors.iter().enumerate() {
                out.extend(factors[k + 1..].iter().map(|&b| Candidate::Triple(x, a, b)));
            }
        }
        out
    }

    fn candidates(&self) -> Vec<Candidate> {
        let p = self.columns.len();
        let mut out: Vec<Candidate> = (0..p).map(Candidate::Column).collect();
        let usable = |c: usize| {
            self.main[c].count > 1
                && (self.columns[c].levels == 0 || self.pair[c].count <= MAX_PAIR_LEVELS)
        };
        for a in 0..p {
            for b in a + 1..p {
                if usable(a) && usable(b) {
                    out.push(Candidate::Pair(a, b));
                }
            }
        }
        if self.group.is_some() {
            out.push(Candidate::Level);
            out.extend(
                (0..p)
                    .filter(|&c| {
                        self.columns[c].levels == 0
                            && !self.group_constant[c]
                            && !self.columns[c].is_time
                    })
                    .map(Candidate::Slope),
            );
        }
        if self.panel.is_some() {
            for c in (0..p).filter(|&c| self.columns[c].lag && !self.group_constant[c]) {
                out.extend((1..=self.lags[c]).map(|k| Candidate::Lag(c, k)));
                out.extend(
                    [3, 7]
                        .into_iter()
                        .filter(|&w| w <= self.lags[c])
                        .map(|w| Candidate::Recent(c, w)),
                );
            }
            out.push(Candidate::Shift);
            out.push(Candidate::Episode);
        }
        let triples = self.triples();
        if triples.len() <= MAX_TRIPLES {
            out.extend(triples);
        }
        out
    }

    /// The column `lag` steps earlier in the same group (later for a negative
    /// lag), missing where the panel has no such row.
    fn lagged(&self, c: usize, lag: i64) -> Vec<f64> {
        let panel = self.panel.as_ref().expect("lags need a panel");
        (0..panel.time.len())
            .map(|i| {
                panel
                    .at
                    .get(&(panel.group[i], panel.time[i] - lag))
                    .map_or(f64::NAN, |&j| self.columns[c].values[j as usize])
            })
            .collect()
    }

    /// The largest (for a column that rests on one value) or mean value over
    /// the `width` steps before the row.
    fn recent(&self, c: usize, width: usize) -> Vec<f64> {
        let largest = rests(&self.columns[c].values);
        let parts: Vec<Vec<f64>> = (1..=width as i64).map(|k| self.lagged(c, k)).collect();
        (0..self.columns[c].values.len())
            .map(|i| {
                let v = parts.iter().map(|p| p[i]);
                if largest {
                    v.fold(f64::NEG_INFINITY, |a, b| {
                        if a.is_nan() || b.is_nan() {
                            f64::NAN
                        } else {
                            a.max(b)
                        }
                    })
                } else {
                    v.sum::<f64>() / width as f64
                }
            })
            .collect()
    }

    fn cells(
        &self,
        blocks: &Blocks,
        code: &[u32],
        count: usize,
        model: &CellModel,
        r: &[f64],
        noise: f64,
    ) -> Scored {
        let cells = Cells::new(blocks, code, count, r);
        let Some((form, gain, se)) = model.score(&cells, noise, r.len()) else {
            return Scored::none(r.len());
        };
        let (n, s) = cells.totals(None);
        let base = fit_base(model.base, &n, &s);
        let fit = model.fit(form, &base, &n, &s, noise);
        Scored {
            gain,
            se,
            df: blocks.count as f64 - 1.0,
            floor: 1e-9 * noise,
            form: Some(form),
            fitted: code.iter().map(|&c| fit[c as usize]).collect(),
            detail: json!({ "cells": fit, "rows": n }),
            searched: None,
        }
    }

    fn column(&self, c: usize, r: &[f64], noise: f64) -> Scored {
        let bins = &self.main[c];
        if bins.count < 2 {
            return Scored::none(r.len());
        }
        let blocks = if self.group_constant[c] {
            match &self.by_group {
                Some(b) => b,
                None => return Scored::none(r.len()),
            }
        } else {
            &self.rows
        };
        let numeric = self.columns[c].levels == 0;
        let forms: &[Form] = if numeric && bins.count > 2 {
            &[Form::Line, Form::Step, Form::Break, Form::Curve]
        } else {
            &[Form::Curve]
        };
        let model = CellModel {
            base: Base::Zero,
            forms,
            direction: bins.score.clone(),
            order: (0..bins.count).collect(),
        };
        let mut out = self.cells(blocks, &bins.code, bins.count, &model, r, noise);
        if out.form == Some(Form::Step) {
            if let Some((below, above, effect)) = exact_step(&self.columns[c].values, r) {
                out.detail = json!({ "below": below, "from": above, "effect": effect });
            }
        }
        if out.form == Some(Form::Break) {
            // The step is the largest rise between neighbouring bins over the
            // line; its edge is the first value of the upper bin.
            if let Some((below, above, effect)) = break_edge(&self.columns[c].values, bins, &out) {
                out.detail = json!({ "below": below, "from": above, "effect": effect });
            }
        }
        out
    }

    fn pair_blocks(&self, a: usize, b: usize) -> Vec<&Blocks> {
        match (self.group_constant[a], self.group_constant[b]) {
            (false, false) => vec![&self.rows],
            (true, true) => self.by_group.iter().collect(),
            _ => std::iter::once(&self.rows)
                .chain(self.by_group.iter())
                .collect(),
        }
    }

    fn two_way(
        &self,
        left: &Binned,
        right: &Binned,
        blocks: &[&Blocks],
        base: Base,
        r: &[f64],
        noise: f64,
    ) -> Scored {
        let width = right.count;
        let code: Vec<u32> = left
            .code
            .iter()
            .zip(&right.code)
            .map(|(&a, &b)| a * width as u32 + b)
            .collect();
        let direction = (0..left.count * width)
            .map(|c| left.score[c / width] * right.score[c % width])
            .collect();
        let model = CellModel {
            base,
            forms: match base {
                Base::Additive(_) => &[Form::Product, Form::Surface],
                _ => &[Form::Surface],
            },
            direction,
            order: Vec::new(),
        };
        blocks
            .iter()
            .map(|b| self.cells(b, &code, left.count * width, &model, r, noise))
            .min_by(|a, b| a.z().total_cmp(&b.z()))
            .unwrap_or_else(|| Scored::none(r.len()))
    }

    fn earlier(&self, c: usize, values: Vec<f64>, r: &[f64], noise: f64) -> Scored {
        let past = bin_column(
            &ScanColumn {
                values,
                levels: self.columns[c].levels,
                lag: false,
                is_time: false,
            },
            PAIR_BINS,
        );
        let width = past.count;
        self.two_way(
            &self.pair[c],
            &past,
            &[&self.rows],
            Base::Rows(width),
            r,
            noise,
        )
    }

    fn level(&self, r: &[f64], noise: f64) -> Scored {
        let (group, groups) = self.group.expect("levels need groups");
        let model = CellModel {
            base: Base::Zero,
            forms: &[Form::Curve],
            direction: Vec::new(),
            order: Vec::new(),
        };
        self.cells(&self.rows, group, groups, &model, r, noise)
    }

    /// Slopes of a column that differ between groups, against one slope.
    fn slope(&self, c: usize, r: &[f64], noise: f64) -> Scored {
        let (group, groups) = self.group.expect("slopes need groups");
        let n = r.len();
        let x = centred(&self.columns[c].values, group, groups);
        let y = centred(r, group, groups);
        let sd = (x.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        if sd <= 0.0 {
            return Scored::none(n);
        }
        let blocks = &self.rows;
        let (mut xx, mut xy) = (
            vec![0.0; blocks.count * groups],
            vec![0.0; blocks.count * groups],
        );
        for i in 0..n {
            let at = blocks.of[i] as usize * groups + group[i] as usize;
            let v = x[i] / sd;
            xx[at] += v * v;
            xy[at] += v * y[i];
        }
        let fit = |held: Option<usize>| {
            let (mut sxx, mut sxy) = (vec![0.0; groups], vec![0.0; groups]);
            for b in (0..blocks.count).filter(|b| held != Some(b % FOLDS)) {
                for g in 0..groups {
                    sxx[g] += xx[b * groups + g];
                    sxy[g] += xy[b * groups + g];
                }
            }
            let total: f64 = sxx.iter().sum();
            let common = sxy.iter().sum::<f64>() / total.max(1e-300);
            let spread: f64 = (0..groups)
                .filter(|&g| sxx[g] > 0.0)
                .map(|g| (sxy[g] - common * sxx[g]).powi(2) / sxx[g])
                .sum();
            let used = sxx.iter().filter(|&&v| v > 0.0).count() as f64;
            let between = (spread - (used - 1.0) * noise).max(0.0) / total.max(1e-300);
            let slopes: Vec<f64> = (0..groups)
                .map(|g| {
                    if sxx[g] <= 0.0 || between == 0.0 {
                        return common;
                    }
                    let own = sxy[g] / sxx[g] - common;
                    common + own * between / (between + noise / sxx[g])
                })
                .collect();
            (common, slopes)
        };
        let mut falls = vec![0.0; blocks.count];
        for fold in 0..FOLDS {
            let (common, slopes) = fit(Some(fold));
            for b in (fold..blocks.count).step_by(FOLDS) {
                falls[b] = (0..groups)
                    .map(|g| {
                        let (sxx, sxy) = (xx[b * groups + g], xy[b * groups + g]);
                        sxx * (common * common - slopes[g] * slopes[g])
                            + 2.0 * sxy * (slopes[g] - common)
                    })
                    .sum();
            }
        }
        let (gain, se) = gain_se(&falls, n);
        if gain <= 0.0 {
            return Scored::none(n);
        }
        let (common, slopes) = fit(None);
        Scored {
            gain,
            se,
            df: blocks.count as f64 - 1.0,
            floor: 1e-9 * noise,
            form: None,
            fitted: (0..n)
                .map(|i| slopes[group[i] as usize] * x[i] / sd)
                .collect(),
            searched: None,
            detail: json!({ "common": common / sd,
                "slopes": slopes.iter().map(|v| v / sd).collect::<Vec<_>>() }),
        }
    }

    /// Slopes of column `x` by the combinations of two factors, against slopes
    /// that are additive in the two. Outcome and column are centred within each
    /// combination, so the levels of the combinations play no part.
    fn triple(&self, x: usize, a: usize, b: usize, r: &[f64], noise: f64) -> Scored {
        let n = r.len();
        let (left, right) = (&self.pair[a], &self.pair[b]);
        let (width, cells) = (right.count, left.count * right.count);
        let code: Vec<u32> = left
            .code
            .iter()
            .zip(&right.code)
            .map(|(&i, &j)| i * width as u32 + j)
            .collect();
        let mut v = centred(&self.columns[x].values, &code, cells);
        let sd = (v.iter().map(|u| u * u).sum::<f64>() / n as f64).sqrt();
        if sd <= 0.0 {
            return Scored::none(n);
        }
        v.iter_mut().for_each(|u| *u /= sd);
        let y = centred(r, &code, cells);
        let model = CellModel {
            base: Base::Additive(width),
            forms: &[Form::Surface],
            direction: Vec::new(),
            order: Vec::new(),
        };
        let fixed = [x, a, b].map(|c| self.group_constant[c]);
        let blocks: Vec<&Blocks> = if fixed.iter().all(|&f| !f) {
            vec![&self.rows]
        } else if fixed.iter().all(|&f| f) {
            self.by_group.iter().collect()
        } else {
            std::iter::once(&self.rows).chain(&self.by_group).collect()
        };
        blocks
            .into_iter()
            .map(|blocks| {
                // Slopes are cell means with squares as counts and products as sums.
                let mut sums = Cells {
                    blocks: blocks.count,
                    cells,
                    n: vec![0.0; blocks.count * cells],
                    s: vec![0.0; blocks.count * cells],
                };
                for i in 0..n {
                    let at = blocks.of[i] as usize * cells + code[i] as usize;
                    sums.n[at] += v[i] * v[i];
                    sums.s[at] += v[i] * y[i];
                }
                let Some((_, gain, _)) = model.score(&sums, noise, n) else {
                    return Scored::none(n);
                };
                let ratio = model.held_out_ratio(&sums, noise);
                if ratio <= 0.0 {
                    return Scored::none(n);
                }
                // Hundreds of combinations are tried: `z` allows for all.
                let df = blocks.count as f64 - 1.0;
                let z = after_tries(wallace(ratio, df), self.tries);
                let se = gain / z.max(1e-3);
                let (xx, xy) = sums.totals(None);
                let base = fit_base(model.base, &xx, &xy);
                let slopes = model.fit(Form::Surface, &base, &xx, &xy, noise);
                Scored {
                    gain,
                    se,
                    df,
                    floor: 1e-9 * noise,
                    form: None,
                    fitted: (0..n).map(|i| slopes[code[i] as usize] * v[i]).collect(),
                    detail: json!({ "additive": base.iter().map(|b| b / sd).collect::<Vec<_>>(),
                        "slopes": slopes.iter().map(|b| b / sd).collect::<Vec<_>>(),
                        "used": xx.iter().map(|&w| w > 0.0).collect::<Vec<_>>() }),
                    searched: Some(z),
                }
            })
            .min_by(|a, b| a.z().total_cmp(&b.z()))
            .unwrap_or_else(|| Scored::none(n))
    }

    /// Level shifts of single groups against the median of the others.
    ///
    /// Groups whose own shift is found on held-out rows set the dates. Other
    /// groups join a date when their level changes there in the same
    /// direction by more than [`GROUP_MARGIN`] standard errors over blocks.
    /// The median is then taken again without the groups that move. A shift
    /// lasts to the end, or with `episode` ends before it.
    fn shift(&self, r: &[f64], episode: bool) -> Scored {
        let panel = self.panel.as_ref().expect("shifts need a panel");
        let n = r.len();
        let mut times: Vec<i64> = panel.time.clone();
        times.sort_unstable();
        times.dedup();
        let slot: Vec<usize> = panel
            .time
            .iter()
            .map(|t| times.partition_point(|v| v < t))
            .collect();
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); panel.groups];
        for i in 0..n {
            members[panel.group[i] as usize].push(i);
        }
        members
            .iter_mut()
            .for_each(|rows| rows.sort_unstable_by_key(|&i| slot[i]));
        let mut out = Scored::none(n);
        let mut moved = vec![false; panel.groups];
        for _ in 0..2 {
            let mut by_time: Vec<Vec<f64>> = vec![Vec::new(); times.len()];
            for i in 0..n {
                if !moved[panel.group[i] as usize] {
                    by_time[slot[i]].push(r[i]);
                }
            }
            let middle: Vec<f64> = by_time
                .into_iter()
                .map(|mut v| if v.len() >= 5 { median(&mut v) } else { 0.0 })
                .collect();
            let value: Vec<f64> = (0..n).map(|i| r[i] - middle[slot[i]]).collect();
            let series = Series {
                value: &value,
                slot: &slot,
                block: &self.rows,
                times: times.len(),
                threshold: self.threshold,
            };
            let found = if episode {
                series.episodes(&members)
            } else {
                series.shifts(&members)
            };
            let Some((events, scored)) = found else {
                return Scored::none(n);
            };
            moved = vec![false; panel.groups];
            for event in &events {
                event.groups.iter().for_each(|&g| moved[g] = true);
            }
            out = scored;
            out.detail = json!({ "events": events.iter().map(|e| json!({
                "time": times[e.cut], "until": e.until.map(|u| times[u]), "groups": e.groups, "sizes": e.sizes })).collect::<Vec<_>>() });
        }
        out
    }

    fn evaluate(&self, candidate: Candidate, r: &[f64]) -> Scored {
        let noise = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
        match candidate {
            Candidate::Column(c) => self.column(c, r, noise),
            Candidate::Pair(a, b) => self.two_way(
                &self.pair[a],
                &self.pair[b],
                &self.pair_blocks(a, b),
                Base::Additive(self.pair[b].count),
                r,
                noise,
            ),
            Candidate::Lag(c, k) => self.earlier(c, self.lagged(c, k as i64), r, noise),
            Candidate::Recent(c, w) => self.earlier(c, self.recent(c, w), r, noise),
            Candidate::Slope(c) => self.slope(c, r, noise),
            Candidate::Level => self.level(r, noise),
            Candidate::Shift => self.shift(r, false),
            Candidate::Episode => self.shift(r, true),
            Candidate::Triple(x, a, b) => self.triple(x, a, b, r, noise),
        }
    }

    fn describe(&self, candidate: Candidate, scored: &Scored) -> Value {
        let (kind, columns, lag) = match candidate {
            Candidate::Column(c) => ("column", vec![c], 0),
            Candidate::Pair(a, b) => ("pair", vec![a, b], 0),
            Candidate::Lag(c, k) => ("lag", vec![c], k),
            Candidate::Recent(c, w) => ("recent", vec![c], w),
            Candidate::Slope(c) => ("group slope", vec![c], 0),
            Candidate::Level => ("group level", vec![], 0),
            Candidate::Shift => ("group shift", vec![], 0),
            Candidate::Episode => ("group episode", vec![], 0),
            Candidate::Triple(x, a, b) => ("slope by two factors", vec![x, a, b], 0),
        };
        json!({ "kind": kind, "columns": columns, "lag": lag, "gain": scored.gain,
                "se": scored.se, "z": scored.z(), "form": scored.form.map(Form::name) })
    }
}

/// Rows a group needs on either side of a shift.
const EDGE: usize = 10;

struct ShiftEvent {
    cut: usize,
    /// First step after a temporary shift.
    until: Option<usize>,
    groups: Vec<usize>,
    sizes: Vec<f64>,
}

/// Residuals relative to the median group, with their place in time.
struct Series<'a> {
    value: &'a [f64],
    slot: &'a [usize],
    block: &'a Blocks,
    times: usize,
    threshold: f64,
}

impl Series<'_> {
    fn kept(&self, i: usize, held: Option<usize>) -> bool {
        held != Some(self.block.of[i] as usize % FOLDS)
    }

    /// Fall in squared error at every cut of one group's time-ordered rows,
    /// written to `falls[cut]`.
    fn profile(&self, rows: &[usize], held: Option<usize>, falls: &mut [f64]) {
        let kept: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| self.kept(i, held))
            .collect();
        let m = kept.len();
        let total: f64 = kept.iter().map(|&i| self.value[i]).sum();
        let (mut left, mut k) = (0.0, 0usize);
        for (cut, fall) in falls.iter_mut().enumerate() {
            while k < m && self.slot[kept[k]] < cut {
                left += self.value[kept[k]];
                k += 1;
            }
            *fall = if k < EDGE || m - k < EDGE {
                0.0
            } else {
                let (a, b) = (left / k as f64, (total - left) / (m - k) as f64);
                (a - b).powi(2) * (k * (m - k)) as f64 / m as f64
            };
        }
    }

    fn means(&self, rows: &[usize], cut: usize, held: Option<usize>) -> (f64, f64, f64) {
        let (mut a, mut b, mut na, mut nb) = (0.0, 0.0, 0.0f64, 0.0f64);
        for &i in rows.iter().filter(|&&i| self.kept(i, held)) {
            if self.slot[i] < cut {
                a += self.value[i];
                na += 1.0;
            } else {
                b += self.value[i];
                nb += 1.0;
            }
        }
        (
            (a + b) / (na + nb).max(1.0),
            a / na.max(1.0),
            b / nb.max(1.0),
        )
    }

    /// Held-out gain, per row, for groups that share one cut per fold.
    fn held_out(&self, members: &[Vec<usize>], groups: &[usize]) -> f64 {
        let mut fall = 0.0;
        let mut one = vec![0.0; self.times];
        for fold in 0..FOLDS {
            let mut total = vec![0.0; self.times];
            for &g in groups {
                self.profile(&members[g], Some(fold), &mut one);
                total.iter_mut().zip(&one).for_each(|(t, v)| *t += v);
            }
            let cut = largest(&total);
            if total[cut] <= 0.0 {
                continue;
            }
            for &g in groups {
                let (mean, a, b) = self.means(&members[g], cut, Some(fold));
                for &i in members[g].iter().filter(|&&i| !self.kept(i, Some(fold))) {
                    let fit = if self.slot[i] < cut { a } else { b };
                    fall += (self.value[i] - mean).powi(2) - (self.value[i] - fit).powi(2);
                }
            }
        }
        fall / self.value.len() as f64
    }

    /// Change in level at a cut, common to `groups`, as a t ratio over the
    /// means of the blocks on either side, on the scale of a normal variable.
    /// Block means keep the ratio valid for residuals that depend on the
    /// steps before them.
    fn change(&self, members: &[Vec<usize>], groups: &[usize], cut: usize) -> f64 {
        let mut sums = [
            vec![(0.0, 0.0f64); self.block.count],
            vec![(0.0, 0.0f64); self.block.count],
        ];
        for &g in groups {
            for &i in &members[g] {
                let at = &mut sums[usize::from(self.slot[i] >= cut)][self.block.of[i] as usize];
                at.0 += self.value[i];
                at.1 += 1.0;
            }
        }
        let least = 3.0 * groups.len() as f64;
        let part = |side: &[(f64, f64)]| {
            let v: Vec<f64> = side
                .iter()
                .filter(|s| s.1 >= least)
                .map(|s| s.0 / s.1)
                .collect();
            let m = v.len() as f64;
            let mean = v.iter().sum::<f64>() / m.max(1.0);
            (m, mean, v.iter().map(|x| (x - mean).powi(2)).sum::<f64>())
        };
        let ((na, a, sa), (nb, b, sb)) = (part(&sums[0]), part(&sums[1]));
        if na < 2.0 || nb < 2.0 || na + nb < 6.0 {
            return 0.0;
        }
        let df = na + nb - 2.0;
        let se = ((sa + sb) / df * (1.0 / na + 1.0 / nb)).sqrt();
        let t = (b - a) / se.max(1e-300);
        wallace(t, df).copysign(t)
    }

    fn shifts(&self, members: &[Vec<usize>]) -> Option<(Vec<ShiftEvent>, Scored)> {
        let n = self.value.len();
        let noise = self.value.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let profiles: Vec<Vec<f64>> = members
            .par_iter()
            .map(|rows| {
                let mut falls = vec![0.0; self.times];
                self.profile(rows, None, &mut falls);
                falls
            })
            .collect();
        let mut open: Vec<usize> = (0..members.len())
            .into_par_iter()
            .filter(|&g| {
                self.change(members, &[g], largest(&profiles[g])).abs() > GROUP_MARGIN
                    && self.held_out(members, &[g]) > 0.0
            })
            .collect();
        let mut used = vec![false; members.len()];
        let mut events = Vec::new();
        let mut out = Scored::none(n);
        let mut var = 0.0;
        while !open.is_empty() {
            // The date that most groups can share at little loss.
            let slack = 12.0 * noise;
            let best: Vec<f64> = open
                .iter()
                .map(|&g| profiles[g].iter().copied().fold(0.0, f64::max))
                .collect();
            let joint: Vec<f64> = (0..self.times)
                .map(|cut| {
                    open.iter()
                        .zip(&best)
                        .map(|(&g, b)| (profiles[g][cut] - b + slack).max(0.0))
                        .sum()
                })
                .collect();
            let cut = largest(&joint);
            let mut groups: Vec<usize> = open
                .iter()
                .zip(&best)
                .filter(|(&g, &b)| profiles[g][cut] > b - slack)
                .map(|(&g, _)| g)
                .collect();
            if groups.is_empty() {
                break;
            }
            open.retain(|g| !groups.contains(g));
            // One finding moves one way; the others stay for a later round.
            let up = |g: usize| self.change(members, &[g], cut) > 0.0;
            let lead = groups.iter().copied().fold(groups[0], |a, g| {
                if profiles[g][cut] > profiles[a][cut] {
                    g
                } else {
                    a
                }
            });
            let sign = if up(lead) { 1.0 } else { -1.0 };
            let (same, other): (Vec<usize>, Vec<usize>) =
                groups.into_iter().partition(|&g| up(g) == up(lead));
            groups = same;
            open.extend(other);
            let joining: Vec<usize> = (0..members.len())
                .filter(|g| {
                    !used[*g]
                        && !groups.contains(g)
                        && !open.contains(g)
                        && self.change(members, &[*g], cut) * sign > GROUP_MARGIN
                })
                .collect();
            groups.extend(joining);
            groups.sort_unstable();
            let gain = self.held_out(members, &groups);
            let rows = groups.iter().map(|&g| members[g].len()).max().unwrap_or(0);
            let z = after_search(
                self.change(members, &groups, cut).abs(),
                rows,
                groups.len(),
                members.len(),
            );
            if gain <= 0.0 {
                continue;
            }
            if z < self.threshold - SEARCHED {
                continue;
            }
            out.searched = Some(out.searched.unwrap_or(0.0).max(z));
            let mut sizes = Vec::new();
            for &g in &groups {
                used[g] = true;
                let (_, a, b) = self.means(&members[g], cut, None);
                for &i in &members[g] {
                    out.fitted[i] = if self.slot[i] < cut { a } else { b };
                }
                sizes.push(b - a);
            }
            out.gain += gain;
            var += (gain / z).powi(2);
            events.push(ShiftEvent {
                cut,
                until: None,
                groups,
                sizes,
            });
        }
        out.se = var.sqrt();
        out.df = self.block.count as f64 - 1.0;
        out.floor = 1e-9 * noise;
        (!events.is_empty()).then_some((events, out))
    }

    /// Counts and sums of one group's kept rows before every step.
    fn running(&self, rows: &[usize], held: Option<usize>) -> Running {
        let (mut n, mut s) = (vec![0.0; self.times + 1], vec![0.0; self.times + 1]);
        for &i in rows.iter().filter(|&&i| self.kept(i, held)) {
            n[self.slot[i] + 1] += 1.0;
            s[self.slot[i] + 1] += self.value[i];
        }
        for t in 0..self.times {
            n[t + 1] += n[t];
            s[t + 1] += s[t];
        }
        Running { n, s }
    }

    /// Starts and ends offered, `step` apart within `near` of a first choice.
    fn intervals(&self, step: usize, near: Option<(usize, usize)>) -> Vec<(usize, usize)> {
        let grid = |centre: Option<usize>| -> Vec<usize> {
            match centre {
                None => (0..=self.times).step_by(step).collect(),
                Some(c) => (c.saturating_sub(step)..=(c + step).min(self.times)).collect(),
            }
        };
        let (starts, ends) = (grid(near.map(|v| v.0)), grid(near.map(|v| v.1)));
        starts
            .iter()
            .flat_map(|&a| {
                ends.iter()
                    .filter(move |&&b| b >= a + EDGE && b - a <= self.times / 2)
                    .map(move |&b| (a, b))
            })
            .collect()
    }

    /// The interval with the largest total fall over the groups.
    fn best_interval(&self, groups: &[Running]) -> ((usize, usize), f64) {
        let step = self.times.div_ceil(EPISODE_GRID);
        let best = |tried: Vec<(usize, usize)>| {
            tried
                .into_iter()
                .map(|v| (v, groups.iter().map(|g| g.fall(v)).sum::<f64>()))
                .fold(((0, 0), 0.0), |a, b| if b.1 > a.1 { b } else { a })
        };
        let first = best(self.intervals(step, None));
        if step == 1 || first.1 <= 0.0 {
            return first;
        }
        best(self.intervals(step, Some(first.0)))
    }

    /// Held-out gain, per row, of an interval that is chosen again in every fold.
    fn held_out_interval(&self, members: &[Vec<usize>], groups: &[usize]) -> f64 {
        let mut fall = 0.0;
        for fold in 0..FOLDS {
            let kept: Vec<Running> = groups
                .iter()
                .map(|&g| self.running(&members[g], Some(fold)))
                .collect();
            let (span, size) = self.best_interval(&kept);
            if size <= 0.0 {
                continue;
            }
            // An edge inside a held-out stretch fits equally well anywhere in
            // it; its middle is used.
            let middle = |edge: usize| {
                let same = |t: usize| kept.iter().all(|g| g.n[t] == g.n[edge]);
                let low = (0..edge).rev().take_while(|&t| same(t)).last();
                let high = (edge + 1..=self.times).take_while(|&t| same(t)).last();
                (low.unwrap_or(edge) + high.unwrap_or(edge)) / 2
            };
            let (a, b) = (middle(span.0), middle(span.1));
            for (&g, part) in groups.iter().zip(&kept) {
                let (mean, inside, outside) = part.means((a, b));
                for &i in members[g].iter().filter(|&&i| !self.kept(i, Some(fold))) {
                    let fit = if (a..b).contains(&self.slot[i]) {
                        inside
                    } else {
                        outside
                    };
                    fall += (self.value[i] - mean).powi(2) - (self.value[i] - fit).powi(2);
                }
            }
        }
        fall / self.value.len() as f64
    }

    /// How much larger the variance of a block total is than for independent
    /// steps: the median over groups, at least 1.
    fn dependence(&self, members: &[Vec<usize>], all: &[Running]) -> f64 {
        let mut ratios: Vec<f64> = members
            .iter()
            .zip(all)
            .filter(|(rows, _)| rows.len() >= 4 * EDGE)
            .map(|(rows, part)| {
                let (mean, _, _) = part.means((0, 0));
                let (mut totals, mut squares) = (vec![0.0; self.block.count], 0.0);
                for &i in rows {
                    let left = self.value[i] - mean;
                    squares += left * left;
                    totals[self.block.of[i] as usize] += left;
                }
                totals.iter().map(|v| v * v).sum::<f64>() / squares.max(1e-300)
            })
            .collect();
        if ratios.is_empty() {
            1.0
        } else {
            median(&mut ratios).max(1.0)
        }
    }

    /// Change in level inside an interval, common to `groups`, in standard
    /// errors. The variance is the larger of that of the rows around the two
    /// levels times `dependence`, and that of the groups' joint block totals,
    /// which also holds what the groups share at each step.
    fn change_inside(
        &self,
        members: &[Vec<usize>],
        all: &[Running],
        groups: &[usize],
        span: (usize, usize),
        dependence: f64,
    ) -> f64 {
        let (mut top, mut information, mut squares, mut rows) = (0.0, 0.0, 0.0, 0.0);
        let mut totals = vec![0.0; self.block.count];
        for &g in groups {
            let (n, k) = (all[g].n[self.times], all[g].inside(span).0);
            if k < EDGE as f64 || n - k < EDGE as f64 {
                return 0.0;
            }
            let (_, inside, outside) = all[g].means(span);
            top += (inside - outside) * k * (n - k) / n;
            information += k * (n - k) / n;
            for &i in &members[g] {
                let level = if (span.0..span.1).contains(&self.slot[i]) {
                    inside
                } else {
                    outside
                };
                let left = self.value[i] - level;
                squares += left * left;
                totals[self.block.of[i] as usize] += left;
            }
            rows += n;
        }
        let blocks = self.block.count as f64;
        let by_row = squares / (rows - 2.0 * groups.len() as f64).max(1.0);
        let by_block = totals.iter().map(|v| v * v).sum::<f64>() / rows * blocks / (blocks - 2.0);
        let t = top
            / (information * (by_row * dependence).max(by_block))
                .max(1e-300)
                .sqrt();
        wallace(t, (rows - 2.0 * groups.len() as f64).max(1.0)).copysign(t)
    }

    /// Shifts that begin and end inside the period, by the steps of
    /// [`Series::shifts`]: single groups set the dates, others join them.
    fn episodes(&self, members: &[Vec<usize>]) -> Option<(Vec<ShiftEvent>, Scored)> {
        let n = self.value.len();
        let noise = self.value.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let all: Vec<Running> = members
            .par_iter()
            .map(|rows| self.running(rows, None))
            .collect();
        let dependence = self.dependence(members, &all);
        let mut open: Vec<(usize, f64)> = (0..members.len())
            .into_par_iter()
            .filter_map(|g| {
                let (span, fall) = self.best_interval(std::slice::from_ref(&all[g]));
                (fall > 0.0
                    && self
                        .change_inside(members, &all, &[g], span, dependence)
                        .abs()
                        > EPISODE_MARGIN
                    && self.held_out_interval(members, &[g]) > 0.0)
                    .then_some((g, fall))
            })
            .collect();
        let tried = self.intervals(self.times.div_ceil(EPISODE_GRID), None);
        let slack = 12.0 * noise;
        let mut used = vec![false; members.len()];
        let mut events = Vec::new();
        let mut out = Scored::none(n);
        let mut var = 0.0;
        while !open.is_empty() {
            let shared = tried
                .par_iter()
                .map(|&v| {
                    let total: f64 = open
                        .iter()
                        .map(|&(g, best)| (all[g].fall(v) - best + slack).max(0.0))
                        .sum();
                    (v, total)
                })
                .reduce(
                    || ((0, 0), 0.0),
                    |a, b| {
                        if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                            b
                        } else {
                            a
                        }
                    },
                );
            let mut span = shared.0;
            let near: Vec<usize> = open
                .iter()
                .filter(|&&(g, best)| all[g].fall(span) > best - slack)
                .map(|&(g, _)| g)
                .collect();
            let Some(lead) = near
                .iter()
                .copied()
                .max_by(|&a, &b| all[a].fall(span).total_cmp(&all[b].fall(span)))
            else {
                break;
            };
            let sign = |g: usize, span| {
                self.change_inside(members, &all, &[g], span, dependence)
                    .signum()
            };
            let way = sign(lead, span);
            let mut groups: Vec<usize> =
                near.into_iter().filter(|&g| sign(g, span) == way).collect();
            open.retain(|(g, _)| !groups.contains(g));
            let parts: Vec<Running> = groups.iter().map(|&g| all[g].clone()).collect();
            span = self.best_interval(&parts).0;
            groups.extend(
                (0..members.len())
                    .filter(|&g| {
                        !used[g]
                            && !groups.contains(&g)
                            && !open.iter().any(|o| o.0 == g)
                            && self.change_inside(members, &all, &[g], span, dependence) * way
                                > GROUP_MARGIN
                    })
                    .collect::<Vec<_>>(),
            );
            groups.sort_unstable();
            // A lasting shift also fits an interval that stops near the end. The
            // second date must remove clearly more than one date does.
            let parts: Vec<Running> = groups.iter().map(|&g| all[g].clone()).collect();
            let two: f64 = parts.iter().map(|g| g.fall(span)).sum();
            let one = (0..=self.times)
                .map(|cut| parts.iter().map(|g| g.fall_after(cut)).sum::<f64>())
                .fold(0.0, f64::max);
            if two - one < slack {
                continue;
            }
            let gain = self.held_out_interval(members, &groups);
            let rows = groups.iter().map(|&g| members[g].len()).max().unwrap_or(0);
            let z = after_interval_search(
                self.change_inside(members, &all, &groups, span, dependence)
                    .abs(),
                rows,
                groups.len(),
                members.len(),
            );
            if gain <= 0.0 || z < self.threshold - SEARCHED {
                continue;
            }
            out.searched = Some(out.searched.unwrap_or(0.0).max(z));
            let mut sizes = Vec::new();
            for &g in &groups {
                used[g] = true;
                let (_, inside, outside) = all[g].means(span);
                for &i in &members[g] {
                    out.fitted[i] = if (span.0..span.1).contains(&self.slot[i]) {
                        inside
                    } else {
                        outside
                    };
                }
                sizes.push(inside - outside);
            }
            out.gain += gain;
            var += (gain / z).powi(2);
            events.push(ShiftEvent {
                cut: span.0,
                until: Some(span.1),
                groups,
                sizes,
            });
        }
        out.se = var.sqrt();
        out.df = self.block.count as f64 - 1.0;
        out.floor = 1e-9 * noise;
        (!events.is_empty()).then_some((events, out))
    }
}

/// Running counts and sums of one group over the steps.
#[derive(Clone)]
struct Running {
    n: Vec<f64>,
    s: Vec<f64>,
}

impl Running {
    /// Rows and their sum in steps `a..b`.
    fn inside(&self, (a, b): (usize, usize)) -> (f64, f64) {
        (self.n[b] - self.n[a], self.s[b] - self.s[a])
    }

    /// Mean of all rows, of those inside and of those outside the interval.
    fn means(&self, span: (usize, usize)) -> (f64, f64, f64) {
        let (n, s) = (self.n[self.n.len() - 1], self.s[self.s.len() - 1]);
        let (k, inside) = self.inside(span);
        (
            s / n.max(1.0),
            inside / k.max(1.0),
            (s - inside) / (n - k).max(1.0),
        )
    }

    /// Fall in squared error when the level changes once, at `cut`.
    fn fall_after(&self, cut: usize) -> f64 {
        let last = self.n.len() - 1;
        let (n, k) = (self.n[last], self.n[last] - self.n[cut]);
        if k < EDGE as f64 || n - k < EDGE as f64 {
            return 0.0;
        }
        let (_, after, before) = self.means((cut, last));
        (after - before).powi(2) * k * (n - k) / n
    }

    /// Fall in squared error when the interval has a level of its own.
    fn fall(&self, span: (usize, usize)) -> f64 {
        let (edge, n) = (EDGE as f64, self.n[self.n.len() - 1]);
        let k = self.inside(span).0;
        if k < edge || self.n[span.0] < edge || n - self.n[span.1] < edge {
            return 0.0;
        }
        let (_, inside, outside) = self.means(span);
        (inside - outside).powi(2) * k * (n - k) / n
    }
}

fn largest(v: &[f64]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// Whether half the rows or more share the column's most common value.
fn rests(x: &[f64]) -> bool {
    holds(x, 0.5)
}

/// Whether a share of the rows or more has the column's most common value.
fn holds(x: &[f64], share: f64) -> bool {
    let mut sorted = x.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let part = ((sorted.len() as f64 * share).ceil() as usize).max(1);
    (0..=sorted.len() - part).any(|i| sorted[i] == sorted[i + part - 1])
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let m = v.len();
    if m % 2 == 1 {
        v[m / 2]
    } else {
        0.5 * (v[m / 2 - 1] + v[m / 2])
    }
}

/// Values less their group mean; missing values become zero.
fn centred(x: &[f64], group: &[u32], groups: usize) -> Vec<f64> {
    let (mut s, mut n) = (vec![0.0; groups], vec![0.0f64; groups]);
    for (v, &g) in x.iter().zip(group) {
        if v.is_finite() {
            s[g as usize] += v;
            n[g as usize] += 1.0;
        }
    }
    x.iter()
        .zip(group)
        .map(|(v, &g)| {
            if v.is_finite() {
                v - s[g as usize] / n[g as usize]
            } else {
                0.0
            }
        })
        .collect()
}

/// Best split of the rows by a column: the largest value below, the smallest
/// value above, and the difference in means.
fn exact_step(x: &[f64], r: &[f64]) -> Option<(f64, f64, f64)> {
    let mut order: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite()).collect();
    order.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
    let m = order.len();
    let total: f64 = order.iter().map(|&i| r[i]).sum();
    let (mut left, mut best) = (0.0, (0.0, None));
    for k in 1..m {
        left += r[order[k - 1]];
        let (below, above) = (x[order[k - 1]], x[order[k]]);
        if below == above || k < 5 || m - k < 5 {
            continue;
        }
        let (a, b) = (left / k as f64, (total - left) / (m - k) as f64);
        let fall = (a - b).powi(2) * k as f64 * (m - k) as f64;
        if fall > best.0 {
            best = (fall, Some((below, above, b - a)));
        }
    }
    best.1
}

/// Columns the size of the residual depends on, strongest first. The size is
/// `|r|` over its mean, so a fitted value of 0.2 is a spread 20% above average.
/// Each column found is divided out of the residual before the next search, so
/// a column that only follows an earlier one is not listed again.
/// Gamma deviance residuals of an outcome whose relative residual was `first`
/// before the findings and `last` after them, centred at zero.
fn relative_deviance(first: &[f64], last: &[f64]) -> Vec<f64> {
    let mut ratio: Vec<f64> = first
        .iter()
        .zip(last)
        .map(|(a, b)| ((1.0 + a) / (1.0 + a - b).max(0.05)).max(1e-12))
        .collect();
    let mean = ratio.iter().sum::<f64>() / ratio.len() as f64;
    ratio.iter_mut().for_each(|v| *v /= mean);
    let mut out: Vec<f64> = ratio
        .iter()
        .map(|&q| (2.0 * (q - 1.0 - q.ln())).max(0.0).sqrt().copysign(q - 1.0))
        .collect();
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    out.iter_mut().for_each(|v| *v -= mean);
    out
}

fn spread_drivers(
    scan: &Scan,
    columns: &[ScanColumn],
    residual: &[f64],
    options: &ScanOptions,
) -> Vec<Value> {
    let n = residual.len() as f64;
    let mut size: Vec<f64> = residual.iter().map(|v| v.abs()).collect();
    let mut taken = vec![false; columns.len()];
    let mut found = Vec::new();
    while found.len() < options.max_findings {
        let mean = size.iter().sum::<f64>() / n;
        if mean.is_nan() || mean <= 0.0 {
            break;
        }
        size.iter_mut().for_each(|v| *v /= mean);
        let centred: Vec<f64> = size.iter().map(|v| v - 1.0).collect();
        let noise = centred.iter().map(|v| v * v).sum::<f64>() / n;
        let best = (0..columns.len())
            .into_par_iter()
            .filter(|&c| !taken[c])
            .map(|c| (c, scan.column(c, &centred, noise)))
            .filter(|(_, s)| s.z() >= options.threshold)
            .max_by(|a, b| a.1.gain.total_cmp(&b.1.gain).then(b.0.cmp(&a.0)));
        let Some((c, s)) = best else { break };
        let level: Vec<f64> = s.fitted.iter().map(|v| (1.0 + v).max(0.05)).collect();
        let (low, high) = level
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let mut row = scan.describe(Candidate::Column(c), &s);
        row["ratio"] = json!(high / low);
        row["detail"] = s.detail.clone();
        if let Some(edge) = s.detail.get("from").and_then(Value::as_f64) {
            let (mut up, mut down) = ((0.0, 0.0), (0.0, 0.0));
            for (v, x) in size.iter().zip(&columns[c].values) {
                if x.is_finite() {
                    let side = if *x >= edge { &mut up } else { &mut down };
                    side.0 += v;
                    side.1 += 1.0;
                }
            }
            if up.1 > 0.0 && down.0 > 0.0 {
                row["detail"]["factor"] = json!((up.0 / up.1) / (down.0 / down.1));
            }
        }
        for (v, l) in size.iter_mut().zip(&level) {
            *v /= l;
        }
        taken[c] = true;
        found.push(row);
    }
    found
}

/// Scan a residual for structure; see the module description. `group` holds
/// codes `0..groups` and `time` a whole-number step per row. The result is a
/// JSON object with `findings` (in the order taken), `spread` (columns the
/// size of the final residual depends on), `carry_over` (correlation of the
/// final residual with the previous step of its group), `tested` (candidates
/// per round), `rounds` and `share` (of the residual mean square removed).
pub fn residual_scan(
    residual: &[f64],
    columns: &[ScanColumn],
    group: Option<(&[u32], usize)>,
    time: Option<&[i64]>,
    options: &ScanOptions,
) -> Result<Value, MboostrsError> {
    let n = residual.len();
    let bad = |m: String| Err(MboostrsError::Shape(m));
    if n < 50 {
        return bad(format!("the scan needs at least 50 rows, got {n}"));
    }
    if residual.iter().any(|v| !v.is_finite()) {
        return bad("the residual has missing or infinite values".into());
    }
    if columns.iter().any(|c| c.values.len() != n)
        || group.is_some_and(|g| g.0.len() != n || g.0.iter().any(|&c| c as usize >= g.1))
        || time.is_some_and(|t| t.len() != n)
    {
        return bad("columns, groups and time must have one valid entry per residual".into());
    }
    let mean = residual.iter().sum::<f64>() / n as f64;
    let mut r: Vec<f64> = residual.iter().map(|v| v - mean).collect();
    let start = r.iter().map(|v| v * v).sum::<f64>() / n as f64;
    if start <= 0.0 {
        return bad("the residual is constant".into());
    }

    let rows = match time {
        Some(t) => {
            let mut distinct = t.to_vec();
            distinct.sort_unstable();
            distinct.dedup();
            let count = (distinct.len() / 7)
                .clamp(FOLDS * 2, FOLDS * 8)
                .min(distinct.len());
            if count < FOLDS * 2 {
                return bad(format!(
                    "time has {} distinct values; the scan needs at least {}",
                    distinct.len(),
                    FOLDS * 2
                ));
            }
            let of = t
                .iter()
                .map(|v| (distinct.partition_point(|d| d < v) * count / distinct.len()) as u32)
                .collect();
            Blocks { of, count }
        }
        None => {
            let count = 50;
            let mut of = vec![0u32; n];
            for (k, &i) in shuffled(n, options.seed).iter().enumerate() {
                of[i] = (k % count) as u32;
            }
            Blocks { of, count }
        }
    };
    let by_group = group.filter(|g| g.1 >= MIN_GROUPS).map(|(codes, groups)| {
        let count = groups.min(FOLDS * 10);
        let mut place = vec![0u32; groups];
        for (k, &g) in shuffled(groups, options.seed).iter().enumerate() {
            place[g] = (k % count) as u32;
        }
        Blocks {
            of: codes.iter().map(|&g| place[g as usize]).collect(),
            count,
        }
    });
    let panel = match (group, time) {
        (Some((codes, groups)), Some(t)) => {
            let mut at = HashMap::with_capacity(n);
            let unique = (0..n).all(|i| at.insert((codes[i], t[i]), i as u32).is_none());
            unique.then(|| Panel {
                group: codes.to_vec(),
                groups,
                time: t.to_vec(),
                at,
            })
        }
        _ => None,
    };
    let group_constant = columns
        .iter()
        .map(|c| {
            group.is_some_and(|(codes, groups)| {
                let mut seen: Vec<Option<u64>> = vec![None; groups];
                c.values.iter().zip(codes).all(|(v, &g)| {
                    let v = v.to_bits();
                    *seen[g as usize].get_or_insert(v) == v
                })
            })
        })
        .collect();
    let has_panel = panel.is_some();
    let mut scan = Scan {
        columns,
        group,
        time,
        panel,
        rows,
        by_group,
        main: columns
            .par_iter()
            .map(|c| bin_column(c, MAIN_BINS))
            .collect(),
        pair: columns
            .par_iter()
            .map(|c| bin_column(c, PAIR_BINS))
            .collect(),
        group_constant,
        lags: columns
            .iter()
            .map(|c| {
                if options.max_lag > 0 && holds(&c.values, EVENT_SHARE) {
                    options.max_lag.max(options.max_event_lag)
                } else {
                    options.max_lag
                }
            })
            .collect(),
        tries: 1,
        threshold: options.threshold,
    };
    scan.tries = scan.triples().len();
    let scan = scan;

    let all = scan.candidates();
    let mut taken: Vec<Candidate> = Vec::new();
    let mut findings: Vec<Value> = Vec::new();
    let mut previous: Vec<(Candidate, Scored)> = Vec::new();
    let mut rounds = 0;
    loop {
        rounds += 1;
        // Later rounds repeat only the candidates that can still matter.
        let scored: Vec<(Candidate, Scored)> = all
            .par_iter()
            .filter(|c| matches!(c, Candidate::Shift | Candidate::Episode) || !taken.contains(c))
            .map(|&c| {
                let mut s = scan.evaluate(c, &r);
                if !s.passes(options.threshold) {
                    s.fitted = Vec::new();
                }
                (c, s)
            })
            .collect();
        if let Some(last) = findings.last_mut() {
            let now: HashMap<Candidate, f64> = scored.iter().map(|(c, s)| (*c, s.z())).collect();
            let mut gone: Vec<&(Candidate, Scored)> = previous
                .iter()
                .filter(|(c, s)| {
                    s.passes(options.threshold)
                        && now.get(c).is_some_and(|&z| z < options.threshold)
                })
                .collect();
            gone.sort_by(|a, b| b.1.gain.total_cmp(&a.1.gain));
            last["stand_ins"] = gone.iter().map(|(c, s)| scan.describe(*c, s)).collect();
        }
        let best = scored
            .iter()
            .filter(|(_, s)| s.passes(options.threshold))
            .max_by(|a, b| a.1.gain.total_cmp(&b.1.gain));
        let Some((candidate, best)) = best else { break };
        if findings.len() >= options.max_findings {
            break;
        }
        let mut row = scan.describe(*candidate, best);
        row["share"] = json!(best.gain / start);
        row["detail"] = best.detail.clone();
        row["stand_ins"] = json!([]);
        if let Candidate::Lag(c, _) | Candidate::Recent(c, _) = *candidate {
            let lead = (1..=2)
                .map(|k| scan.earlier(c, scan.lagged(c, -k), &r, start))
                .map(|s| s.gain)
                .fold(0.0, f64::max);
            row["lead_gain"] = json!(lead);
        }
        for (v, f) in r.iter_mut().zip(&best.fitted) {
            *v -= f;
        }
        let shift = r.iter().sum::<f64>() / n as f64;
        r.iter_mut().for_each(|v| *v -= shift);
        taken.push(*candidate);
        findings.push(row);
        previous = scored;
    }

    let end = r.iter().map(|v| v * v).sum::<f64>() / n as f64;
    let spread = if options.relative {
        spread_drivers(&scan, columns, &relative_deviance(residual, &r), options)
    } else {
        spread_drivers(&scan, columns, &r, options)
    };
    let carry_over = scan.panel.as_ref().map(|panel| {
        let (mut xy, mut xx, mut yy, mut m) = (0.0, 0.0, 0.0, 0.0f64);
        for i in 0..n {
            if let Some(&j) = panel.at.get(&(panel.group[i], panel.time[i] - 1)) {
                let (a, b) = (r[i], r[j as usize]);
                xy += a * b;
                xx += a * a;
                yy += b * b;
                m += 1.0;
            }
        }
        let rho = if xx > 0.0 && yy > 0.0 {
            xy / (xx * yy).sqrt()
        } else {
            0.0
        };
        json!({ "correlation": rho, "z": rho * m.sqrt(), "pairs": m })
    });
    let untestable: Vec<usize> = (0..columns.len())
        .filter(|&c| scan.group_constant[c] && scan.by_group.is_none())
        .collect();
    Ok(json!({
        "findings": findings, "spread": spread, "carry_over": carry_over,
        "tested": all.len(), "rounds": rounds, "share": 1.0 - end / start,
        "untestable": untestable, "panel": has_panel && scan.time.is_some(),
        "event_columns": (0..columns.len())
            .filter(|&c| has_panel && columns[c].lag && !scan.group_constant[c]
                && scan.lags[c] > options.max_lag)
            .collect::<Vec<_>>(),
        "triples": all.iter().any(|c| matches!(c, Candidate::Triple(..))),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn normal(rng: &mut ChaCha8Rng) -> f64 {
        (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0
    }

    const GROUPS: usize = 15;
    const STEPS: usize = 120;

    fn scan(effect: impl Fn(usize, usize, &[Vec<f64>]) -> f64, seed: u64) -> Value {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = GROUPS * STEPS;
        let x: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..n).map(|_| normal(&mut rng)).collect())
            .collect();
        let group: Vec<u32> = (0..n).map(|i| (i / STEPS) as u32).collect();
        let time: Vec<i64> = (0..n).map(|i| (i % STEPS) as i64).collect();
        let residual: Vec<f64> = (0..n)
            .map(|i| effect(i / STEPS, i % STEPS, &x) + 0.4 * normal(&mut rng))
            .collect();
        let columns: Vec<ScanColumn> = x
            .into_iter()
            .map(|values| ScanColumn {
                values,
                levels: 0,
                lag: true,
                is_time: false,
            })
            .collect();
        let options = ScanOptions {
            max_lag: 5,
            max_event_lag: 30,
            threshold: 3.5,
            max_findings: 6,
            seed: 0,
            relative: false,
        };
        residual_scan(
            &residual,
            &columns,
            Some((&group, GROUPS)),
            Some(&time),
            &options,
        )
        .unwrap()
    }

    fn kinds(found: &Value) -> Vec<(String, Vec<u64>)> {
        found["findings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let columns = row["columns"].as_array().unwrap();
                (
                    row["kind"].as_str().unwrap().to_string(),
                    columns.iter().map(|c| c.as_u64().unwrap()).collect(),
                )
            })
            .collect()
    }

    #[test]
    fn a_product_a_delay_and_a_shift_are_each_found_alone() {
        let at = |g: usize, t: usize| g * STEPS + t;
        let pair = scan(|g, t, x| 0.3 * x[0][at(g, t)] * x[1][at(g, t)], 1);
        assert_eq!(kinds(&pair), vec![("pair".to_string(), vec![0, 1])]);
        let lag = scan(
            |g, t, x| {
                if t >= 2 {
                    0.3 * x[2][at(g, t - 2)]
                } else {
                    0.0
                }
            },
            2,
        );
        assert_eq!(kinds(&lag), vec![("lag".to_string(), vec![2])]);
        assert_eq!(lag["findings"][0]["lag"], 2);
        for seed in 0..12 {
            let shift = scan(|g, t, _| if g == 3 && t >= 70 { -1.2 } else { 0.0 }, seed);
            assert_eq!(kinds(&shift), vec![("group shift".to_string(), vec![])]);
            let event = &shift["findings"][0]["detail"]["events"][0];
            assert!(event["groups"].as_array().unwrap().contains(&json!(3)));
            assert!((event["time"].as_i64().unwrap() - 70).abs() <= 4);
        }
    }

    #[test]
    fn a_shift_that_ends_is_found_with_both_dates() {
        for seed in 0..12 {
            let found = scan(
                |g, t, _| {
                    if (g == 3 || g == 8) && (40..65).contains(&t) {
                        -0.8
                    } else {
                        0.0
                    }
                },
                seed,
            );
            assert_eq!(
                kinds(&found),
                vec![("group episode".to_string(), vec![])],
                "seed {seed}"
            );
            let event = &found["findings"][0]["detail"]["events"][0];
            // Another group joins now and then: each may, at three standard errors.
            let groups = event["groups"].as_array().unwrap();
            assert!(groups.contains(&json!(3)) && groups.contains(&json!(8)));
            assert!(groups.len() <= 3, "seed {seed}: {groups:?}");
            assert!((event["time"].as_i64().unwrap() - 40).abs() <= 3);
            assert!((event["until"].as_i64().unwrap() - 65).abs() <= 3);
        }
    }

    #[test]
    fn a_shift_near_the_end_is_not_called_temporary() {
        for seed in 0..12 {
            let found = scan(|g, t, _| if g == 3 && t >= 85 { -1.0 } else { 0.0 }, seed);
            assert_eq!(kinds(&found), vec![("group shift".to_string(), vec![])]);
        }
    }

    #[test]
    fn a_slope_of_one_class_on_one_kind_of_day_is_found() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let n = GROUPS * STEPS;
        let time: Vec<i64> = (0..n).map(|i| (i % STEPS) as i64).collect();
        let group: Vec<u32> = (0..n).map(|i| (i / STEPS) as u32).collect();
        let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let zone: Vec<f64> = group.iter().map(|&g| (g % 3) as f64).collect();
        let day: Vec<f64> = time.iter().map(|&t| f64::from(t % 7 >= 5)).collect();
        let residual: Vec<f64> = (0..n)
            .map(|i| {
                let here = f64::from(zone[i] == 1.0 && day[i] == 1.0);
                0.5 * here * x[i] + 0.4 * normal(&mut rng)
            })
            .collect();
        let column = |values: Vec<f64>, levels| ScanColumn {
            values,
            levels,
            lag: false,
            is_time: false,
        };
        let found = residual_scan(
            &residual,
            &[column(x, 0), column(zone, 3), column(day, 2)],
            Some((&group, GROUPS)),
            Some(&time),
            &ScanOptions {
                max_lag: 0,
                max_event_lag: 30,
                threshold: 3.5,
                max_findings: 6,
                seed: 0,
                relative: false,
            },
        )
        .unwrap();
        assert_eq!(
            kinds(&found),
            vec![("slope by two factors".to_string(), vec![0, 1, 2])]
        );
    }

    #[test]
    fn the_interval_tail_matches_its_simulation() {
        // Share of pure-noise series whose best interval exceeds the 5% value.
        let (rows, runs) = (200usize, 1000);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let slot: Vec<usize> = (0..rows).collect();
        let blocks = Blocks {
            of: vec![0; rows],
            count: 1,
        };
        let mut above = 0;
        for _ in 0..runs {
            let value: Vec<f64> = (0..rows).map(|_| normal(&mut rng)).collect();
            let series = Series {
                value: &value,
                slot: &slot,
                block: &blocks,
                times: rows,
                threshold: 3.5,
            };
            let fall = series.best_interval(&[series.running(&slot, None)]).1;
            above += usize::from(after_interval_search(fall.sqrt(), rows, 1, 1) > 1.645);
        }
        let share = above as f64 / runs as f64;
        assert!((0.02..=0.08).contains(&share), "share {share}");
    }

    #[test]
    fn noise_gives_no_finding() {
        for seed in 0..10 {
            assert!(kinds(&scan(|_, _, _| 0.0, seed)).is_empty(), "seed {seed}");
        }
    }

    #[test]
    fn the_spread_of_a_skewed_outcome_is_found() {
        let n = 5000;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let x: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..n).map(|_| normal(&mut rng)).collect())
            .collect();
        // exp(s z - s^2 / 2) has mean 1 and a spread that grows with s.
        let residual: Vec<f64> = (0..n)
            .map(|i| {
                let s = 0.8 * (0.15 * x[2][i]).exp();
                (s * normal(&mut rng) - s * s / 2.0).exp() - 1.0
            })
            .collect();
        let columns: Vec<ScanColumn> = x
            .into_iter()
            .map(|values| ScanColumn {
                values,
                levels: 0,
                lag: false,
                is_time: false,
            })
            .collect();
        let drivers = |relative: bool| -> Vec<u64> {
            let options = ScanOptions {
                max_lag: 0,
                max_event_lag: 0,
                threshold: 3.5,
                max_findings: 6,
                seed: 0,
                relative,
            };
            let found = residual_scan(&residual, &columns, None, None, &options).unwrap();
            let spread = found["spread"].as_array().unwrap();
            spread
                .iter()
                .map(|row| row["columns"][0].as_u64().unwrap())
                .collect()
        };
        assert_eq!(drivers(true), vec![2]);
        assert!(drivers(false).is_empty());
    }
}
