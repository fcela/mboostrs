//! Out-of-fold selection on the Gaussian Gram route.
//!
//! Under [`SelectionRule::Oob`](crate::control::SelectionRule::Oob) and
//! [`SelectionRule::Cv`](crate::control::SelectionRule::Cv) the general route
//! (see `oof_selection`) fits every candidate to each fold path's gradient on
//! the fold complement and predicts the fold's rows: two passes over the
//! design per candidate, fold and step. For squared-error loss every
//! quantity those passes produce is a linear function of the residual, and
//! the residual of every path moves by a known linear update, so the passes
//! can be replaced by small cross-product updates, as the in-sample Gram
//! route (`gaussian_gram.rs`) does for one path.
//!
//! # Algebra
//!
//! Notation. `W` is the diagonal of fit weights, `F_k` the rows of fold `k`,
//! `H_k` the weights on `F_k` and zero elsewhere, and `C_k = W - H_k` the
//! complement weights. `X_j` is learner `j`'s design (`n x p_j`) and `P_j`
//! its penalty. Fold path `k` has residual `u_k = y - f_k`; the Gaussian
//! negative gradient is the residual.
//!
//! The quantities kept per fold path `k` and learner `j` are
//!
//! ```text
//! c_jk = X_j' C_k u_k        complement projection    (p_j)
//! d_jk = X_j' H_k u_k        held-out projection      (p_j)
//! e_k  = u_k' H_k u_k        held-out residual sum of squares
//! ```
//!
//! and, fixed for the whole fit,
//!
//! ```text
//! M_jk = X_j' H_k X_j        held-out Gram            (p_j x p_j)
//! A_jk = X_j' C_k X_j + P_j  complement normal matrix, factorized once
//! ```
//!
//! *Scoring.* Candidate `j`'s fit to `u_k` on the complement is
//! `b = A_jk^{-1} c_jk`, and its weighted squared error on the fold's rows is
//!
//! ```text
//! sum_{i in F_k} w_i (u_ki - x_ji' b)^2 = e_k - 2 b' d_jk + b' M_jk b,
//! ```
//!
//! which needs one cached solve and one `p_j x p_j` product, and no row.
//!
//! *Update.* When learner `s` is selected with step `nu`, fold path `k`
//! moves by its complement fit, `u_k <- u_k - nu X_s b_sk`. Then
//!
//! ```text
//! c_jk <- c_jk - nu (X_j' W X_s - X_j' H_k X_s) b_sk
//! d_jk <- d_jk - nu  X_j' H_k X_s b_sk
//! e_k  <- e_k - 2 nu b_sk' d_sk + nu^2 b_sk' M_sk b_sk     (d_sk before its update)
//! ```
//!
//! for every learner `j`. The model itself moves by the full-data fit
//! `b_s = (X_s' W X_s + P_s)^{-1} r_s` with `r_j = X_j' W u`, so
//! `r_j <- r_j - nu X_j' W X_s b_s`, and its risk
//! `u'Wu <- u'Wu - 2 nu b_s' r_s + nu^2 b_s' X_s'WX_s b_s` (as on the
//! in-sample route).
//!
//! The update reads one cached *column* per selected learner: the stacked
//! blocks `G_s = [X_j' W X_s]_j` (`P x p_s`, `P = sum_j p_j`) and, per fold,
//! `F_ks = [X_j' H_k X_s]_j`. Because rows of zero weight contribute nothing,
//! `G_s = sum_k F_ks`, so one pass over the rows, grouped by fold, gives all
//! `K + 1` matrices. A column is computed the first time its learner is
//! selected and kept. The `K + 1` products with `G_s` (one complement fit
//! per fold path and the full-data fit) are one matrix product with `K + 1`
//! right-hand sides, so `G_s` is read once per step.
//!
//! The complement normal matrices come from the same fold blocks:
//! `X_j' C_k X_j = sum_{k' != k} X_j' H_k' X_j`, so their setup is one pass
//! over the rows per learner, against `K` passes for refactorizing each
//! learner on every complement.
//!
//! # Cost and memory
//!
//! Per step: scoring costs about `3 p_j^2` per candidate and scored fold, the
//! update `(K + 1) P p_s` plus `K` products of `P x p_s`. Neither touches the
//! `n` rows. A newly selected learner's column costs one pass of
//! `n P p_s`, and the setup one pass of `n sum_j p_j^2`.
//!
//! The cache is `K` held-out Grams and `K` complement factors per learner
//! (`2 K sum_j p_j^2` values) plus `(K + 1) P p_s` values per selected
//! learner, at most `(K + 1) P^2` when every learner is selected. The route
//! runs only when that worst case is within
//! [`OOF_GRAM_CACHE_BUDGET_BYTES`]; otherwise the fit runs on the general
//! route and the execution report says why.

use super::*;
use crate::linalg::{CsrMatrix, GramSolver};
use crate::oof_selection::SelectionFolds;
use faer::Mat;
use rayon::prelude::*;
use std::borrow::Cow;

/// Largest cache, in bytes, the out-of-fold Gram route may hold when every
/// learner is selected. Beyond it the fit runs on the general route. At
/// 1 GiB, five folds admit about 4,700 coefficients in total.
pub(crate) const OOF_GRAM_CACHE_BUDGET_BYTES: usize = 1 << 30;

/// Rows gathered per block when accumulating fold cross-products.
const ROW_CHUNK: usize = 2048;

/// Floating-point operations below which a per-step phase runs serially:
/// below this the Rayon dispatch costs more than the work.
const PARALLEL_MIN_FLOPS: usize = 1 << 16;

/// What the route did: a fitted path, or the reason it declined.
pub(crate) enum OofGramOutcome {
    Fitted(Box<BoostingPath>),
    Declined(FallbackReason),
}

/// Bytes of the cache when every one of the learners (with `widths`
/// coefficients each) is selected under `k` folds.
pub(crate) fn oof_gram_worst_case_bytes(widths: &[usize], k: usize) -> usize {
    let total: usize = widths.iter().sum();
    let squares: usize = widths.iter().map(|&p| p * p).sum();
    let values = (k + 1)
        .saturating_mul(total)
        .saturating_mul(total)
        .saturating_add((2 * k).saturating_mul(squares));
    values.saturating_mul(std::mem::size_of::<f64>())
}

/// Full-data solve of a learner, borrowed from the prepared learner.
enum FullSolve<'a> {
    Scalar(f64),
    Block(&'a GramSolver),
}

/// Penalty of a learner, borrowed from the prepared learner.
enum Penalty<'a> {
    Scalar(f64),
    Block(&'a Array2<f64>),
}

/// The complement solve of a learner on one fold.
enum CompSolve {
    Scalar(f64),
    Block(GramSolver),
}

impl CompSolve {
    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            // As `ScalarBols::fit_step_ref`: a zero denominator gives a zero
            // coefficient.
            CompSolve::Scalar(d) => out[0] = if *d > 0.0 { rhs[0] / d } else { 0.0 },
            CompSolve::Block(solver) => solver.solve_into_slice(rhs, out),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            CompSolve::Scalar(_) => std::mem::size_of::<f64>(),
            CompSolve::Block(solver) => solver.cached_factor_bytes(),
        }
    }
}

/// A square held-out Gram, dense row-major or an exact CSR copy when sparse
/// (the banded Gram of an uncentered B-spline basis).
enum SquareBlock {
    Dense(Vec<f64>, usize),
    Sparse(CsrMatrix),
}

impl SquareBlock {
    fn new(dense: Vec<f64>, p: usize) -> Self {
        let view = ndarray::ArrayView2::from_shape((p, p), &dense).expect("square block");
        match CsrMatrix::try_from_dense(view) {
            Some(csr) => SquareBlock::Sparse(csr),
            None => SquareBlock::Dense(dense, p),
        }
    }

    /// `x' B x`, with `scratch` of length at least `p`.
    fn quad(&self, x: &[f64], scratch: &mut [f64]) -> f64 {
        match self {
            SquareBlock::Dense(values, p) => {
                let product = &mut scratch[..*p];
                mat_vec(values, x, product);
                dot(x, product)
            }
            SquareBlock::Sparse(csr) => {
                let mut total = 0.0;
                for (row, &xr) in x.iter().enumerate().take(csr.dims.0) {
                    let mut dot = 0.0;
                    for entry in csr.offsets[row]..csr.offsets[row + 1] {
                        dot += csr.values[entry] * x[csr.columns[entry]];
                    }
                    total += xr * dot;
                }
                total
            }
        }
    }

    fn to_dense(&self) -> Cow<'_, [f64]> {
        match self {
            SquareBlock::Dense(values, _) => Cow::Borrowed(values),
            SquareBlock::Sparse(csr) => Cow::Owned(csr.to_dense().into_raw_vec_and_offset().0),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            SquareBlock::Dense(values, _) => values.len() * std::mem::size_of::<f64>(),
            SquareBlock::Sparse(csr) => csr.byte_size(),
        }
    }
}

/// One linear learner as the route reads it.
struct Linear<'a> {
    /// Design, column-major `n x p`.
    columns: Cow<'a, [f64]>,
    p: usize,
    /// First position of this learner in the stacked `P` vectors.
    offset: usize,
    full: FullSolve<'a>,
    penalty: Penalty<'a>,
}

impl Linear<'_> {
    fn column(&self, n: usize, c: usize) -> &[f64] {
        &self.columns[c * n..(c + 1) * n]
    }
}

/// The cached column of a selected learner `s`: `full = [X_j' W X_s]_j` and
/// `folds[k] = [X_j' H_k X_s]_j`, each `P x p_s` row-major.
struct Column {
    full: Vec<f64>,
    folds: Vec<Vec<f64>>,
}

impl Column {
    fn bytes(&self) -> usize {
        (self.full.len() + self.folds.iter().map(Vec::len).sum::<usize>())
            * std::mem::size_of::<f64>()
    }
}

/// The state of one fold path.
struct FoldPath {
    /// `c_jk` stacked over learners.
    comp: Vec<f64>,
    /// `d_jk` stacked over learners.
    held: Vec<f64>,
    /// `e_k`.
    held_sse: f64,
    /// `F_ks b_sk`, scratch of length `P`.
    prod: Vec<f64>,
}

/// `sum_{i in rows} w_i a_i b_i'` (`pa x pb`, row-major) for column-major
/// designs `a` (`n x pa`) and `b` (`n x pb`).
fn rows_cross_gram(
    a: &Linear<'_>,
    b: &Linear<'_>,
    n: usize,
    weights: &[f64],
    rows: &[usize],
) -> Vec<f64> {
    let (pa, pb) = (a.p, b.p);
    let mut acc = Mat::<f64>::zeros(pa, pb);
    let chunk_len = ROW_CHUNK.min(rows.len().max(1));
    let mut left = Mat::<f64>::zeros(chunk_len, pa);
    let mut right = Mat::<f64>::zeros(chunk_len, pb);
    for chunk in rows.chunks(ROW_CHUNK) {
        let m = chunk.len();
        for c in 0..pa {
            let src = a.column(n, c);
            let dst = &mut left.col_as_slice_mut(c)[..m];
            for (slot, &i) in dst.iter_mut().zip(chunk) {
                *slot = weights[i] * src[i];
            }
        }
        for c in 0..pb {
            let src = b.column(n, c);
            let dst = &mut right.col_as_slice_mut(c)[..m];
            for (slot, &i) in dst.iter_mut().zip(chunk) {
                *slot = src[i];
            }
        }
        faer::linalg::matmul::matmul(
            acc.as_mut(),
            left.as_ref().subrows(0, m).transpose(),
            right.as_ref().subrows(0, m),
            Some(1.0),
            1.0,
            faer::Parallelism::None,
        );
    }
    let mut out = vec![0.0; pa * pb];
    for r in 0..pa {
        for c in 0..pb {
            out[r * pb + c] = acc.read(r, c);
        }
    }
    out
}

/// `out = A x` for a row-major `out.len() x x.len()` matrix `a`.
fn mat_vec(a: &[f64], x: &[f64], out: &mut [f64]) {
    let (rows, cols) = (out.len(), x.len());
    let a = faer::mat::from_row_major_slice::<f64, usize, usize>(a, rows, cols);
    let x = faer::mat::from_column_major_slice::<f64, usize, usize>(x, cols, 1);
    let mut out = faer::mat::from_column_major_slice_mut::<f64, usize, usize>(out, rows, 1);
    faer::linalg::matmul::matmul(&mut out, a, x, None, 1.0, faer::Parallelism::None);
}

/// `a' b`, accumulated in four lanes.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 4];
    let (a4, a_rest) = a.as_chunks::<4>();
    let (b4, b_rest) = b[..a.len()].as_chunks::<4>();
    for (x, y) in a4.iter().zip(b4) {
        for lane in 0..4 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(&x, &y)| x * y).sum();
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest
}

/// Faer parallelism for a product inside or outside the Rayon pool: none
/// inside a worker (the caller already runs in parallel), the crate default
/// outside.
fn product_parallelism() -> faer::Parallelism<'static> {
    if rayon::current_thread_index().is_some() {
        faer::Parallelism::None
    } else {
        crate::linalg::faer_parallelism()
    }
}

/// Fit a Gaussian path with out-of-fold selection from cached
/// cross-products, starting the model and every fold path at `offset`. See
/// the module documentation for the algebra.
///
/// The caller has checked the in-sample Gram route's preconditions other
/// than the selection rule: a squared-error family, in-bag risk, no
/// increment storage, no component subsampling, a scalar offset and a cold
/// start. The route declines (and the caller runs the general route) when a
/// learner is not scalar or block `bols`, a learner's weights are not the
/// fit's, the worst-case cache would exceed `budget_bytes`, or a
/// score or the risk becomes non-finite.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fit_gaussian_gram_oof(
    learners: &[PreparedLearner],
    y: ArrayView1<f64>,
    weights: ArrayView1<f64>,
    control: &BoostControl,
    offset: f64,
    folds: &SelectionFolds,
    budget_bytes: usize,
    collect_report: bool,
    store_coefs: bool,
    store_risk: bool,
) -> OofGramOutcome {
    use crate::learners::PreparedLearner as PL;
    let timing_enabled = collect_report && control.instrumentation != InstrumentationLevel::Off;
    let started = timing_enabled.then(Instant::now);
    let n = y.len();
    let k_folds = folds.k();
    let w_owned;
    let w: &[f64] = match weights.as_slice() {
        Some(slice) => slice,
        None => {
            w_owned = weights.to_vec();
            &w_owned
        }
    };
    let same_weights = |stored: &Array1<f64>| {
        stored.len() == n
            && stored
                .iter()
                .zip(w)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
    };

    // The learners, as column-major designs with their solves and penalties.
    let mut linear: Vec<Linear<'_>> = Vec::with_capacity(learners.len());
    let mut offset_p = 0usize;
    for learner in learners {
        let item = match learner {
            PL::ScalarBols {
                design,
                weights: stored,
                scalar_denom,
                penalty,
                ..
            } => {
                if !same_weights(stored) {
                    return OofGramOutcome::Declined(FallbackReason::UnsupportedLearnerForGram);
                }
                Linear {
                    columns: match design.as_slice() {
                        Some(slice) => Cow::Borrowed(slice),
                        None => Cow::Owned(design.to_vec()),
                    },
                    p: 1,
                    offset: offset_p,
                    full: FullSolve::Scalar(*scalar_denom),
                    penalty: Penalty::Scalar(*penalty),
                }
            }
            PL::BlockBols {
                design,
                weights: stored,
                solver,
                penalty,
                ..
            } => {
                if !same_weights(stored) {
                    return OofGramOutcome::Declined(FallbackReason::UnsupportedLearnerForGram);
                }
                let columns = if design.t().is_standard_layout() {
                    Cow::Borrowed(
                        design
                            .as_slice_memory_order()
                            .expect("a column-major design is contiguous"),
                    )
                } else {
                    Cow::Owned(design.t().iter().copied().collect())
                };
                Linear {
                    columns,
                    p: design.ncols(),
                    offset: offset_p,
                    full: FullSolve::Block(solver),
                    penalty: Penalty::Block(penalty),
                }
            }
            // Trees, monotone splines and the other learners have no
            // out-of-fold Gram form here.
            _ => return OofGramOutcome::Declined(FallbackReason::UnsupportedLearnerForGram),
        };
        offset_p += item.p;
        linear.push(item);
    }
    let l = linear.len();
    let total_p = offset_p;
    if l == 0 || total_p == 0 {
        return OofGramOutcome::Declined(FallbackReason::UnsupportedLearnerForGram);
    }
    let widths: Vec<usize> = linear.iter().map(|lr| lr.p).collect();
    if oof_gram_worst_case_bytes(&widths, k_folds) > budget_bytes {
        return OofGramOutcome::Declined(FallbackReason::OutOfFoldGramOverBudget);
    }
    let max_p = widths.iter().copied().max().unwrap_or(0);
    let fold_rows: Vec<&[usize]> = (0..k_folds).map(|k| folds.rows(k)).collect();

    // Held-out Grams `X_j' H_k X_j`, one pass over the rows per learner.
    let cross_started = timing_enabled.then(Instant::now);
    let tasks: Vec<(usize, usize)> = (0..l)
        .flat_map(|j| (0..k_folds).map(move |k| (j, k)))
        .collect();
    let fold_grams: Vec<Vec<f64>> = tasks
        .par_iter()
        .map(|&(j, k)| rows_cross_gram(&linear[j], &linear[j], n, w, fold_rows[k]))
        .collect();
    // Complement factorizations `sum_{k' != k} X_j' H_k' X_j + P_j`.
    let comp_solvers: Vec<Option<CompSolve>> = tasks
        .par_iter()
        .map(|&(j, k)| {
            let p = linear[j].p;
            let mut gram = vec![0.0; p * p];
            for other in (0..k_folds).filter(|&other| other != k) {
                for (slot, &v) in gram.iter_mut().zip(&fold_grams[j * k_folds + other]) {
                    *slot += v;
                }
            }
            match linear[j].penalty {
                Penalty::Scalar(lambda) => Some(CompSolve::Scalar(gram[0] + lambda)),
                Penalty::Block(penalty) => {
                    let mut a = Array2::from_shape_vec((p, p), gram).expect("square gram");
                    a += penalty;
                    GramSolver::try_new(&a).ok().map(CompSolve::Block)
                }
            }
        })
        .collect();
    let Some(comp_solvers) = comp_solvers.into_iter().collect::<Option<Vec<CompSolve>>>() else {
        return OofGramOutcome::Declined(FallbackReason::UnsupportedLearnerForGram);
    };
    let held_grams: Vec<SquareBlock> = fold_grams
        .into_par_iter()
        .zip(tasks.par_iter())
        .map(|(gram, &(j, _))| SquareBlock::new(gram, linear[j].p))
        .collect();
    let mut cross_gram_ns = cross_started.map(|t| t.elapsed().as_nanos() as u64);

    // The starting residual, shared by the model and every fold path.
    let u0: Vec<f64> = y.iter().map(|&yi| yi - offset).collect();
    let wu0: Vec<f64> = u0.iter().zip(w).map(|(&u, &wi)| wi * u).collect();
    let mut wu2: f64 = u0.iter().zip(&wu0).map(|(&u, &wu)| u * wu).sum();
    // Per-fold projections `X_j' H_k u0`, stacked: `partial[k][P]`.
    let per_learner: Vec<Vec<Vec<f64>>> = linear
        .par_iter()
        .map(|lr| {
            fold_rows
                .iter()
                .map(|rows| {
                    (0..lr.p)
                        .map(|c| {
                            let col = lr.column(n, c);
                            rows.iter().map(|&i| wu0[i] * col[i]).sum()
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut partial = vec![vec![0.0; total_p]; k_folds];
    for (lr, by_fold) in linear.iter().zip(&per_learner) {
        for (k, values) in by_fold.iter().enumerate() {
            partial[k][lr.offset..lr.offset + lr.p].copy_from_slice(values);
        }
    }
    drop(per_learner);
    let mut rhs = vec![0.0; total_p];
    for values in &partial {
        for (slot, &v) in rhs.iter_mut().zip(values) {
            *slot += v;
        }
    }
    let mut paths: Vec<FoldPath> = (0..k_folds)
        .map(|k| {
            let mut comp = vec![0.0; total_p];
            for (other, values) in partial.iter().enumerate() {
                if other != k {
                    for (slot, &v) in comp.iter_mut().zip(values) {
                        *slot += v;
                    }
                }
            }
            FoldPath {
                comp,
                held: partial[k].clone(),
                held_sse: fold_rows[k].iter().map(|&i| wu0[i] * u0[i]).sum(),
                prod: vec![0.0; total_p],
            }
        })
        .collect();
    drop(partial);

    let nu = control.nu;
    let mstop = control.mstop as usize;
    let mut selected = Vec::with_capacity(mstop);
    let mut coefs: Vec<Vec<f64>> = if store_coefs {
        Vec::with_capacity(mstop)
    } else {
        Vec::new()
    };
    let mut risk = if store_risk {
        Vec::with_capacity(mstop + 1)
    } else {
        Vec::new()
    };
    if store_risk {
        risk.push(wu2);
    }
    let mut selection_fold: Vec<Option<usize>> = Vec::with_capacity(mstop);
    let mut selection_criterion: Vec<f64> = Vec::with_capacity(mstop);
    let mut columns: Vec<Option<Column>> = (0..l).map(|_| None).collect();
    let mut tie_selection_count = 0usize;
    let mut losses = vec![0.0f64; l];
    // `B = [b_s1 .. b_sK, b_s]` (column-major `p_s x (K + 1)`) and
    // `T = G_s B` (column-major `P x (K + 1)`).
    let mut betas = vec![0.0f64; max_p * (k_folds + 1)];
    let mut products = vec![0.0f64; total_p * (k_folds + 1)];
    let score_flops_per_fold: usize = widths.iter().map(|&p| 3 * p * p).sum();
    let setup_ns = started.map(|t| t.elapsed().as_nanos() as u64);
    let iteration_started = timing_enabled.then(Instant::now);

    for iteration in 0..mstop {
        let step = folds.step(iteration as u64);
        // Score every candidate on the step's folds.
        let score = |scratch: &mut Vec<f64>, k: usize, j: usize| -> f64 {
            let lr = &linear[j];
            let path = &paths[k];
            let range = lr.offset..lr.offset + lr.p;
            let (beta, product) = scratch.split_at_mut(max_p);
            let beta = &mut beta[..lr.p];
            comp_solvers[j * k_folds + k].solve(&path.comp[range.clone()], beta);
            path.held_sse - 2.0 * dot(beta, &path.held[range])
                + held_grams[j * k_folds + k].quad(beta, product)
        };
        if step.folds.len() * score_flops_per_fold >= PARALLEL_MIN_FLOPS {
            let pairs: Vec<(usize, usize)> = step
                .folds
                .iter()
                .flat_map(|&k| (0..l).map(move |j| (k, j)))
                .collect();
            let by_pair: Vec<f64> = pairs
                .par_iter()
                .map_init(
                    || vec![0.0f64; 2 * max_p],
                    |scratch, &(k, j)| score(scratch, k, j),
                )
                .collect();
            losses.fill(0.0);
            for fold_losses in by_pair.chunks_exact(l) {
                for (total, &v) in losses.iter_mut().zip(fold_losses) {
                    *total += v;
                }
            }
        } else {
            let mut scratch = vec![0.0f64; 2 * max_p];
            losses.fill(0.0);
            for &k in step.folds {
                for (j, total) in losses.iter_mut().enumerate() {
                    *total += score(&mut scratch, k, j);
                }
            }
        }
        let mut best = 0usize;
        let mut best_loss = f64::INFINITY;
        let mut multiplicity = 0usize;
        for (j, &loss) in losses.iter().enumerate() {
            let loss = if loss.is_finite() {
                loss
            } else {
                f64::INFINITY
            };
            observe_candidate(j, loss, &mut best, &mut best_loss, &mut multiplicity);
        }
        if !best_loss.is_finite() {
            // The general route reports the iteration in a typed error.
            return OofGramOutcome::Declined(FallbackReason::SelectionIsNotInbag);
        }
        if collect_report {
            tie_selection_count += usize::from(multiplicity > 1);
        }
        let s = best;
        let (s_off, p_s) = (linear[s].offset, linear[s].p);

        // The winner's column, computed on its first selection.
        if columns[s].is_none() {
            let column_started = timing_enabled.then(Instant::now);
            columns[s] = Some(build_column(
                &linear,
                &columns,
                &held_grams,
                s,
                n,
                w,
                &fold_rows,
            ));
            if let (Some(ns), Some(t)) = (cross_gram_ns.as_mut(), column_started) {
                *ns += t.elapsed().as_nanos() as u64;
            }
        }
        let column = columns[s].as_ref().expect("column just built");

        // B: each fold path's complement fit and the full-data fit.
        let betas = &mut betas[..p_s * (k_folds + 1)];
        for (k, path) in paths.iter().enumerate() {
            comp_solvers[s * k_folds + k].solve(
                &path.comp[s_off..s_off + p_s],
                &mut betas[k * p_s..(k + 1) * p_s],
            );
        }
        {
            let full_beta = &mut betas[k_folds * p_s..];
            let full_rhs = &rhs[s_off..s_off + p_s];
            match linear[s].full {
                FullSolve::Scalar(d) => full_beta[0] = if d > 0.0 { full_rhs[0] / d } else { 0.0 },
                FullSolve::Block(solver) => solver.solve_into_slice(full_rhs, full_beta),
            }
        }
        // T = G_s B, one read of G_s for all K + 1 right-hand sides.
        {
            let g =
                faer::mat::from_row_major_slice::<f64, usize, usize>(&column.full, total_p, p_s);
            let b =
                faer::mat::from_column_major_slice::<f64, usize, usize>(betas, p_s, k_folds + 1);
            let mut t = faer::mat::from_column_major_slice_mut::<f64, usize, usize>(
                &mut products,
                total_p,
                k_folds + 1,
            );
            let parallelism = if total_p * p_s * (k_folds + 1) >= 8 * PARALLEL_MIN_FLOPS {
                product_parallelism()
            } else {
                faer::Parallelism::None
            };
            faer::linalg::matmul::matmul(&mut t, g, b, None, 1.0, parallelism);
        }

        // The model: r <- r - nu G_s b_s, and its risk.
        let betas: &[f64] = betas;
        let full_beta = &betas[k_folds * p_s..];
        let full_t = &products[k_folds * total_p..];
        wu2 = wu2 - 2.0 * nu * dot(full_beta, &rhs[s_off..s_off + p_s])
            + nu * nu * dot(full_beta, &full_t[s_off..s_off + p_s]);
        for (slot, &v) in rhs.iter_mut().zip(full_t) {
            *slot -= nu * v;
        }

        // The fold paths.
        let advance = |(k, path): (usize, &mut FoldPath)| {
            let beta = &betas[k * p_s..(k + 1) * p_s];
            mat_vec(&column.folds[k], beta, &mut path.prod);
            let held_s = &path.held[s_off..s_off + p_s];
            path.held_sse = path.held_sse - 2.0 * nu * dot(beta, held_s)
                + nu * nu * dot(beta, &path.prod[s_off..s_off + p_s]);
            let full_t = &products[k * total_p..(k + 1) * total_p];
            for ((c, d), (&g, &h)) in path
                .comp
                .iter_mut()
                .zip(path.held.iter_mut())
                .zip(full_t.iter().zip(&path.prod))
            {
                *c -= nu * (g - h);
                *d -= nu * h;
            }
        };
        if k_folds * total_p * p_s >= PARALLEL_MIN_FLOPS {
            paths.par_iter_mut().enumerate().for_each(advance);
        } else {
            paths.iter_mut().enumerate().for_each(advance);
        }

        selected.push(s);
        if store_coefs {
            coefs.push(full_beta.to_vec());
        }
        selection_fold.push(step.fold);
        selection_criterion.push(best_loss);
        if store_risk {
            if !wu2.is_finite() {
                return OofGramOutcome::Declined(FallbackReason::SelectionIsNotInbag);
            }
            risk.push(wu2);
        }
    }
    let iteration_ns = iteration_started.map(|t| t.elapsed().as_nanos() as u64);

    // Fitted values: offset plus each learner's design times its summed
    // coefficients.
    let reconstruction_started = (timing_enabled && store_coefs).then(Instant::now);
    let fitted = if store_coefs {
        let mut totals = vec![0.0f64; total_p];
        for (&s, c) in selected.iter().zip(&coefs) {
            let off = linear[s].offset;
            for (slot, &v) in totals[off..off + c.len()].iter_mut().zip(c) {
                *slot += nu * v;
            }
        }
        let mut fitted = Array1::from_elem(n, offset);
        let out = fitted.as_slice_mut().expect("fitted contiguous");
        for lr in &linear {
            for c in 0..lr.p {
                let coef = totals[lr.offset + c];
                if coef != 0.0 {
                    for (slot, &x) in out.iter_mut().zip(lr.column(n, c)) {
                        *slot += coef * x;
                    }
                }
            }
        }
        fitted
    } else {
        Array1::zeros(0)
    };
    let reconstruction_ns = reconstruction_started.map(|t| t.elapsed().as_nanos() as u64);

    let cache_bytes = columns.iter().flatten().map(Column::bytes).sum::<usize>()
        + held_grams.iter().map(SquareBlock::bytes).sum::<usize>()
        + comp_solvers.iter().map(CompSolve::bytes).sum::<usize>();
    OofGramOutcome::Fitted(Box::new(BoostingPath {
        report: if collect_report {
            FitReport {
                tie_selection_count,
                setup_ns,
                cross_gram_ns,
                iteration_ns,
                reconstruction_ns,
                gram_cache_bytes: cache_bytes,
                ..FitReport::default()
            }
        } else {
            FitReport::default()
        },
        offset,
        selected,
        coefs,
        risk,
        // As on the in-sample Gram route there is no length-n residual; a
        // continuation takes the general route.
        residual: Array1::zeros(0),
        selection_fold,
        selection_criterion,
        fitted,
        increments: Vec::new(),
        nuisance_path: Vec::new(),
        nuisance_vec_path: Vec::new(),
        nuisance_vec: Vec::new(),
    }))
}

/// The column of learner `s`: `[X_j' H_k X_s]_j` for every fold and their
/// sum over folds. Blocks with a learner whose column is already cached are
/// transposes of that column's blocks; the diagonal block is the held-out
/// Gram already computed; the rest take one pass over the rows.
fn build_column(
    linear: &[Linear<'_>],
    columns: &[Option<Column>],
    held_grams: &[SquareBlock],
    s: usize,
    n: usize,
    w: &[f64],
    fold_rows: &[&[usize]],
) -> Column {
    let k_folds = fold_rows.len();
    let total_p: usize = linear.iter().map(|lr| lr.p).sum();
    let p_s = linear[s].p;
    let (s_off, l) = (linear[s].offset, linear.len());
    let tasks: Vec<(usize, usize)> = (0..l)
        .flat_map(|j| (0..k_folds).map(move |k| (j, k)))
        .collect();
    // Block `X_j' H_k X_s`, `p_j x p_s` row-major.
    let blocks: Vec<Vec<f64>> = tasks
        .par_iter()
        .map(|&(j, k)| {
            let p_j = linear[j].p;
            if j == s {
                held_grams[s * k_folds + k].to_dense().into_owned()
            } else if let Some(other) = columns[j].as_ref() {
                // `other.folds[k]` holds `X_i' H_k X_j` stacked over `i`;
                // its rows for `s` are `X_s' H_k X_j` (`p_s x p_j`).
                let source = &other.folds[k][s_off * p_j..(s_off + p_s) * p_j];
                let mut block = vec![0.0; p_j * p_s];
                for r in 0..p_s {
                    for c in 0..p_j {
                        block[c * p_s + r] = source[r * p_j + c];
                    }
                }
                block
            } else {
                rows_cross_gram(&linear[j], &linear[s], n, w, fold_rows[k])
            }
        })
        .collect();
    let mut folds = vec![vec![0.0f64; total_p * p_s]; k_folds];
    for (&(j, k), block) in tasks.iter().zip(&blocks) {
        let off = linear[j].offset;
        folds[k][off * p_s..(off + linear[j].p) * p_s].copy_from_slice(block);
    }
    let mut full = vec![0.0f64; total_p * p_s];
    for fold in &folds {
        for (slot, &v) in full.iter_mut().zip(fold) {
            *slot += v;
        }
    }
    Column { full, folds }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::SelectionRule;
    use crate::learners::{
        prepare_bbs, prepare_block_bols, prepare_bspatial, prepare_btree, prepare_scalar_bols,
    };
    use crate::Gaussian;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// A mixed specification: a scalar `bols`, a factor `bols` (treatment
    /// dummies with an intercept), an uncentered and a centered `bbs`, and
    /// an uncentered and a centered tensor surface.
    fn problem(n: usize, weights: &Array1<f64>, seed: u64) -> (Vec<PreparedLearner>, Array1<f64>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let x1 = Array1::from_shape_fn(n, |_| rng.random::<f64>());
        let x2 = Array1::from_shape_fn(n, |_| rng.random::<f64>());
        let x3 = Array1::from_shape_fn(n, |_| rng.random::<f64>());
        let group: Vec<usize> = (0..n).map(|_| rng.random_range(0..4usize)).collect();
        let y = Array1::from_shape_fn(n, |i| {
            (2.0 * std::f64::consts::PI * x1[i]).sin()
                + 0.5 * x2[i] * x3[i]
                + 0.3 * group[i] as f64
                + (rng.random::<f64>() - 0.5) * 1.5
        });
        let factor = Array2::from_shape_fn(
            (n, 4),
            |(i, c)| {
                if c == 0 || group[i] == c {
                    1.0
                } else {
                    0.0
                }
            },
        );
        let w = weights.view();
        let learners = vec![
            prepare_scalar_bols(x3.view(), w, 0.0, true, "x3", None),
            prepare_block_bols(factor, w, Array2::zeros((4, 4)), false, "group"),
            prepare_bbs(x1.view(), w, 12, 3, 2, 4.0, false, "bbs(x1)"),
            prepare_bbs(x2.view(), w, 12, 3, 2, 4.0, true, "bbs(x2, center)"),
            prepare_bspatial(
                x1.view(),
                x2.view(),
                w,
                5,
                3,
                2,
                6.0,
                None,
                false,
                "x1:x2",
                None,
            ),
            prepare_bspatial(
                x2.view(),
                x3.view(),
                w,
                5,
                3,
                2,
                6.0,
                None,
                true,
                "x2:x3 centered",
                None,
            ),
        ];
        (learners, y)
    }

    fn fit(
        learners: &[PreparedLearner],
        y: &Array1<f64>,
        weights: &Array1<f64>,
        control: &BoostControl,
        policy: EnginePolicy,
    ) -> BoostingPath {
        try_fit_with_engine_policy(
            &mut learners.to_vec(),
            y.view(),
            weights.view(),
            &mut Gaussian,
            control,
            None,
            false,
            policy,
        )
        .unwrap()
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn assert_paths_match(reference: &BoostingPath, gram: &BoostingPath, label: &str) {
        assert_eq!(reference.selected, gram.selected, "selection, {label}");
        assert_eq!(
            reference.selection_fold, gram.selection_fold,
            "folds, {label}"
        );
        let scale = reference.risk[0].abs().max(1.0);
        let criterion = max_abs_diff(&reference.selection_criterion, &gram.selection_criterion);
        assert!(
            criterion <= 1e-9 * scale,
            "criterion differs by {criterion:.3e}, {label}"
        );
        let risk = max_abs_diff(&reference.risk, &gram.risk);
        assert!(risk <= 1e-9 * scale, "risk differs by {risk:.3e}, {label}");
        for (a, b) in reference.coefs.iter().zip(&gram.coefs) {
            let d = max_abs_diff(a, b);
            assert!(d <= 1e-8, "coefficients differ by {d:.3e}, {label}");
        }
        let fitted = max_abs_diff(
            reference.fitted.as_slice().unwrap(),
            gram.fitted.as_slice().unwrap(),
        );
        assert!(
            fitted <= 1e-8,
            "fitted values differ by {fitted:.3e}, {label}"
        );
        assert!(
            (reference.offset - gram.offset).abs() <= 1e-12,
            "offset, {label}"
        );
    }

    #[test]
    fn out_of_fold_gram_route_matches_the_general_route() {
        let n = 360;
        let unit = Array1::from_elem(n, 1.0);
        let weighted = Array1::from_shape_fn(n, |i| match i % 9 {
            0 => 0.0,
            r => 0.4 + 0.2 * r as f64,
        });
        for (weights, weight_label) in [(&unit, "unit"), (&weighted, "weighted")] {
            let (learners, y) = problem(n, weights, 3);
            for (rule, k, seed) in [
                (SelectionRule::Oob, 5, 1),
                (SelectionRule::Cv, 5, 2),
                (SelectionRule::Oob, 3, 3),
                (SelectionRule::Cv, 4, 4),
            ] {
                for nu in [0.1, 0.5] {
                    let control = BoostControl::new(150, nu)
                        .unwrap()
                        .with_selection(rule, k, seed)
                        .unwrap();
                    let label = format!("{weight_label} {rule:?} k={k} nu={nu}");
                    let reference = fit(
                        &learners,
                        &y,
                        weights,
                        &control,
                        EnginePolicy::ReferenceGeneral,
                    );
                    let gram = fit(
                        &learners,
                        &y,
                        weights,
                        &control,
                        EnginePolicy::ForceGaussianGram,
                    );
                    assert_paths_match(&reference, &gram, &label);
                    let distinct: std::collections::BTreeSet<_> = gram.selected.iter().collect();
                    assert!(distinct.len() >= 3, "few learners selected, {label}");
                    let auto = fit(&learners, &y, weights, &control, EnginePolicy::Auto);
                    assert_eq!(auto.report.route, EngineRoute::GaussianGramOutOfFold);
                    assert!(auto.report.fallback_reasons.is_empty(), "{label}");
                    assert!(auto.report.gram_cache_bytes > 0);
                    assert_eq!(auto.selected, gram.selected, "{label}");
                    assert_eq!(reference.report.route, EngineRoute::General);
                }
            }
        }
    }

    /// Under out-of-fold selection neither route has a packed form, so a
    /// model of scalar learners only runs on the out-of-fold Gram route.
    #[test]
    fn pure_scalar_models_take_the_out_of_fold_gram_route() {
        let n = 300;
        let weights = Array1::from_elem(n, 1.0);
        let mut rng = ChaCha8Rng::seed_from_u64(8);
        let xs: Vec<Array1<f64>> = (0..4)
            .map(|_| Array1::from_shape_fn(n, |_| rng.random::<f64>()))
            .collect();
        let y = Array1::from_shape_fn(n, |i| 2.0 * xs[0][i] - xs[1][i] + rng.random::<f64>());
        let learners: Vec<PreparedLearner> = xs
            .iter()
            .enumerate()
            .map(|(j, x)| {
                prepare_scalar_bols(x.view(), weights.view(), 0.0, true, &format!("x{j}"), None)
            })
            .collect();
        let control = BoostControl::new(120, 0.1)
            .unwrap()
            .with_selection(SelectionRule::Cv, 5, 9)
            .unwrap();
        let reference = fit(
            &learners,
            &y,
            &weights,
            &control,
            EnginePolicy::ReferenceGeneral,
        );
        let auto = fit(&learners, &y, &weights, &control, EnginePolicy::Auto);
        assert_eq!(auto.report.route, EngineRoute::GaussianGramOutOfFold);
        assert_paths_match(&reference, &auto, "scalar cv");
    }

    #[test]
    fn learners_without_an_out_of_fold_gram_form_run_on_the_general_route() {
        let n = 200;
        let weights = Array1::from_elem(n, 1.0);
        let (mut learners, y) = problem(n, &weights, 5);
        let x = Array2::from_shape_fn((n, 1), |(i, _)| (i as f64 * 0.37).sin());
        learners.push(prepare_btree(
            x.view(),
            weights.view(),
            4,
            10,
            1,
            None,
            "tree",
        ));
        let control = BoostControl::new(30, 0.1)
            .unwrap()
            .with_selection(SelectionRule::Oob, 5, 1)
            .unwrap();
        let path = fit(&learners, &y, &weights, &control, EnginePolicy::Auto);
        assert_eq!(path.report.route, EngineRoute::General);
        let reasons = &path.report.fallback_reasons;
        assert!(reasons.contains(&FallbackReason::UnsupportedLearnerForGram));
        assert!(reasons.contains(&FallbackReason::SelectionIsNotInbag));
    }

    #[test]
    fn a_cache_over_budget_runs_on_the_general_route() {
        let n = 200;
        let weights = Array1::from_elem(n, 1.0);
        let (learners, y) = problem(n, &weights, 6);
        let control = BoostControl::new(40, 0.1)
            .unwrap()
            .with_selection(SelectionRule::Cv, 5, 2)
            .unwrap();
        let run = |budget: usize| {
            let mut options = FitOptions::public(false);
            options.oof_gram_budget = budget;
            try_fit_with_options(
                &mut learners.clone(),
                y.view(),
                weights.view(),
                &mut Gaussian,
                &control,
                None,
                options,
            )
            .unwrap()
        };
        let widths: Vec<usize> = learners.iter().map(PreparedLearner::n_parameters).collect();
        let needed = oof_gram_worst_case_bytes(&widths, 5);
        let within = run(needed);
        assert_eq!(within.report.route, EngineRoute::GaussianGramOutOfFold);
        let over = run(needed - 1);
        assert_eq!(over.report.route, EngineRoute::General);
        assert!(!over.report.gram_eligible);
        let reasons = &over.report.fallback_reasons;
        assert!(reasons.contains(&FallbackReason::OutOfFoldGramOverBudget));
        assert!(reasons.contains(&FallbackReason::SelectionIsNotInbag));
        assert_paths_match(&over, &within, "budget");
    }

    #[test]
    fn worst_case_cache_bytes_and_budget() {
        // 20 learners, 1,500 coefficients (three 400-column tensors and 17
        // smaller learners), five folds.
        let mut widths = vec![400, 400, 400];
        widths.extend(std::iter::repeat_n(18, 16));
        widths.push(1500 - 1200 - 16 * 18);
        assert_eq!(widths.iter().sum::<usize>(), 1500);
        let bytes = oof_gram_worst_case_bytes(&widths, 5);
        let squares: usize = widths.iter().map(|&p| p * p).sum();
        assert_eq!(bytes, 8 * (6 * 1500 * 1500 + 10 * squares));
        assert!(bytes < OOF_GRAM_CACHE_BUDGET_BYTES);
        // Five folds and 4,800 coefficients exceed the budget.
        assert!(oof_gram_worst_case_bytes(&[4800], 5) > OOF_GRAM_CACHE_BUDGET_BYTES);
    }
}
