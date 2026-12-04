//! Out-of-fold base-learner selection ([`SelectionRule::Oob`] and
//! [`SelectionRule::Cv`]).
//!
//! Component-wise boosting fits every candidate learner to the current
//! negative gradient and keeps the one with the smallest weighted residual
//! sum of squares. Measured on the rows the candidate was fitted to, that
//! criterion favours learners with more effective degrees of freedom: a
//! tensor-product surface fits part of the gradient's noise and so leaves a
//! smaller residual even when the signal is a single smooth curve (Hofner,
//! Mayr, Robinzonov & Schmid 2011). The out-of-fold rules measure the
//! residual on rows the candidate did not see.
//!
//! The rows with positive weight are partitioned into `K` folds once per fit.
//! For each learner and fold the learner's weight-dependent state on the fold
//! complement -- its factorization of `XᵀWX + λK` with the fold's weights set
//! to zero -- is computed once, next to the full-data state the learner
//! already holds ([`PreparedLearner::weight_state_for`]). Scoring a
//! candidate on fold `k` swaps that state in, runs the learner's ordinary
//! fit to the gradient (a cached solve), reads the prediction on fold `k`'s
//! rows, and swaps the full-data state back.
//!
//! The gradient a fold is scored with comes from a *fold path*: a copy of
//! the model that starts at the same offset and, at every step, adds the
//! selected learner's fit on the fold complement instead of its fit on all
//! rows. A fold path has never seen its fold's rows, so its residual there is
//! a held-out residual. Scoring against the full model's gradient instead
//! is biased: the full model has already fitted part of fold `k`'s noise
//! along every learner it selected, so a complement fit of such a learner
//! predicts fold `k` with the opposite sign and scores worse than an unused
//! learner of pure noise. Once the signal was fitted, that rule selected a
//! noise spline in more than half of the steps.
//!
//! The update applied to the model is the selected learner fitted on all
//! rows, the same fit the in-sample rule applies; only the choice of
//! learner is made out of fold.

use ndarray::{Array1, ArrayView1};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::control::{BoostControl, SelectionRule};
use crate::engine::{merge_candidate_scans, observe_candidate, CANDIDATE_SCAN_IDENTITY};
use crate::learners::{PreparedLearner, StateFitScratch, WeightState};
use crate::MboostrsError;

/// Candidate count from which the distributional engines score candidates
/// on the Rayon pool, the single-parameter engine's crossover.
pub(crate) const PARALLEL_MIN_LEARNERS: usize = 10;

/// Multiply-adds (rows times coefficients summed over the tasks) from which
/// a step's complement fits run on the Rayon pool whatever the candidate
/// count: below it the dispatch costs more than the fits.
pub(crate) const PARALLEL_MIN_WORK: usize = 1 << 20;

/// The fold partition of one fit and the per-step fold draw.
pub(crate) struct SelectionFolds {
    rule: SelectionRule,
    k: usize,
    seed: u64,
    /// Rows of each fold, ascending. Rows with zero weight are in no fold:
    /// they take no part in any fit and their error is never counted.
    rows: Vec<Vec<usize>>,
    /// The fit's weights with fold `k`'s rows set to zero.
    complement: Vec<Array1<f64>>,
    /// The fit's weights on fold `k`'s rows and zero elsewhere.
    held_out: Vec<Vec<f64>>,
    /// `0..k`, the folds a cross-validated step scores.
    all: Vec<usize>,
}

/// Which folds one boosting step scores.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepFolds<'a> {
    /// The drawn fold under `Oob`; `None` under `Cv`, which uses every fold.
    pub(crate) fold: Option<usize>,
    /// The folds to score.
    pub(crate) folds: &'a [usize],
}

impl SelectionFolds {
    /// The partition for a fit with these `weights`, or `None` under the
    /// in-sample rule.
    ///
    /// `block` groups consecutive entries of `weights` into one observation:
    /// a multinomial fit stacks its `K - 1` class coordinates of each row
    /// next to each other, and they must fall in the same fold. The units
    /// with positive weight are shuffled with a ChaCha8 stream seeded by
    /// `control.selection_seed` and dealt to the folds in turn, so the folds
    /// differ in size by at most one unit.
    pub(crate) fn new(
        control: &BoostControl,
        weights: &[f64],
        block: usize,
    ) -> Result<Option<Self>, MboostrsError> {
        if control.selection == SelectionRule::Inbag {
            return Ok(None);
        }
        let k = control.selection_folds;
        if k < 2 {
            return Err(MboostrsError::Control(format!(
                "selection_folds must be at least 2, got {k}"
            )));
        }
        let n = weights.len();
        let block = block.max(1);
        if n % block != 0 {
            return Err(MboostrsError::Shape(format!(
                "out-of-fold selection: {n} weights do not split into \
                 observations of {block} entries"
            )));
        }
        let mut units: Vec<usize> = (0..n / block)
            .filter(|&unit| {
                weights[unit * block..(unit + 1) * block]
                    .iter()
                    .any(|&w| w > 0.0)
            })
            .collect();
        if units.len() < k {
            return Err(MboostrsError::Control(format!(
                "selection='{}' with selection_folds={k} needs at least {k} \
                 observations with positive weight, but the fit has {}",
                control.selection.as_str(),
                units.len()
            )));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(control.selection_seed);
        crate::cv::permute(&mut units, &mut rng);
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (position, &unit) in units.iter().enumerate() {
            let fold = position % k;
            rows[fold].extend((unit * block..(unit + 1) * block).filter(|&i| weights[i] > 0.0));
        }
        for fold_rows in &mut rows {
            fold_rows.sort_unstable();
        }
        let complement = rows
            .iter()
            .map(|fold_rows| {
                let mut w = Array1::from(weights.to_vec());
                for &i in fold_rows {
                    w[i] = 0.0;
                }
                w
            })
            .collect();
        let held_out = rows
            .iter()
            .map(|fold_rows| {
                let mut w = vec![0.0; n];
                for &i in fold_rows {
                    w[i] = weights[i];
                }
                w
            })
            .collect();
        Ok(Some(Self {
            rule: control.selection,
            k,
            seed: control.selection_seed,
            rows,
            complement,
            held_out,
            all: (0..k).collect(),
        }))
    }

    /// Number of folds.
    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// The folds step `index` scores.
    ///
    /// Under `Oob` one fold, drawn from a ChaCha8 stream seeded by the
    /// selection seed and `index`. The draw depends on nothing else, so a
    /// path is reproducible, independent of thread count, and the same
    /// whether it is fitted in one run or continued. Under `Cv` every fold.
    pub(crate) fn step(&self, index: u64) -> StepFolds<'_> {
        match self.rule {
            SelectionRule::Cv | SelectionRule::Inbag => StepFolds {
                fold: None,
                folds: &self.all,
            },
            SelectionRule::Oob => {
                let seed = self
                    .seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(index)
                    ^ 0xD1B5_4A32_D192_ED03;
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let fold = rng.random_range(0..self.k);
                StepFolds {
                    fold: Some(fold),
                    folds: &self.all[fold..=fold],
                }
            }
        }
    }

    /// The fit's weights on the rows of fold `fold` and zero elsewhere: the
    /// weights a fold's held-out risk is evaluated with.
    pub(crate) fn held_out_weights(&self, fold: usize) -> &[f64] {
        &self.held_out[fold]
    }

    /// The rows of fold `fold`.
    pub(crate) fn rows(&self, fold: usize) -> &[usize] {
        &self.rows[fold]
    }

    /// Each learner's weight-dependent state on every fold complement,
    /// `states[learner][fold]`. Built in parallel over learners when
    /// `parallel`; each learner's states depend only on that learner.
    pub(crate) fn states(
        &self,
        learners: &mut [PreparedLearner],
        parallel: bool,
    ) -> Vec<Vec<WeightState>> {
        let build = |learner: &mut PreparedLearner| -> Vec<WeightState> {
            self.complement
                .iter()
                .map(|w| learner.weight_state_for(w.view()))
                .collect()
        };
        if parallel {
            use rayon::prelude::*;
            learners.par_iter_mut().map(build).collect()
        } else {
            learners.iter_mut().map(build).collect()
        }
    }

    /// Fit `learner` to `u` on the complement of fold `fold` (a cached
    /// solve) and hand its prediction on every row to `use_pred`. The
    /// learner's own state is restored before returning.
    pub(crate) fn complement_fit<R>(
        &self,
        learner: &mut PreparedLearner,
        states: &mut [WeightState],
        fold: usize,
        u: ArrayView1<f64>,
        use_pred: impl FnOnce(&[f64]) -> R,
    ) -> R {
        learner.swap_weight_state(&mut states[fold]);
        let out = {
            let (_beta, pred, _sse) = learner.fit_step_ref(u, self.complement[fold].view());
            use_pred(pred)
        };
        learner.swap_weight_state(&mut states[fold]);
        out
    }

    /// Out-of-fold error of one candidate: for each fold `k` in `folds`, fit
    /// the learner to fold path `k`'s gradient `u_by_fold[k]` on the fold
    /// complement and add the weighted squared error of its prediction on
    /// the fold's rows. When `oof_pred` is given, the prediction on those
    /// rows is written into it.
    ///
    /// A non-finite error is returned as positive infinity, so it never
    /// wins.
    pub(crate) fn score(
        &self,
        learner: &mut PreparedLearner,
        states: &mut [WeightState],
        folds: &[usize],
        u_by_fold: &[Array1<f64>],
        weights: &[f64],
        mut oof_pred: Option<&mut [f64]>,
    ) -> f64 {
        if learner.fits_with_state() {
            let mut scratch = StateFitScratch::default();
            let mut pred = Vec::new();
            let mut loss = 0.0f64;
            for &fold in folds {
                loss += self.fold_loss(
                    learner,
                    &states[fold],
                    fold,
                    &u_by_fold[fold],
                    weights,
                    &mut scratch,
                    &mut pred,
                );
                if let Some(out) = oof_pred.as_deref_mut() {
                    for (&i, &value) in self.rows[fold].iter().zip(&pred) {
                        out[i] = value;
                    }
                }
            }
            return if loss.is_finite() {
                loss
            } else {
                f64::INFINITY
            };
        }
        let mut loss = 0.0f64;
        for &fold in folds {
            let u = &u_by_fold[fold];
            loss += self.complement_fit(learner, states, fold, u.view(), |pred| {
                let mut fold_loss = 0.0f64;
                for &i in &self.rows[fold] {
                    let r = u[i] - pred[i];
                    fold_loss += weights[i] * r * r;
                }
                if let Some(out) = oof_pred.as_deref_mut() {
                    for &i in &self.rows[fold] {
                        out[i] = pred[i];
                    }
                }
                fold_loss
            });
        }
        if loss.is_finite() {
            loss
        } else {
            f64::INFINITY
        }
    }

    /// Weighted squared error on fold `fold`'s rows of `learner`'s fit to
    /// `u` under the fold complement's `state`, for a learner that
    /// [`PreparedLearner::fits_with_state`]. Only the fold's rows are
    /// predicted; the prediction is left in `pred`, in the order of the
    /// fold's rows.
    #[allow(clippy::too_many_arguments)]
    fn fold_loss(
        &self,
        learner: &PreparedLearner,
        state: &WeightState,
        fold: usize,
        u: &Array1<f64>,
        weights: &[f64],
        scratch: &mut StateFitScratch,
        pred: &mut Vec<f64>,
    ) -> f64 {
        let rows = &self.rows[fold];
        let u = u.as_slice().expect("gradient contiguous");
        pred.resize(rows.len(), 0.0);
        let fitted = learner.fit_with_state(state, u, Some(rows), scratch, pred);
        debug_assert!(fitted, "fold_loss called for a learner without a state fit");
        let mut loss = 0.0f64;
        for (&i, &value) in rows.iter().zip(pred.iter()) {
            let r = u[i] - value;
            loss += weights[i] * r * r;
        }
        loss
    }

    /// The candidate with the smallest out-of-fold error on `folds`.
    ///
    /// Returns `(index, error, winning_multiplicity)` with the in-sample
    /// scan's tie rule (lowest index wins). Candidates outside `active` are
    /// skipped. With `parallel` the candidates are scored on the Rayon pool
    /// and merged with the same associative reduction the in-sample scan
    /// uses, so the result does not depend on the thread count. When every
    /// candidate is a scalar or block `bols`, each (candidate, fold) pair is
    /// a separate task, so a model with few candidates still scores its
    /// folds in parallel; that also happens without `parallel` when the
    /// step's work exceeds [`PARALLEL_MIN_WORK`]. The error is infinite when
    /// no candidate produced a finite one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &self,
        learners: &mut [PreparedLearner],
        states: &mut [Vec<WeightState>],
        folds: &[usize],
        u_by_fold: &[Array1<f64>],
        weights: &[f64],
        active: Option<&[bool]>,
        parallel: bool,
    ) -> (usize, f64, usize) {
        let is_active = |idx: usize| active.is_none_or(|mask| mask[idx]);
        let shared = learners
            .iter()
            .enumerate()
            .all(|(idx, learner)| !is_active(idx) || learner.fits_with_state());
        let work: usize = learners
            .iter()
            .enumerate()
            .filter(|&(idx, _)| is_active(idx))
            .map(|(_, learner)| learner.n_parameters().max(1))
            .sum::<usize>()
            .saturating_mul(weights.len())
            .saturating_mul(folds.len());
        if shared && !folds.is_empty() && (parallel || work >= PARALLEL_MIN_WORK) {
            use rayon::prelude::*;
            let learners: &[PreparedLearner] = learners;
            let states: &[Vec<WeightState>] = states;
            let tasks: Vec<(usize, usize)> = (0..learners.len())
                .filter(|&idx| is_active(idx))
                .flat_map(|idx| folds.iter().map(move |&fold| (idx, fold)))
                .collect();
            let fold_losses: Vec<f64> = tasks
                .par_iter()
                .map_init(
                    || (StateFitScratch::default(), Vec::new()),
                    |(scratch, pred), &(idx, fold)| {
                        self.fold_loss(
                            &learners[idx],
                            &states[idx][fold],
                            fold,
                            &u_by_fold[fold],
                            weights,
                            scratch,
                            pred,
                        )
                    },
                )
                .collect();
            let mut best = 0usize;
            let mut best_loss = f64::INFINITY;
            let mut multiplicity = 0usize;
            // The tasks of one candidate are consecutive and in fold order,
            // so each chunk sums to what `score` returns.
            for (chunk, &(idx, _)) in fold_losses
                .chunks_exact(folds.len())
                .zip(tasks.iter().step_by(folds.len()))
            {
                let loss = chunk.iter().fold(0.0f64, |total, &value| total + value);
                let loss = if loss.is_finite() {
                    loss
                } else {
                    f64::INFINITY
                };
                observe_candidate(idx, loss, &mut best, &mut best_loss, &mut multiplicity);
            }
            return (best, best_loss, multiplicity);
        }
        if parallel {
            use rayon::prelude::*;
            learners
                .par_iter_mut()
                .zip(states.par_iter_mut())
                .enumerate()
                .map(|(idx, (learner, learner_states))| {
                    if !is_active(idx) {
                        return (idx, f64::INFINITY, 0);
                    }
                    let loss = self.score(learner, learner_states, folds, u_by_fold, weights, None);
                    (idx, loss, usize::from(loss.is_finite()))
                })
                .reduce(|| CANDIDATE_SCAN_IDENTITY, merge_candidate_scans)
        } else {
            let mut best = 0usize;
            let mut best_loss = f64::INFINITY;
            let mut multiplicity = 0usize;
            for (idx, (learner, learner_states)) in
                learners.iter_mut().zip(states.iter_mut()).enumerate()
            {
                if !is_active(idx) {
                    continue;
                }
                let loss = self.score(learner, learner_states, folds, u_by_fold, weights, None);
                observe_candidate(idx, loss, &mut best, &mut best_loss, &mut multiplicity);
            }
            (best, best_loss, multiplicity)
        }
    }

    /// Move every fold path by the selected learner: fold `k`'s predictor
    /// `f_by_fold[k]` gains `scale` times the learner's complement fit to
    /// that path's gradient `u_by_fold[k]`. For a scalar or block `bols`
    /// the folds are fitted in parallel when the work exceeds
    /// [`PARALLEL_MIN_WORK`].
    pub(crate) fn advance(
        &self,
        learner: &mut PreparedLearner,
        states: &mut [WeightState],
        u_by_fold: &[Array1<f64>],
        mut f_by_fold: Vec<&mut Array1<f64>>,
        scale: f64,
    ) {
        let n = u_by_fold.first().map_or(0, Array1::len);
        if learner.fits_with_state() {
            let learner: &PreparedLearner = learner;
            let states: &[WeightState] = states;
            let fit = |(scratch, pred): &mut (StateFitScratch, Vec<f64>),
                       (fold, f): (usize, &mut &mut Array1<f64>)| {
                pred.resize(n, 0.0);
                let u = u_by_fold[fold].as_slice().expect("gradient contiguous");
                learner.fit_with_state(&states[fold], u, None, scratch, pred);
                for (fi, &p) in f.iter_mut().zip(pred.iter()) {
                    *fi += scale * p;
                }
            };
            let work = learner
                .n_parameters()
                .max(1)
                .saturating_mul(n)
                .saturating_mul(f_by_fold.len());
            if work >= PARALLEL_MIN_WORK {
                use rayon::prelude::*;
                f_by_fold
                    .par_iter_mut()
                    .enumerate()
                    .for_each_init(|| (StateFitScratch::default(), Vec::new()), fit);
            } else {
                let mut buffers = (StateFitScratch::default(), Vec::new());
                for item in f_by_fold.iter_mut().enumerate() {
                    fit(&mut buffers, item);
                }
            }
            return;
        }
        for (fold, f) in f_by_fold.iter_mut().enumerate() {
            self.complement_fit(learner, states, fold, u_by_fold[fold].view(), |pred| {
                for (fi, &p) in f.iter_mut().zip(pred.iter()) {
                    *fi += scale * p;
                }
            });
        }
    }
}

/// The block size [`SelectionFolds::new`] needs for these learners: the
/// class count of a multinomial Kronecker learner, 1 otherwise.
pub(crate) fn observation_block(learners: &[PreparedLearner]) -> usize {
    learners
        .iter()
        .find_map(|learner| match learner {
            PreparedLearner::KroneckerBols { n_resp, .. } => Some(*n_resp),
            _ => None,
        })
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::{prepare_block_bols, LearnerBlueprint};
    use ndarray::{Array1, Array2};

    fn design(n: usize, p: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(i, j)| {
            let x = i as f64 / n as f64;
            (x * (j as f64 + 1.0) * 3.1).sin() + 0.1 * j as f64
        })
    }

    fn gradient(n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| ((i * 7919) % 101) as f64 / 50.0 - 1.0)
    }

    /// Direct ridge fit on the complement rows: solve
    /// `(XᵀW_cX + K) β = XᵀW_c u` with the complement weights and predict
    /// every row.
    fn direct_complement_fit(
        x: &Array2<f64>,
        k_pen: &Array2<f64>,
        w_c: &[f64],
        u: &Array1<f64>,
    ) -> Array1<f64> {
        let (n, p) = x.dim();
        let mut a = k_pen.clone();
        let mut b = Array1::<f64>::zeros(p);
        for i in 0..n {
            for j in 0..p {
                b[j] += w_c[i] * x[[i, j]] * u[i];
                for l in 0..p {
                    a[[j, l]] += w_c[i] * x[[i, j]] * x[[i, l]];
                }
            }
        }
        let beta = crate::linalg::GramSolver::new(&a).solve(&b.view());
        x.dot(&beta)
    }

    fn control(rule: SelectionRule, k: usize, seed: u64) -> BoostControl {
        BoostControl::new(10, 0.1)
            .unwrap()
            .with_selection(rule, k, seed)
            .unwrap()
    }

    #[test]
    fn inbag_has_no_partition() {
        let c = BoostControl::new(10, 0.1).unwrap();
        assert!(SelectionFolds::new(&c, &[1.0; 10], 1).unwrap().is_none());
    }

    #[test]
    fn partition_skips_zero_weights_and_balances_folds() {
        let mut w = vec![1.0; 23];
        w[3] = 0.0;
        w[17] = 0.0;
        let folds = SelectionFolds::new(&control(SelectionRule::Cv, 4, 9), &w, 1)
            .unwrap()
            .unwrap();
        let mut seen = [0usize; 23];
        let mut sizes = Vec::new();
        for fold in 0..4 {
            sizes.push(folds.rows(fold).len());
            for &i in folds.rows(fold) {
                seen[i] += 1;
            }
        }
        assert_eq!(seen[3], 0);
        assert_eq!(seen[17], 0);
        assert!(seen
            .iter()
            .enumerate()
            .all(|(i, &c)| c == usize::from(w[i] > 0.0)));
        let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(hi - lo <= 1, "fold sizes {sizes:?}");
    }

    #[test]
    fn partition_keeps_observation_blocks_together() {
        let w = vec![1.0; 30];
        let folds = SelectionFolds::new(&control(SelectionRule::Cv, 3, 2), &w, 3)
            .unwrap()
            .unwrap();
        for fold in 0..3 {
            for &i in folds.rows(fold) {
                let start = i - i % 3;
                for j in start..start + 3 {
                    assert!(folds.rows(fold).contains(&j));
                }
            }
        }
    }

    #[test]
    fn too_few_positive_rows_is_an_error() {
        let mut w = vec![0.0; 10];
        w[0] = 1.0;
        w[1] = 1.0;
        let err = SelectionFolds::new(&control(SelectionRule::Oob, 5, 0), &w, 1)
            .err()
            .unwrap();
        assert!(err.to_string().contains("at least 5"), "{err}");
    }

    #[test]
    fn oob_draw_is_reproducible_and_covers_every_fold() {
        let folds = SelectionFolds::new(&control(SelectionRule::Oob, 5, 11), &[1.0; 50], 1)
            .unwrap()
            .unwrap();
        let draws: Vec<usize> = (0..200).map(|m| folds.step(m).fold.unwrap()).collect();
        let again: Vec<usize> = (0..200).map(|m| folds.step(m).fold.unwrap()).collect();
        assert_eq!(draws, again);
        for fold in 0..5 {
            assert!(draws.contains(&fold));
        }
        let cv = SelectionFolds::new(&control(SelectionRule::Cv, 5, 11), &[1.0; 50], 1)
            .unwrap()
            .unwrap();
        assert_eq!(cv.step(3).folds, &[0, 1, 2, 3, 4]);
        assert!(cv.step(3).fold.is_none());
    }

    /// The cached complement fit equals a direct least-squares fit on the
    /// complement rows, for every fold, and leaves the learner's full-data
    /// fit untouched.
    #[test]
    fn cached_complement_fit_matches_direct_least_squares() {
        let n = 60;
        let p = 4;
        let x = design(n, p);
        let mut k_pen = Array2::<f64>::eye(p);
        k_pen *= 0.7;
        let mut w: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64).collect();
        w[5] = 0.0;
        let weights = Array1::from(w.clone());
        let u = gradient(n);
        let mut learner = prepare_block_bols(x.clone(), weights.view(), k_pen.clone(), false, "b");
        let full_before = learner.fit_step_ref(u.view(), weights.view()).1.to_vec();

        let folds = SelectionFolds::new(&control(SelectionRule::Cv, 4, 3), &w, 1)
            .unwrap()
            .unwrap();
        let mut learners = vec![learner];
        let mut states = folds.states(&mut learners, false);
        let mut oof = vec![f64::NAN; n];
        let u_by_fold = vec![u.clone(); 4];
        let loss = folds.score(
            &mut learners[0],
            &mut states[0],
            &[0, 1, 2, 3],
            &u_by_fold,
            &w,
            Some(&mut oof),
        );
        let mut expected_loss = 0.0;
        for fold in 0..4 {
            let mut w_c = w.clone();
            for &i in folds.rows(fold) {
                w_c[i] = 0.0;
            }
            let direct = direct_complement_fit(&x, &k_pen, &w_c, &u);
            for &i in folds.rows(fold) {
                assert!(
                    (oof[i] - direct[i]).abs() < 1e-10,
                    "fold {fold} row {i}: cached {} direct {}",
                    oof[i],
                    direct[i]
                );
                expected_loss += w[i] * (u[i] - direct[i]).powi(2);
            }
        }
        assert!((loss - expected_loss).abs() < 1e-9 * expected_loss.max(1.0));
        assert!(oof[5].is_nan(), "a zero-weight row is in no fold");

        let full_after = learners[0]
            .fit_step_ref(u.view(), weights.view())
            .1
            .to_vec();
        assert_eq!(full_before, full_after);
    }

    /// The same check for a scalar `bols` and a P-spline learner, which
    /// cache their full-data state differently from a dense block.
    #[test]
    fn cached_complement_fit_matches_direct_fit_for_scalar_and_bbs() {
        let n = 80;
        let xs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 2.0).collect();
        let w: Vec<f64> = (0..n)
            .map(|i| if i % 11 == 0 { 0.0 } else { 1.0 })
            .collect();
        let weights = Array1::from(w.clone());
        let u = gradient(n);
        let x_arr = Array1::from(xs.clone());
        for blueprint in [
            LearnerBlueprint::scalar_bols(x_arr.clone(), "x", Some(0.3), None, true, false, None)
                .unwrap(),
            LearnerBlueprint::bbs(
                x_arr.clone(),
                "bbs(x)",
                8,
                3,
                2,
                4.0,
                None,
                true,
                None,
                false,
                None,
                0,
                None,
            )
            .unwrap(),
        ] {
            let (learner, _) = blueprint.into_prepared(weights.view()).unwrap();
            let folds = SelectionFolds::new(&control(SelectionRule::Cv, 3, 5), &w, 1)
                .unwrap()
                .unwrap();
            let mut learners = vec![learner];
            let mut states = folds.states(&mut learners, false);
            let mut oof = vec![f64::NAN; n];
            folds.score(
                &mut learners[0],
                &mut states[0],
                &[0, 1, 2],
                &vec![u.clone(); 3],
                &w,
                Some(&mut oof),
            );
            let x = learners[0].design_matrix().unwrap();
            let k_pen = learners[0].penalty_matrix().unwrap();
            for fold in 0..3 {
                let mut w_c = w.clone();
                for &i in folds.rows(fold) {
                    w_c[i] = 0.0;
                }
                let direct = direct_complement_fit(&x, &k_pen, &w_c, &u);
                for &i in folds.rows(fold) {
                    assert!(
                        (oof[i] - direct[i]).abs() < 1e-8,
                        "{}: fold {fold} row {i}: cached {} direct {}",
                        learners[0].name(),
                        oof[i],
                        direct[i]
                    );
                }
            }
        }
    }

    // ─── engine-level behaviour ─────────────────────────────────────────

    use crate::families::Gaussian;
    use crate::learners::prepare_btree;
    use rand::RngExt;

    /// `y = 1.5 x1 + noise`, and three candidates: the signal column, a
    /// 30-column block of pure noise with a light ridge, and a single noise
    /// column.
    fn biased_problem(n: usize, w: &[f64]) -> (Vec<PreparedLearner>, Array1<f64>) {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let x1: Vec<f64> = (0..n).map(|_| rng.random::<f64>() * 2.0 - 1.0).collect();
        let x3: Vec<f64> = (0..n).map(|_| rng.random::<f64>() * 2.0 - 1.0).collect();
        let noise_block = Array2::from_shape_fn((n, 30), |_| rng.random::<f64>() * 2.0 - 1.0);
        let y = Array1::from_shape_fn(n, |i| {
            1.5 * x1[i]
                + (rng.random::<f64>() + rng.random::<f64>() + rng.random::<f64>() - 1.5) * 2.0
        });
        let weights = Array1::from(w.to_vec());
        let column = |v: &[f64]| Array2::from_shape_fn((n, 1), |(i, _)| v[i]);
        let learners = vec![
            prepare_block_bols(
                column(&x1),
                weights.view(),
                Array2::zeros((1, 1)),
                true,
                "x1",
            ),
            prepare_block_bols(
                noise_block,
                weights.view(),
                Array2::eye(30) * 2.0,
                true,
                "noise30",
            ),
            prepare_block_bols(
                column(&x3),
                weights.view(),
                Array2::zeros((1, 1)),
                true,
                "x3",
            ),
        ];
        (learners, y)
    }

    fn fit_rule(
        rule: SelectionRule,
        seed: u64,
        w: &[f64],
        y_override: Option<&Array1<f64>>,
    ) -> crate::BoostingPath {
        let n = w.len();
        let (mut learners, y) = biased_problem(n, w);
        let y = y_override.cloned().unwrap_or(y);
        let mut control = BoostControl::new(150, 0.1).unwrap();
        if rule != SelectionRule::Inbag {
            control = control.with_selection(rule, 5, seed).unwrap();
        }
        crate::engine::try_fit(
            &mut learners,
            y.view(),
            Array1::from(w.to_vec()).view(),
            &mut Gaussian,
            &control,
            None,
        )
        .unwrap()
    }

    fn share(path: &crate::BoostingPath, learner: usize) -> f64 {
        path.selected.iter().filter(|&&s| s == learner).count() as f64 / path.selected.len() as f64
    }

    #[test]
    fn out_of_fold_rules_stop_selecting_a_flexible_noise_learner() {
        let w = vec![1.0; 400];
        let inbag = fit_rule(SelectionRule::Inbag, 0, &w, None);
        let oob = fit_rule(SelectionRule::Oob, 1, &w, None);
        let cv = fit_rule(SelectionRule::Cv, 1, &w, None);
        let shares = |p: &crate::BoostingPath| [share(p, 0), share(p, 1), share(p, 2)];
        let (si, so, sc) = (shares(&inbag), shares(&oob), shares(&cv));
        assert!(si[1] > 0.3, "in-sample noise-block share {si:?}");
        assert!(so[1] < 0.05, "oob noise-block share {so:?}");
        assert!(sc[1] < 0.05, "cv noise-block share {sc:?}");
        assert!(sc[0] > 0.9, "cv signal share {sc:?}");
        // `Oob` scores one fold of 80 rows per step, so a step whose
        // remaining signal is small can go to the noise column by chance;
        // x1 still takes the largest share.
        assert!(so[0] > 0.5 && so[0] > so[2], "oob signal share {so:?}");
        assert!(inbag.selection_fold.is_empty() && inbag.selection_criterion.is_empty());
    }

    #[test]
    fn out_of_fold_path_records_folds_and_is_reproducible() {
        let w = vec![1.0; 400];
        let a = fit_rule(SelectionRule::Oob, 7, &w, None);
        let b = fit_rule(SelectionRule::Oob, 7, &w, None);
        let c = fit_rule(SelectionRule::Oob, 8, &w, None);
        assert_eq!(a.selected, b.selected);
        assert_eq!(a.fitted, b.fitted);
        assert_eq!(a.selection_fold, b.selection_fold);
        assert_eq!(a.selection_criterion, b.selection_criterion);
        assert_ne!(
            a.selection_fold, c.selection_fold,
            "the seed moves the draws"
        );
        assert_eq!(a.selection_fold.len(), a.selected.len());
        assert!(a
            .selection_fold
            .iter()
            .all(|f| matches!(f, Some(k) if *k < 5)));
        assert!(a
            .selection_criterion
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0));

        let cv = fit_rule(SelectionRule::Cv, 7, &w, None);
        assert_eq!(cv.selection_fold, vec![None; cv.selected.len()]);
        assert_eq!(cv.selection_criterion.len(), cv.selected.len());
    }

    /// The update is the winner's fit on all rows: replaying the selections
    /// with in-sample fits of the recorded learners gives the same model.
    #[test]
    fn out_of_fold_update_is_the_full_data_fit() {
        let w = vec![1.0; 400];
        let path = fit_rule(SelectionRule::Oob, 3, &w, None);
        let (mut learners, y) = biased_problem(400, &w);
        let weights = Array1::from(w.clone());
        let mut f = Array1::from_elem(400, path.offset);
        for &s in &path.selected {
            let u = &y - &f;
            let (_, pred, _) = learners[s].fit_step_ref(u.view(), weights.view());
            f = f + 0.1 * &Array1::from(pred.to_vec());
        }
        let max = (&f - &path.fitted)
            .iter()
            .fold(0.0f64, |m, d| m.max(d.abs()));
        assert!(max < 1e-10, "replayed fit differs by {max}");
    }

    /// A zero-weight row is in no fold and enters no fit: changing its
    /// response leaves the out-of-fold path unchanged.
    #[test]
    fn zero_weight_rows_do_not_affect_out_of_fold_selection() {
        let mut w = vec![1.0; 400];
        for i in (0..400).step_by(7) {
            w[i] = 0.0;
        }
        let (_, y) = biased_problem(400, &w);
        let mut y_garbage = y.clone();
        for i in (0..400).step_by(7) {
            y_garbage[i] = 1.0e6;
        }
        for rule in [SelectionRule::Oob, SelectionRule::Cv] {
            let clean = fit_rule(rule, 5, &w, Some(&y));
            let dirty = fit_rule(rule, 5, &w, Some(&y_garbage));
            assert_eq!(clean.selected, dirty.selected, "{rule:?}");
            assert_eq!(clean.selection_fold, dirty.selection_fold, "{rule:?}");
            for (a, b) in clean
                .selection_criterion
                .iter()
                .zip(dirty.selection_criterion.iter())
            {
                assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0), "{rule:?}");
            }
        }
    }

    #[test]
    fn trees_are_selected_out_of_fold() {
        let n = 300;
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let x = Array2::from_shape_fn((n, 2), |_| rng.random::<f64>());
        let y = Array1::from_shape_fn(n, |i| {
            let step = if x[[i, 0]] > 0.5 { 1.0 } else { -1.0 };
            step + rng.random::<f64>() - 0.5
        });
        let w = Array1::from_elem(n, 1.0);
        let mut learners = vec![
            prepare_btree(
                x.slice(ndarray::s![.., 0..1]),
                w.view(),
                7,
                20,
                1,
                None,
                "t1",
            ),
            prepare_btree(
                x.slice(ndarray::s![.., 1..2]),
                w.view(),
                7,
                20,
                1,
                None,
                "t2",
            ),
        ];
        let control = BoostControl::new(60, 0.1)
            .unwrap()
            .with_selection(SelectionRule::Oob, 4, 2)
            .unwrap();
        let path = crate::engine::try_fit(
            &mut learners,
            y.view(),
            w.view(),
            &mut Gaussian,
            &control,
            None,
        )
        .unwrap();
        assert_eq!(path.selection_fold.len(), 60);
        assert!(
            share(&path, 0) > 0.6,
            "tree on the signal column share {}",
            share(&path, 0)
        );
    }

    /// A path continued from its first 60 steps takes the steps a cold fit
    /// of the full length takes, and carries the whole selection record.
    #[test]
    fn continuing_an_out_of_fold_path_matches_a_cold_fit() {
        let w = vec![1.0; 300];
        let weights = Array1::from(w.clone());
        let control = |mstop: u32| {
            BoostControl::new(mstop, 0.1)
                .unwrap()
                .with_selection(SelectionRule::Oob, 5, 13)
                .unwrap()
        };
        let (mut learners, y) = biased_problem(300, &w);
        let short = crate::engine::try_fit(
            &mut learners,
            y.view(),
            weights.view(),
            &mut Gaussian,
            &control(60),
            None,
        )
        .unwrap();
        let (mut learners, _) = biased_problem(300, &w);
        let warm = crate::engine::WarmStart::from_path(&short);
        let continued = crate::engine::try_fit_continue(
            &mut learners,
            y.view(),
            weights.view(),
            &mut Gaussian,
            &control(150),
            &warm,
        )
        .unwrap();
        let (mut learners, _) = biased_problem(300, &w);
        let cold = crate::engine::try_fit(
            &mut learners,
            y.view(),
            weights.view(),
            &mut Gaussian,
            &control(150),
            None,
        )
        .unwrap();
        assert_eq!(continued.selected, cold.selected);
        assert_eq!(continued.selection_fold, cold.selection_fold);
        assert_eq!(continued.selection_criterion.len(), 150);
        let max = (&continued.fitted - &cold.fitted)
            .iter()
            .fold(0.0f64, |m, d| m.max(d.abs()));
        assert!(max < 1e-10, "continued differs from cold by {max}");

        let mut bare = crate::engine::WarmStart::from_path(&short);
        bare.selection_fold = &[];
        let (mut learners, _) = biased_problem(300, &w);
        let err = crate::engine::try_fit_continue(
            &mut learners,
            y.view(),
            weights.view(),
            &mut Gaussian,
            &control(150),
            &bare,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("selection record"), "{err}");
    }

    #[test]
    fn invalid_fold_count_is_rejected() {
        let err = BoostControl::new(10, 0.1)
            .unwrap()
            .with_selection(SelectionRule::Oob, 1, 0)
            .err()
            .unwrap();
        assert!(err.to_string().contains("at least 2"), "{err}");
        assert!("bogus".parse::<SelectionRule>().is_err());
        assert_eq!("cv".parse::<SelectionRule>().unwrap(), SelectionRule::Cv);
    }

    /// Distributional fits: the location depends on x1 only. Both LSS
    /// methods record one fold and criterion per parameter update, and the
    /// out-of-fold rule selects the noise block for the location far less
    /// often than the in-sample rule does.
    #[test]
    fn distributional_fits_select_out_of_fold() {
        let n = 400;
        let w = vec![1.0; n];
        let ws = Array1::from(w.clone());
        let fit = |noncyclic: bool, rule: SelectionRule| {
            let (learners, y) = biased_problem(n, &w);
            let mut per_param = vec![learners.clone(), learners];
            let family = crate::lss::make_family("gaussianlss", 2).unwrap();
            let mut control = BoostControl::new(120, 0.1).unwrap();
            if rule != SelectionRule::Inbag {
                control = control.with_selection(rule, 5, 4).unwrap();
            }
            if noncyclic {
                crate::lss::try_fit_lss_noncyclic(
                    &mut per_param,
                    y.view(),
                    ws.view(),
                    family.as_ref(),
                    &control,
                    None,
                )
            } else {
                crate::lss::try_fit_lss(
                    &mut per_param,
                    y.view(),
                    ws.view(),
                    family.as_ref(),
                    &control,
                    None,
                    None,
                )
            }
            .unwrap()
        };
        for noncyclic in [false, true] {
            let inbag = fit(noncyclic, SelectionRule::Inbag);
            let oob = fit(noncyclic, SelectionRule::Oob);
            for param in &oob.per_param {
                assert_eq!(param.selection_fold.len(), param.selected.len());
                assert_eq!(param.selection_criterion.len(), param.selected.len());
                assert!(param.selection_fold.iter().all(|f| f.is_some()));
            }
            for param in &inbag.per_param {
                assert!(param.selection_fold.is_empty());
            }
            let (si, so) = (share(&inbag.per_param[0], 1), share(&oob.per_param[0], 1));
            assert!(!oob.per_param[0].selected.is_empty());
            assert!(
                so < 0.5 * si,
                "noncyclic={noncyclic}: mu noise share inbag {si} oob {so}"
            );
        }
    }
}
