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
//! rows, and swaps the full-data state back. The engine then refits only the
//! winner on all rows, so the update applied to the model is the same
//! full-data fit the in-sample rule applies.

use ndarray::{Array1, ArrayView1};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::control::{BoostControl, SelectionRule};
use crate::engine::{merge_candidate_scans, observe_candidate, CANDIDATE_SCAN_IDENTITY};
use crate::learners::{PreparedLearner, WeightState};
use crate::MboostrsError;

/// Candidate count from which the distributional engines score candidates
/// on the Rayon pool, the single-parameter engine's crossover.
pub(crate) const PARALLEL_MIN_LEARNERS: usize = 10;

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

    /// The fit's weights on the rows of `folds` and zero elsewhere: the
    /// weights an out-of-fold risk is evaluated with.
    pub(crate) fn held_out_weights(&self, folds: &[usize], out: &mut [f64]) {
        out.fill(0.0);
        for &fold in folds {
            for &i in &self.rows[fold] {
                out[i] = self.held_out[fold][i];
            }
        }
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

    /// Out-of-fold error of one candidate: for each fold in `folds`, fit the
    /// learner to `u` on the fold complement and add the weighted squared
    /// error of its prediction on the fold's rows. When `oof_pred` is given,
    /// the prediction on those rows is written into it.
    ///
    /// The learner's own state is restored before returning. A non-finite
    /// error is returned as positive infinity, so it never wins.
    pub(crate) fn score(
        &self,
        learner: &mut PreparedLearner,
        states: &mut [WeightState],
        folds: &[usize],
        u: ArrayView1<f64>,
        weights: &[f64],
        mut oof_pred: Option<&mut [f64]>,
    ) -> f64 {
        let mut loss = 0.0f64;
        for &fold in folds {
            learner.swap_weight_state(&mut states[fold]);
            {
                let (_beta, pred, _sse) = learner.fit_step_ref(u, self.complement[fold].view());
                for &i in &self.rows[fold] {
                    let r = u[i] - pred[i];
                    loss += weights[i] * r * r;
                }
                if let Some(out) = oof_pred.as_deref_mut() {
                    for &i in &self.rows[fold] {
                        out[i] = pred[i];
                    }
                }
            }
            learner.swap_weight_state(&mut states[fold]);
        }
        if loss.is_finite() {
            loss
        } else {
            f64::INFINITY
        }
    }

    /// The candidate with the smallest out-of-fold error on `folds`.
    ///
    /// Returns `(index, error, winning_multiplicity)` with the in-sample
    /// scan's tie rule (lowest index wins). Candidates outside `active` are
    /// skipped. With `parallel` the candidates are scored on the Rayon pool
    /// and merged with the same associative reduction the in-sample scan
    /// uses, so the result does not depend on the thread count. The error is
    /// infinite when no candidate produced a finite one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &self,
        learners: &mut [PreparedLearner],
        states: &mut [Vec<WeightState>],
        folds: &[usize],
        u: ArrayView1<f64>,
        weights: &[f64],
        active: Option<&[bool]>,
        parallel: bool,
    ) -> (usize, f64, usize) {
        if parallel {
            use rayon::prelude::*;
            learners
                .par_iter_mut()
                .zip(states.par_iter_mut())
                .enumerate()
                .map(|(idx, (learner, learner_states))| {
                    if active.is_some_and(|mask| !mask[idx]) {
                        return (idx, f64::INFINITY, 0);
                    }
                    let loss = self.score(learner, learner_states, folds, u, weights, None);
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
                if active.is_some_and(|mask| !mask[idx]) {
                    continue;
                }
                let loss = self.score(learner, learner_states, folds, u, weights, None);
                observe_candidate(idx, loss, &mut best, &mut best_loss, &mut multiplicity);
            }
            (best, best_loss, multiplicity)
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
        let mut seen = vec![0usize; 23];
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
        let loss = folds.score(
            &mut learners[0],
            &mut states[0],
            &[0, 1, 2, 3],
            u.view(),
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
                u.view(),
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
}
