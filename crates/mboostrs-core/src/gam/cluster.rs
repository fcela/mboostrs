//! Cluster-robust covariance of a REML refit.
//!
//! The model-based covariance `V = A^-1` treats rows as independent. When rows
//! of one cluster (a day, a shop) share something the model leaves out, a
//! column that is constant within clusters has far fewer independent
//! observations than rows, and `V` is too small for it. The sandwich replaces
//! the independence assumption by one about clusters:
//!
//! ```text
//! V_c = V (sum_c s_c s_c') V * C / (C - 1),   s_c = sum_{i in c} x_i dl_i/deta_i
//! ```
//!
//! That is the sampling covariance of the penalized estimate. The Bayesian
//! covariance also holds the smoothing bias, `V - V X'WX V`, which is added
//! back, as mgcv's `vcov.gam(sandwich = TRUE)` does. For several cluster
//! columns the terms are added and those of their intersections subtracted
//! (Cameron, Gelbach and Miller 2011).

use std::collections::HashMap;

use ndarray::{Array1, Array2, ArrayView1};

use super::lss_refit::NewRowsTerm;
use super::reml::{symmetric_eigen, weighted_gram};
use super::{RefitFamily, RefitResult};
use crate::MboostrsError;

/// Codes `0..count` of the combinations of several code vectors.
fn combined(codes: &[&Vec<u32>]) -> (Vec<u32>, usize) {
    let mut seen: HashMap<Vec<u32>, u32> = HashMap::new();
    let out = (0..codes[0].len())
        .map(|i| {
            let next = seen.len() as u32;
            *seen
                .entry(codes.iter().map(|c| c[i]).collect())
                .or_insert(next)
        })
        .collect();
    (out, seen.len())
}

impl RefitResult {
    /// The refit with standard errors that allow dependence within clusters.
    ///
    /// `terms`, `y`, `prior` and `offset` describe the fitting rows and each
    /// entry of `clusters` holds one code per row. The covariance matrices and
    /// the term tests are replaced; the estimates stay.
    pub fn clustered(
        &self,
        terms: &[NewRowsTerm],
        y: ArrayView1<f64>,
        prior: ArrayView1<f64>,
        offset: ArrayView1<f64>,
        family: &RefitFamily,
        clusters: &[Vec<u32>],
    ) -> Result<RefitResult, MboostrsError> {
        let x = self.new_rows_design(terms, true)?;
        let (n, p) = x.dim();
        if clusters.is_empty()
            || clusters.iter().any(|c| c.len() != n)
            || [y.len(), prior.len(), offset.len()].iter().any(|&l| l != n)
        {
            return Err(MboostrsError::Shape(
                "clustered errors need one outcome, weight, offset and cluster per fitting row"
                    .into(),
            ));
        }
        let eta = x.dot(&self.coef) + offset;
        // dl/deta and the expected information of each row.
        let row = |i: usize| -> (f64, f64) {
            let (y, w) = (y[i], prior[i]);
            match family {
                RefitFamily::Gaussian => (w * (y - eta[i]) / self.scale, w / self.scale),
                RefitFamily::Binomial => {
                    let mu = 1.0 / (1.0 + (-eta[i]).exp());
                    (w * (y.max(0.0) - mu), w * mu * (1.0 - mu))
                }
                RefitFamily::Poisson => {
                    let mu = eta[i].exp();
                    (w * (y - mu), w * mu)
                }
                RefitFamily::NegativeBinomial { theta } => {
                    let theta = self.theta.unwrap_or(*theta);
                    let mu = eta[i].exp();
                    let share = theta / (theta + mu);
                    (w * (y - mu) * share, w * mu * share)
                }
                RefitFamily::Gamma => {
                    (w * (y * (-eta[i]).exp() - 1.0) / self.scale, w / self.scale)
                }
                RefitFamily::CoxPH { .. } => (f64::NAN, f64::NAN),
            }
        };
        let (score, information): (Vec<f64>, Vec<f64>) = (0..n).map(row).unzip();
        if score.iter().any(|v| !v.is_finite()) {
            return Err(MboostrsError::Control(
                "clustered errors are available for Gaussian, Binomial, Poisson, NBinomial and \
                 GammaReg refits with finite fitted values"
                    .into(),
            ));
        }
        let information = Array1::from(information);
        let xtwx = weighted_gram(x.view(), information.view());

        let mut meat = Array2::<f64>::zeros((p, p));
        let mut fewest = usize::MAX;
        for set in 1usize..1 << clusters.len() {
            let chosen: Vec<&Vec<u32>> = clusters
                .iter()
                .enumerate()
                .filter(|(k, _)| set >> k & 1 == 1)
                .map(|(_, c)| c)
                .collect();
            let (codes, count) = combined(&chosen);
            if count < 2 {
                return Err(MboostrsError::Control(
                    "clustered errors need at least two clusters".into(),
                ));
            }
            fewest = fewest.min(count);
            let mut sums = Array2::<f64>::zeros((count, p));
            for (i, &c) in codes.iter().enumerate() {
                sums.row_mut(c as usize).scaled_add(score[i], &x.row(i));
            }
            let sign = if chosen.len() % 2 == 1 { 1.0 } else { -1.0 };
            meat.scaled_add(
                sign * count as f64 / (count as f64 - 1.0),
                &sums.t().dot(&sums),
            );
        }
        let mut sampling = self.cov.dot(&meat).dot(&self.cov);
        if clusters.len() > 1 {
            // The subtraction can leave small negative directions.
            let (values, vectors) = symmetric_eigen(&((&sampling + &sampling.t()) / 2.0));
            let kept = values.mapv(|v| v.max(0.0));
            sampling = (&vectors * &kept.insert_axis(ndarray::Axis(0))).dot(&vectors.t());
        }
        let bias = &self.cov - &self.cov.dot(&xtwx).dot(&self.cov);
        let cov = sampling + bias;
        let cov = (&cov + &cov.t()) / 2.0;

        let mut out = self.clone();
        out.cov_corrected = &cov + &(&self.cov_corrected - &self.cov);
        // Columns held at zero carry no variance and no part of a test.
        let kept: Vec<usize> = (0..p).filter(|&j| self.cov[[j, j]] > 0.0).collect();
        let pick = |m: &Array2<f64>| {
            Array2::from_shape_fn((kept.len(), kept.len()), |(i, j)| m[[kept[i], kept[j]]])
        };
        let spans: Vec<(usize, usize)> = self
            .blocks
            .iter()
            .map(|b| {
                let before = |edge: usize| kept.iter().filter(|&&j| j < edge).count();
                (before(b.start), before(b.end))
            })
            .collect();
        let beta = Array1::from_iter(kept.iter().map(|&j| self.coef[j]));
        let residual_df = self.residual_df.map(|_| fewest as f64 - 1.0);
        let tests = super::term_test::block_tests(
            &spans,
            &beta,
            &pick(&self.cov),
            &pick(&xtwx),
            &pick(&cov),
            residual_df,
        );
        for (block, (_, test)) in out.blocks.iter_mut().zip(tests) {
            block.test = Some(test);
        }
        out.cov = cov;
        Ok(out)
    }
}

/// How far residuals of one cluster move together: the sum of the squared
/// cluster totals of the centred residual over its sum of squares, which is 1
/// on average for independent rows, and the excess over 1 in standard errors.
pub fn cluster_dependence(residual: &[f64], codes: &[u32], count: usize) -> (f64, f64) {
    let n = residual.len() as f64;
    let mean = residual.iter().sum::<f64>() / n;
    let (mut totals, mut sizes) = (vec![0.0; count], vec![0.0; count]);
    let mut squares = 0.0;
    for (r, &c) in residual.iter().zip(codes) {
        totals[c as usize] += r - mean;
        sizes[c as usize] += 1.0;
        squares += (r - mean) * (r - mean);
    }
    if squares <= 0.0 {
        return (1.0, 0.0);
    }
    let ratio = totals.iter().map(|t| t * t).sum::<f64>() / squares;
    // The variance of a squared normal total is twice its squared mean.
    let se = (2.0 * sizes.iter().map(|m: &f64| (m / n).powi(2)).sum::<f64>()).sqrt();
    (ratio, (ratio - 1.0) / se)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gam::{try_gam_refit, RefitControl, RefitTerm};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// 40 days of 25 rows with a shock per day and a daily column that has no
    /// effect: the model's error ignores the days, the clustered one matches
    /// the spread of the estimate over data sets.
    #[test]
    fn a_daily_column_gets_the_error_of_forty_days() {
        let (days, each) = (40usize, 25usize);
        let n = days * each;
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let mut normal = || (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0;
        let (mut estimates, mut naive, mut robust) = (Vec::new(), 0.0, 0.0);
        let runs = 200;
        for _ in 0..runs {
            let daily: Vec<f64> = (0..days).map(|_| normal()).collect();
            let shock: Vec<f64> = (0..days).map(|_| 0.6 * normal()).collect();
            let y = Array1::from_shape_fn(n, |i| shock[i / each] + normal());
            let design = Array2::from_shape_fn((n, 1), |(i, _)| daily[i / each]);
            let family = RefitFamily::Gaussian;
            let fit = try_gam_refit(
                vec![RefitTerm {
                    name: "daily".into(),
                    design: design.clone(),
                    penalties: vec![],
                    by: None,
                    variables: vec![],
                }],
                y.view(),
                None,
                None,
                &family,
                &RefitControl::default(),
            )
            .unwrap();
            let terms = [NewRowsTerm {
                raw: design,
                by: None,
                zero_rows_have_no_effect: false,
            }];
            let codes: Vec<u32> = (0..n).map(|i| (i / each) as u32).collect();
            let (ones, zeros) = (Array1::ones(n), Array1::zeros(n));
            let wide = fit
                .clustered(
                    &terms,
                    y.view(),
                    ones.view(),
                    zeros.view(),
                    &family,
                    &[codes],
                )
                .unwrap();
            assert_eq!(wide.coef, fit.coef);
            estimates.push(fit.coef[1]);
            naive += fit.cov[[1, 1]].sqrt() / runs as f64;
            robust += wide.cov[[1, 1]].sqrt() / runs as f64;
        }
        let mean = estimates.iter().sum::<f64>() / runs as f64;
        let spread = (estimates.iter().map(|e| (e - mean).powi(2)).sum::<f64>()
            / (runs as f64 - 1.0))
            .sqrt();
        assert!(naive < 0.45 * spread, "naive {naive} spread {spread}");
        assert!((0.8..1.1).contains(&(robust / spread)), "{robust} {spread}");
    }

    #[test]
    fn dependence_is_one_for_independent_rows_and_large_for_shared_shocks() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut normal = || (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0;
        let codes: Vec<u32> = (0..2000).map(|i| i / 20).collect();
        let alone: Vec<f64> = (0..2000).map(|_| normal()).collect();
        let shock: Vec<f64> = (0..100).map(|_| 0.5 * normal()).collect();
        let shared: Vec<f64> = (0..2000).map(|i| alone[i] + shock[i / 20]).collect();
        let (ratio, z) = cluster_dependence(&alone, &codes, 100);
        assert!(ratio < 1.5 && z.abs() < 3.0);
        let (ratio, z) = cluster_dependence(&shared, &codes, 100);
        assert!(ratio > 3.0 && z > 10.0);
    }
}
