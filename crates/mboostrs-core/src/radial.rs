//! Matérn radial bases with a retained new-location prediction recipe.

use faer::Mat;
use ndarray::{Array1, Array2, ArrayView2};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::MboostrsError;

/// Matérn correlation at smoothness 3/2 and positive range `theta`.
pub fn matern32(distance: f64, theta: f64) -> f64 {
    let r = 3.0_f64.sqrt() * distance / theta;
    if r.is_infinite() {
        return 0.0;
    }
    (1.0 + r) * (-r).exp()
}

/// Radial covariance kernel, each with correlation 1 at distance 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// `exp(-r)`, `r = d / theta`.
    Matern12,
    /// `(1 + sqrt(3) r) exp(-sqrt(3) r)`.
    Matern32,
    /// `(1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)`.
    Matern52,
    /// `exp(-r^2 / 2)`.
    Rbf,
}

impl Kernel {
    /// Parse the names `matern12`, `matern32`, `matern52` and `rbf`.
    pub fn parse(name: &str) -> Result<Self, MboostrsError> {
        match name {
            "matern12" => Ok(Self::Matern12),
            "matern32" => Ok(Self::Matern32),
            "matern52" => Ok(Self::Matern52),
            "rbf" => Ok(Self::Rbf),
            other => Err(MboostrsError::Control(format!(
                "unknown brad kernel {other:?}; expected matern12, matern32, matern52 or rbf"
            ))),
        }
    }

    /// Correlation at `distance` for positive range `theta`.
    pub fn eval(self, distance: f64, theta: f64) -> f64 {
        let r = distance / theta;
        if r.is_infinite() {
            return 0.0;
        }
        match self {
            Self::Matern12 => (-r).exp(),
            Self::Matern32 => matern32(distance, theta),
            Self::Matern52 => {
                let s = 5.0_f64.sqrt() * r;
                (1.0 + s + s * s / 3.0) * (-s).exp()
            }
            Self::Rbf => (-0.5 * r * r).exp(),
        }
    }
}

/// How the centres are chosen among the distinct training rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CentreMethod {
    /// Greedy farthest-point cover starting from the first distinct row.
    Farthest,
    /// A uniform random subset of the distinct rows, drawn with a seeded
    /// generator so the same seed gives the same centres.
    Density {
        /// Seed of the generator that draws the subset.
        seed: u64,
    },
}

/// Construction options for [`RadialBasis::build`].
#[derive(Clone, Debug)]
pub struct RadialOptions {
    /// Maximum number of centres (capped at the number of distinct rows).
    pub knots: usize,
    /// Radial kernel.
    pub kernel: Kernel,
    /// Centre placement.
    pub centre_method: CentreMethod,
    /// Explicit range, used as given in the transformed coordinates.
    pub theta: Option<f64>,
    /// Multiplier on the median positive centre distance, used when `theta`
    /// is `None` and the configuration is not the legacy one.
    pub theta_scale: f64,
    /// Standardize each coordinate by its training mean and population SD
    /// (an SD of at most 1e-12 is replaced by 1).
    pub standardize: bool,
    /// Per-coordinate relevance weights. The core divides them by their RMS,
    /// so only their ratios matter, and multiplies the (standardized)
    /// coordinates by the normalized values.
    pub weights: Option<Vec<f64>>,
}

impl RadialOptions {
    /// Legacy configuration: Matérn 3/2, farthest centres, no scaling, no
    /// weights, and the R-parity effective range when `theta` is `None`.
    pub fn legacy(knots: usize, theta: Option<f64>) -> Self {
        Self {
            knots,
            kernel: Kernel::Matern32,
            centre_method: CentreMethod::Farthest,
            theta,
            theta_scale: 1.0,
            standardize: false,
            weights: None,
        }
    }

    fn is_legacy(&self) -> bool {
        !self.standardize
            && self.weights.is_none()
            && self.kernel == Kernel::Matern32
            && self.centre_method == CentreMethod::Farthest
            && self.theta_scale == 1.0
    }
}

fn checked_coordinates(x: ArrayView2<'_, f64>) -> Result<(), MboostrsError> {
    if x.ncols() == 0 || x.iter().any(|value| !value.is_finite()) {
        return Err(MboostrsError::Shape(
            "brad coordinates must have columns and be finite".into(),
        ));
    }
    Ok(())
}

fn squared_distance(a: ndarray::ArrayView1<'_, f64>, b: ndarray::ArrayView1<'_, f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Range making Matérn correlation `eps` at the training data's diameter.
/// Pair distances are streamed, using constant auxiliary memory.
pub fn effective_range(x: ArrayView2<'_, f64>, eps: f64) -> Result<f64, MboostrsError> {
    checked_coordinates(x)?;
    if !eps.is_finite() || !(0.0..1.0).contains(&eps) || eps == 0.0 {
        return Err(MboostrsError::Control(
            "brad range tolerance must be in (0, 1)".into(),
        ));
    }
    let mut diameter_sq: f64 = 0.0;
    for i in 0..x.nrows() {
        for j in 0..i {
            diameter_sq = diameter_sq.max(squared_distance(x.row(i), x.row(j)));
        }
    }
    if diameter_sq == 0.0 {
        return Ok(1.0);
    }
    let diameter = diameter_sq.sqrt();
    if !diameter.is_finite() {
        return Err(MboostrsError::Shape(
            "brad coordinate distances overflow".into(),
        ));
    }
    let (mut lo, mut hi) = (1e-6 * diameter, 1e3 * diameter);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if matern32(diameter, mid) > eps {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Radial-basis geometry retained independently of fit weights and coefficients.
#[derive(Clone, Debug)]
pub struct RadialBasis {
    /// Lexicographically ordered, distinct, space-filling training centres.
    pub centres: Array2<f64>,
    /// Whitening transform of the centres' covariance matrix: the symmetric
    /// inverse square root (legacy), or the eigenvectors with eigenvalues above
    /// the floor, each divided by the square root of its eigenvalue.
    pub whitening: Array2<f64>,
    /// Kernel range.
    pub theta: f64,
    /// Radial kernel.
    pub kernel: Kernel,
    /// Training means subtracted from the coordinates before distances.
    pub means: Option<Array1<f64>>,
    /// Training scales the centred coordinates are divided by.
    pub scales: Option<Array1<f64>>,
    /// RMS-normalized coordinate weights multiplied in after standardizing.
    pub weights: Option<Array1<f64>>,
}

impl RadialBasis {
    /// Choose centres by deterministic greedy max-min coverage and whiten
    /// their covariance. This retains the project's existing construction;
    /// upstream mboost instead uses fields' stochastic cover.design.
    pub fn new(
        x: ArrayView2<'_, f64>,
        knots: usize,
        theta: Option<f64>,
    ) -> Result<Self, MboostrsError> {
        checked_coordinates(x)?;
        if knots == 0 || x.nrows() == 0 {
            return Err(MboostrsError::Shape(
                "brad requires training rows and at least one knot".into(),
            ));
        }
        let mut rows: Vec<usize> = (0..x.nrows()).collect();
        rows.sort_by(|&i, &j| {
            for k in 0..x.ncols() {
                let order = x[[i, k]].partial_cmp(&x[[j, k]]).unwrap();
                if !order.is_eq() {
                    return order;
                }
            }
            std::cmp::Ordering::Equal
        });
        rows.dedup_by(|a, b| x.row(*a).iter().zip(x.row(*b)).all(|(u, v)| u == v));
        let unique = Array2::from_shape_fn((rows.len(), x.ncols()), |(i, j)| x[[rows[i], j]]);
        let count = knots.min(unique.nrows());
        let mut chosen = if count == unique.nrows() {
            (0..count).collect::<Vec<_>>()
        } else {
            let centroid = ndarray::Array1::from_shape_fn(x.ncols(), |j| {
                unique.column(j).sum() / unique.nrows() as f64
            });
            let first = (0..unique.nrows())
                .min_by(|&a, &b| {
                    squared_distance(unique.row(a), centroid.view())
                        .total_cmp(&squared_distance(unique.row(b), centroid.view()))
                })
                .unwrap();
            let mut selected = vec![first];
            let mut closest: Vec<f64> = unique
                .rows()
                .into_iter()
                .map(|row| squared_distance(row, unique.row(first)))
                .collect();
            for _ in 1..count {
                let mut next = 0;
                for i in 1..closest.len() {
                    if closest[i] > closest[next] {
                        next = i;
                    }
                }
                selected.push(next);
                for i in 0..closest.len() {
                    closest[i] = closest[i].min(squared_distance(unique.row(i), unique.row(next)));
                }
            }
            selected
        };
        chosen.sort_unstable();
        let centres = Array2::from_shape_fn((count, x.ncols()), |(i, j)| unique[[chosen[i], j]]);
        let theta = match theta {
            Some(value) => value,
            None => effective_range(x, 1e-3)?,
        };
        if !theta.is_finite() || theta <= 0.0 {
            return Err(MboostrsError::Control(
                "brad theta must be finite and positive".into(),
            ));
        }
        let covariance = Mat::from_fn(count, count, |i, j| {
            matern32(
                squared_distance(centres.row(i), centres.row(j)).sqrt(),
                theta,
            )
        });
        let eigen = covariance.selfadjoint_eigendecomposition(faer::Side::Lower);
        let vectors = eigen.u();
        let values = eigen.s().column_vector();
        let whitening = Array2::from_shape_fn((count, count), |(i, j)| {
            (0..count)
                .map(|k| vectors.read(i, k) * vectors.read(j, k) / values.read(k).max(1e-10).sqrt())
                .sum()
        });
        Ok(Self::from_parts(centres, whitening, theta))
    }

    /// A retained Matérn 3/2 recipe without coordinate transforms.
    pub fn from_parts(centres: Array2<f64>, whitening: Array2<f64>, theta: f64) -> Self {
        Self {
            centres,
            whitening,
            theta,
            kernel: Kernel::Matern32,
            means: None,
            scales: None,
            weights: None,
        }
    }

    /// Apply the retained standardization and weights to coordinates.
    fn transform(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, MboostrsError> {
        let p = x.ncols();
        for (label, vector) in [
            ("means", &self.means),
            ("scales", &self.scales),
            ("weights", &self.weights),
        ] {
            if let Some(v) = vector {
                if v.len() != p || v.iter().any(|a| !a.is_finite()) {
                    return Err(MboostrsError::Shape(format!(
                        "brad recipe {label} must be finite with one entry per coordinate"
                    )));
                }
            }
        }
        if self
            .scales
            .as_ref()
            .is_some_and(|s| s.iter().any(|&v| v == 0.0))
        {
            return Err(MboostrsError::Shape(
                "brad recipe scales must be nonzero".into(),
            ));
        }
        Ok(Array2::from_shape_fn(x.dim(), |(i, j)| {
            let mut v = x[[i, j]];
            if let Some(m) = &self.means {
                v -= m[j];
            }
            if let Some(s) = &self.scales {
                v /= s[j];
            }
            if let Some(w) = &self.weights {
                v *= w[j];
            }
            v
        }))
    }

    /// Build the basis for the given options and return it with the training
    /// design. The legacy configuration reproduces [`RadialBasis::new`] bit for
    /// bit. Otherwise: standardize, weight, drop duplicate rows, place centres,
    /// choose the range (explicit, or `theta_scale` times the median positive
    /// centre distance), and whiten the centres' covariance, dropping
    /// eigenvalues at or below `max(1e-7 * largest, 1e-10)`.
    pub fn build(
        x: ArrayView2<'_, f64>,
        options: &RadialOptions,
    ) -> Result<(Self, Array2<f64>), MboostrsError> {
        if options.is_legacy() {
            let basis = Self::new(x, options.knots, options.theta)?;
            let design = basis.design(x)?;
            return Ok((basis, design));
        }
        checked_coordinates(x)?;
        if options.knots == 0 || x.nrows() == 0 {
            return Err(MboostrsError::Shape(
                "brad requires training rows and at least one knot".into(),
            ));
        }
        if !options.theta_scale.is_finite() || options.theta_scale <= 0.0 {
            return Err(MboostrsError::Control(
                "brad theta_scale must be finite and positive".into(),
            ));
        }
        if let Some(t) = options.theta {
            if !t.is_finite() || t <= 0.0 {
                return Err(MboostrsError::Control(
                    "brad theta must be finite and positive".into(),
                ));
            }
        }
        let (n, p) = x.dim();
        let weights = match &options.weights {
            None => None,
            Some(w) => {
                if w.len() != p {
                    return Err(MboostrsError::Shape(format!(
                        "brad weights length ({}) must match number of coordinates ({p})",
                        w.len()
                    )));
                }
                if w.iter().any(|v| !v.is_finite() || *v < 0.0)
                    || w.iter().cloned().fold(0.0, f64::max) <= 0.0
                {
                    return Err(MboostrsError::Control(
                        "brad weights must be finite, non-negative, and not all zero".into(),
                    ));
                }
                let rms = (w.iter().map(|v| v * v).sum::<f64>() / p as f64).sqrt();
                Some(Array1::from_iter(w.iter().map(|v| v / rms.max(1e-12))))
            }
        };
        let (means, scales) = if options.standardize {
            let means = Array1::from_shape_fn(p, |j| x.column(j).sum() / n as f64);
            let scales = Array1::from_shape_fn(p, |j| {
                let variance = x
                    .column(j)
                    .iter()
                    .map(|v| (v - means[j]).powi(2))
                    .sum::<f64>()
                    / n as f64;
                let sd = variance.sqrt();
                if sd > 1e-12 {
                    sd
                } else {
                    1.0
                }
            });
            (Some(means), Some(scales))
        } else {
            (None, None)
        };
        let mut basis = Self {
            centres: Array2::zeros((0, p)),
            whitening: Array2::zeros((0, 0)),
            theta: 1.0,
            kernel: options.kernel,
            means,
            scales,
            weights,
        };
        let work = basis.transform(x)?;

        // Distinct rows in order of first appearance.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            for k in 0..p {
                let o = work[[i, k]].total_cmp(&work[[j, k]]);
                if !o.is_eq() {
                    return o;
                }
            }
            i.cmp(&j)
        });
        let mut firsts: Vec<usize> = Vec::new();
        for &i in &order {
            let duplicate = firsts
                .last()
                .is_some_and(|&l| work.row(l).iter().zip(work.row(i)).all(|(a, b)| a == b));
            if !duplicate {
                firsts.push(i);
            }
        }
        firsts.sort_unstable();
        let pool = Array2::from_shape_fn((firsts.len(), p), |(i, j)| work[[firsts[i], j]]);
        let m = options.knots.min(pool.nrows());

        let chosen: Vec<usize> = match options.centre_method {
            CentreMethod::Density { seed } => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut indices: Vec<usize> = (0..pool.nrows()).collect();
                for i in 0..m {
                    let j = rng.random_range(i..indices.len());
                    indices.swap(i, j);
                }
                let mut picked = indices[..m].to_vec();
                picked.sort_unstable();
                picked
            }
            CentreMethod::Farthest => {
                let mut selected = vec![0usize];
                let mut closest: Vec<f64> = (0..pool.nrows())
                    .map(|i| squared_distance(pool.row(i), pool.row(0)))
                    .collect();
                for _ in 1..m {
                    let mut next = 0;
                    for i in 1..closest.len() {
                        if closest[i] > closest[next] {
                            next = i;
                        }
                    }
                    selected.push(next);
                    for i in 0..closest.len() {
                        closest[i] = closest[i].min(squared_distance(pool.row(i), pool.row(next)));
                    }
                }
                selected
            }
        };
        let centres = Array2::from_shape_fn((m, p), |(i, j)| pool[[chosen[i], j]]);
        let distance = |i: usize, j: usize| squared_distance(centres.row(i), centres.row(j)).sqrt();

        let theta = match options.theta {
            Some(t) => t,
            None => {
                let mut positive: Vec<f64> = Vec::new();
                for i in 0..m {
                    for j in 0..i {
                        let d = distance(i, j);
                        if d > 1e-12 {
                            positive.push(d);
                        }
                    }
                }
                let median = if positive.is_empty() {
                    1.0
                } else {
                    positive.sort_by(|a, b| a.total_cmp(b));
                    let h = positive.len() / 2;
                    if positive.len() % 2 == 1 {
                        positive[h]
                    } else {
                        0.5 * (positive[h - 1] + positive[h])
                    }
                };
                (median * options.theta_scale).max(1e-6)
            }
        };
        let kernel = options.kernel;
        let covariance = Mat::from_fn(m, m, |i, j| kernel.eval(distance(i, j), theta));
        let eigen = covariance.selfadjoint_eigendecomposition(faer::Side::Lower);
        let vectors = eigen.u();
        let values = eigen.s().column_vector();
        let largest = (0..m).map(|k| values.read(k)).fold(f64::MIN, f64::max);
        let floor = (1e-7 * largest).max(1e-10);
        let keep: Vec<usize> = (0..m).filter(|&k| values.read(k) > floor).collect();
        if keep.is_empty() {
            return Err(MboostrsError::Solver(
                "brad centre covariance has no eigenvalue above the floor".into(),
            ));
        }
        let whitening = Array2::from_shape_fn((m, keep.len()), |(i, c)| {
            let k = keep[c];
            vectors.read(i, k) / values.read(k).sqrt()
        });
        basis.centres = centres;
        basis.whitening = whitening;
        basis.theta = theta;
        let design = basis.design(x)?;
        Ok((basis, design))
    }

    /// Rebuild the uncentered, unscaled design at arbitrary new coordinates,
    /// preserving the training centres, range, transforms and whitening.
    pub fn design(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, MboostrsError> {
        checked_coordinates(x)?;
        checked_coordinates(self.centres.view())?;
        let k = self.centres.nrows();
        if k == 0
            || x.ncols() != self.centres.ncols()
            || self.whitening.nrows() != k
            || self.whitening.ncols() == 0
            || self.whitening.iter().any(|v| !v.is_finite())
            || !self.theta.is_finite()
            || self.theta <= 0.0
        {
            return Err(MboostrsError::Shape(
                "invalid brad prediction recipe or coordinate dimensions".into(),
            ));
        }
        let transformed;
        let points = if self.means.is_some() || self.scales.is_some() || self.weights.is_some() {
            transformed = self.transform(x)?;
            transformed.view()
        } else {
            x
        };
        let covariance = Array2::from_shape_fn((points.nrows(), k), |(i, j)| {
            self.kernel.eval(
                squared_distance(points.row(i), self.centres.row(j)).sqrt(),
                self.theta,
            )
        });
        let design = covariance.dot(&self.whitening);
        if design.iter().any(|v| !v.is_finite()) {
            return Err(MboostrsError::Solver("brad design is non-finite".into()));
        }
        Ok(design)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_basis_replays_and_whitens_its_centres() {
        let x = ndarray::arr2(&[[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0., 0.]]);
        let recipe = RadialBasis::new(x.view(), 100, Some(0.5)).unwrap();
        assert_eq!(recipe.centres.nrows(), 4);
        let design = recipe.design(recipe.centres.view()).unwrap();
        let reproduced = design.dot(&design.t());
        for i in 0..4 {
            for j in 0..4 {
                let expected = matern32(
                    squared_distance(recipe.centres.row(i), recipe.centres.row(j)).sqrt(),
                    0.5,
                );
                assert!((reproduced[[i, j]] - expected).abs() < 1e-12);
            }
        }
        let range = effective_range(x.view(), 1e-3).unwrap();
        assert!((matern32(2.0_f64.sqrt(), range) - 1e-3).abs() < 1e-12);
    }

    fn grid() -> Array2<f64> {
        Array2::from_shape_fn((40, 3), |(i, j)| {
            ((i * 7 + j * 13) % 11) as f64 + 0.1 * (i as f64) * (j as f64 + 1.0)
        })
    }

    #[test]
    fn kernels_are_one_at_zero_and_decrease() {
        for kernel in [
            Kernel::Matern12,
            Kernel::Matern32,
            Kernel::Matern52,
            Kernel::Rbf,
        ] {
            assert!((kernel.eval(0.0, 2.0) - 1.0).abs() < 1e-15);
            assert!(kernel.eval(1.0, 2.0) > kernel.eval(3.0, 2.0));
            assert_eq!(kernel.eval(f64::INFINITY, 2.0), 0.0);
        }
        let r: f64 = 0.5;
        assert!((Kernel::Matern12.eval(1.0, 2.0) - (-r).exp()).abs() < 1e-15);
        assert!((Kernel::Rbf.eval(1.0, 2.0) - (-0.5 * r * r).exp()).abs() < 1e-15);
        let s = 5.0_f64.sqrt() * r;
        let expected = (1.0 + s + 5.0 / 3.0 * r * r) * (-s).exp();
        assert!((Kernel::Matern52.eval(1.0, 2.0) - expected).abs() < 1e-15);
        assert!(Kernel::parse("nope").is_err());
    }

    #[test]
    fn every_configuration_replays_and_whitens_centres() {
        let x = grid();
        for kernel in [
            Kernel::Matern12,
            Kernel::Matern32,
            Kernel::Matern52,
            Kernel::Rbf,
        ] {
            for centre_method in [CentreMethod::Farthest, CentreMethod::Density { seed: 3 }] {
                let options = RadialOptions {
                    knots: 12,
                    kernel,
                    centre_method,
                    theta: None,
                    theta_scale: 1.5,
                    standardize: true,
                    weights: Some(vec![1.0, 2.0, 0.5]),
                };
                let (basis, design) = RadialBasis::build(x.view(), &options).unwrap();
                let replay = basis.design(x.view()).unwrap();
                assert_eq!(design, replay);
                // Whitened centre design times its transpose is the retained
                // covariance projected on the kept eigenvectors.
                let centre_design = basis
                    .design(
                        Array2::from_shape_fn(basis.centres.dim(), |(i, j)| {
                            basis.centres[[i, j]] / basis.weights.as_ref().unwrap()[j]
                                * basis.scales.as_ref().unwrap()[j]
                                + basis.means.as_ref().unwrap()[j]
                        })
                        .view(),
                    )
                    .unwrap();
                let gram = centre_design.dot(&centre_design.t());
                for i in 0..gram.nrows() {
                    assert!(
                        (gram[[i, i]] - 1.0).abs() < 1e-3,
                        "{kernel:?} {}",
                        gram[[i, i]]
                    );
                }
            }
        }
    }

    #[test]
    fn whitening_drops_eigenvalues_below_the_floor() {
        // Very smooth RBF on a tight cluster has a numerically low-rank covariance.
        let x = Array2::from_shape_fn((30, 1), |(i, _)| i as f64 * 0.01);
        let options = RadialOptions {
            knots: 30,
            kernel: Kernel::Rbf,
            centre_method: CentreMethod::Farthest,
            theta: Some(5.0),
            theta_scale: 1.0,
            standardize: false,
            weights: None,
        };
        let (basis, _) = RadialBasis::build(x.view(), &options).unwrap();
        assert!(basis.whitening.ncols() < 30);
        assert_eq!(basis.whitening.nrows(), 30);
    }

    #[test]
    fn density_centres_depend_only_on_the_seed() {
        let x = grid();
        let make = |seed| RadialOptions {
            centre_method: CentreMethod::Density { seed },
            ..RadialOptions::legacy(10, None)
        };
        let (a, _) = RadialBasis::build(x.view(), &make(1)).unwrap();
        let (b, _) = RadialBasis::build(x.view(), &make(1)).unwrap();
        let (c, _) = RadialBasis::build(x.view(), &make(2)).unwrap();
        assert_eq!(a.centres, b.centres);
        assert_ne!(a.centres, c.centres);
    }

    #[test]
    fn legacy_options_reproduce_the_legacy_constructor() {
        let x = grid();
        let direct = RadialBasis::new(x.view(), 15, None).unwrap();
        let (built, design) =
            RadialBasis::build(x.view(), &RadialOptions::legacy(15, None)).unwrap();
        assert_eq!(direct.centres, built.centres);
        assert_eq!(direct.whitening, built.whitening);
        assert_eq!(direct.theta, built.theta);
        assert_eq!(design, direct.design(x.view()).unwrap());
    }

    #[test]
    fn bad_weights_are_rejected() {
        let x = grid();
        let mut options = RadialOptions::legacy(5, None);
        options.standardize = true;
        options.weights = Some(vec![1.0, 1.0]);
        assert!(RadialBasis::build(x.view(), &options).is_err());
        options.weights = Some(vec![0.0, 0.0, 0.0]);
        assert!(RadialBasis::build(x.view(), &options).is_err());
    }
}
