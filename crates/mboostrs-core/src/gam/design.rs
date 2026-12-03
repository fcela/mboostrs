//! Designs and penalties of refit terms, built from a recorded recipe so the
//! same basis can be evaluated at the fitting rows and at new rows.
//!
//! A [`TermBasis`] is what a base learner records about its basis: the
//! boundary and knots of a B-spline, whether a linear term has an
//! intercept column, the levels of a random effect, or two such margins
//! combined into a row-wise tensor product. [`TermBasis::design`] evaluates
//! the raw (unconstrained) design at given variable values;
//! [`TermBasis::penalties`] returns the penalties on that raw basis. The
//! refit's sum-to-zero constraint is applied afterwards by
//! [`try_gam_refit`](super::try_gam_refit) and
//! [`block_effect`](super::block_effect).

use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::learners::{
    bspline_basis_extrap, bspline_knots, bspline_knots_from_inner, cyclic_bspline_basis_from_knots,
    cyclic_bspline_knots, cyclic_diff_penalty, diff_penalty, ospline_curvature_penalty,
    ospline_knots_from_inner, validate_inner_knots,
};
use crate::MboostrsError;

/// The recipe of one term's basis.
#[derive(Clone, Debug, PartialEq)]
pub enum TermBasis {
    /// Cubic (or `degree`) B-splines with `n_knots` equally spaced inner
    /// knots on `boundary`, extrapolated linearly outside it, and a
    /// difference penalty of order `differences`. When `cyclic`, the basis
    /// wraps at the boundary knots (periodic) and the penalty is the
    /// circulant difference penalty, mirroring the cyclic `bbs` learner.
    ///
    /// With `inner_knots`, the inner knots sit at those positions instead
    /// (and `n_knots` must be their count). With `ospline`, the basis is the
    /// O-spline of `bbs(knot_placement = "quantile")`: its knot sequence is
    /// extended beyond the boundary at the spacing of the outermost knot
    /// intervals, and the penalty is the integrated squared second
    /// derivative. An O-spline needs `inner_knots`, which a quantile
    /// placement fills with the empirical quantiles of the fitting data.
    Bbs {
        /// Lower and upper boundary knots.
        boundary: (f64, f64),
        /// Number of inner knots.
        n_knots: usize,
        /// Spline degree.
        degree: usize,
        /// Order of the difference penalty.
        differences: usize,
        /// Whether the basis is cyclic (wraps at the boundary knots).
        cyclic: bool,
        /// Explicit inner knot positions, or `None` for `n_knots` equally
        /// spaced ones.
        inner_knots: Option<Vec<f64>>,
        /// Whether the basis is an O-spline (curvature penalty).
        ospline: bool,
    },
    /// A linear term: the column `x`, with a leading column of ones when
    /// `intercept`. Unpenalized, or with a ridge penalty over every column
    /// when `ridge` (R `bols` with a `lambda`).
    Bols {
        /// Whether the design has a column of ones.
        intercept: bool,
        /// Whether the design carries a ridge penalty.
        ridge: bool,
    },
    /// Treatment-coded indicators of a factor used as a `by=` margin: one
    /// column per recorded level except the first (the reference), with a
    /// ridge penalty.
    ByFactor {
        /// The level codes seen at fitting time; the first is the reference.
        levels: Vec<f64>,
    },
    /// One indicator column per level, with a ridge penalty (a Gaussian
    /// random effect).
    Brandom {
        /// The level codes seen at fitting time, in column order.
        levels: Vec<f64>,
    },
    /// Row-wise tensor product of two margins; one penalty per margin
    /// penalty, `P_l (x) I` and `I (x) P_r` (mgcv's `te()` construction).
    Tensor(Box<TermBasis>, Box<TermBasis>),
}

impl TermBasis {
    /// How many variables the basis reads (a tensor reads its margins').
    pub fn n_vars(&self) -> usize {
        match self {
            TermBasis::Tensor(l, r) => l.n_vars() + r.n_vars(),
            _ => 1,
        }
    }

    /// The full knot sequence of an open (non-cyclic) `Bbs` basis.
    fn full_knots(&self) -> Result<Vec<f64>, MboostrsError> {
        let TermBasis::Bbs {
            boundary,
            n_knots,
            degree,
            inner_knots,
            ospline,
            ..
        } = self
        else {
            return Err(MboostrsError::Control(
                "only a B-spline basis has a knot sequence".into(),
            ));
        };
        match (inner_knots, *ospline) {
            (Some(positions), _) => {
                let inner =
                    validate_inner_knots(positions, *boundary).map_err(MboostrsError::Control)?;
                Ok(if *ospline {
                    ospline_knots_from_inner(*boundary, &inner, *degree)
                } else {
                    bspline_knots_from_inner(*boundary, &inner, *degree)
                })
            }
            (None, false) => Ok(bspline_knots(*boundary, *n_knots, *degree)),
            (None, true) => Err(MboostrsError::Control(
                "an O-spline basis needs explicit inner knot positions".into(),
            )),
        }
    }

    /// Number of raw design columns.
    pub fn width(&self) -> usize {
        match self {
            TermBasis::Bbs {
                n_knots,
                degree,
                cyclic,
                inner_knots,
                ..
            } => {
                let n_knots = inner_knots.as_ref().map_or(*n_knots, Vec::len);
                if *cyclic {
                    // The wrapped cyclic basis has one column per inner knot
                    // interval (n_knots + 1), not the n_knots + degree + 1 of
                    // the open basis; see cyclic_bspline_knots.
                    n_knots + 1
                } else {
                    n_knots + degree + 1
                }
            }
            TermBasis::Bols { intercept, .. } => 1 + usize::from(*intercept),
            TermBasis::ByFactor { levels } => levels.len().saturating_sub(1),
            TermBasis::Brandom { levels } => levels.len(),
            TermBasis::Tensor(l, r) => l.width() * r.width(),
        }
    }

    /// The raw design at the rows given by `vars` (one slice per variable,
    /// in the order the margins read them).
    ///
    /// A `Brandom` value that is not a recorded level gives an all-zero row
    /// when `unseen_zero`, and an error otherwise.
    pub fn design(
        &self,
        vars: &[ArrayView1<f64>],
        unseen_zero: bool,
    ) -> Result<Array2<f64>, MboostrsError> {
        if vars.len() != self.n_vars() {
            return Err(MboostrsError::Shape(format!(
                "the term reads {} variable(s); got {}",
                self.n_vars(),
                vars.len()
            )));
        }
        let n = vars[0].len();
        if vars.iter().any(|v| v.len() != n) {
            return Err(MboostrsError::Shape(
                "the term's variables have different lengths".into(),
            ));
        }
        if vars.iter().any(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(MboostrsError::Control(
                "a refit term's variable has a non-finite value".into(),
            ));
        }
        match self {
            TermBasis::Bbs {
                boundary,
                n_knots,
                degree,
                cyclic,
                inner_knots,
                ospline,
                ..
            } => {
                if boundary.0.is_nan() || boundary.1.is_nan() || boundary.0 >= boundary.1 {
                    return Err(MboostrsError::Control(format!(
                        "boundary knots {boundary:?} must be increasing"
                    )));
                }
                let x = vars[0].to_vec();
                if *cyclic {
                    if inner_knots.is_some() || *ospline {
                        return Err(MboostrsError::Control(
                            "a cyclic basis places its knots equidistantly; knot positions \
                             and quantile placement are not available with cyclic=TRUE"
                                .into(),
                        ));
                    }
                    let knots = cyclic_bspline_knots(*boundary, *n_knots, *degree);
                    Ok(cyclic_bspline_basis_from_knots(
                        &x, &knots, *degree, *boundary,
                    ))
                } else {
                    let knots = self.full_knots()?;
                    Ok(bspline_basis_extrap(&x, &knots, *degree, *boundary))
                }
            }
            TermBasis::ByFactor { levels } => {
                let full = TermBasis::Brandom {
                    levels: levels.clone(),
                }
                .design(vars, unseen_zero)?;
                Ok(full.slice(ndarray::s![.., 1..]).to_owned())
            }
            TermBasis::Bols { intercept, .. } => {
                let x = vars[0];
                Ok(if *intercept {
                    Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { 1.0 } else { x[i] })
                } else {
                    Array2::from_shape_fn((n, 1), |(i, _)| x[i])
                })
            }
            TermBasis::Brandom { levels } => {
                let mut design = Array2::<f64>::zeros((n, levels.len()));
                for (i, &value) in vars[0].iter().enumerate() {
                    match levels.iter().position(|&l| l == value) {
                        Some(j) => design[[i, j]] = 1.0,
                        None if unseen_zero => {}
                        None => {
                            return Err(MboostrsError::Control(format!(
                                "level {value} was not in the data the refit was fitted \
                                 on; pass unseen_levels='zero_effect' to predict the \
                                 average group"
                            )))
                        }
                    }
                }
                Ok(design)
            }
            TermBasis::Tensor(left, right) => {
                let k = left.n_vars();
                let a = left.design(&vars[..k], unseen_zero)?;
                let b = right.design(&vars[k..], unseen_zero)?;
                Ok(row_tensor(a.view(), b.view()))
            }
        }
    }

    /// Penalties on the raw basis. An unpenalized basis has none.
    pub fn penalties(&self) -> Vec<Array2<f64>> {
        match self {
            TermBasis::Bbs {
                differences,
                cyclic,
                ospline,
                boundary,
                degree,
                ..
            } => {
                if *cyclic {
                    vec![cyclic_diff_penalty(self.width(), *differences)]
                } else if *ospline {
                    // `design` has already refused knots that do not build.
                    let knots = self.full_knots().unwrap_or_default();
                    vec![ospline_curvature_penalty(&knots, *boundary, *degree)]
                } else {
                    vec![diff_penalty(self.width(), *differences)]
                }
            }
            TermBasis::Bols { ridge, .. } => {
                if *ridge {
                    vec![Array2::eye(self.width())]
                } else {
                    Vec::new()
                }
            }
            TermBasis::ByFactor { .. } => vec![Array2::eye(self.width())],
            TermBasis::Brandom { levels } => vec![Array2::eye(levels.len())],
            TermBasis::Tensor(left, right) => {
                let (qa, qb) = (left.width(), right.width());
                let mut out = Vec::new();
                for p in left.penalties() {
                    out.push(kron(&p, &Array2::eye(qb)));
                }
                for p in right.penalties() {
                    out.push(kron(&Array2::eye(qa), &p));
                }
                out
            }
        }
    }
}

/// Row-wise (Khatri-Rao) tensor product: row `i` is the Kronecker product
/// of row `i` of `a` and row `i` of `b`.
pub fn row_tensor(a: ndarray::ArrayView2<f64>, b: ndarray::ArrayView2<f64>) -> Array2<f64> {
    let (n, qa) = a.dim();
    let qb = b.ncols();
    let mut out = Array2::<f64>::zeros((n, qa * qb));
    for ((mut row, ra), rb) in out.rows_mut().into_iter().zip(a.rows()).zip(b.rows()) {
        for (ja, &va) in ra.iter().enumerate() {
            let base = ja * qb;
            for (jb, &vb) in rb.iter().enumerate() {
                row[base + jb] = va * vb;
            }
        }
    }
    out
}

/// Kronecker product `a (x) b`.
pub fn kron(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (r1, c1) = a.dim();
    let (r2, c2) = b.dim();
    Array2::from_shape_fn((r1 * r2, c1 * c2), |(i, j)| {
        a[[i / r2, j / c2]] * b[[i % r2, j % c2]]
    })
}

/// The map `U` (`p x r`) that centers a penalized design over its rows: the
/// functions `design * U` are orthogonal, over the rows of `design`, to every
/// function in the penalty's null space, and carry an identity penalty.
///
/// The null space of the penalty `K` is spanned by the coefficient vectors
/// `N` with `K N = 0`; the functions `design * N` are the unpenalized part of
/// the term. For the Kronecker-sum penalty of a tensor of two
/// difference-penalized margins they are the products of the margins'
/// polynomials below the penalty order: the constant, both linear functions
/// and their product for second differences. Writing a coefficient vector as
/// `V g + N d`, with `V` the eigenvectors of `K` with positive eigenvalue,
/// the map picks `d` so that `design * (V g + N d)` is orthogonal to
/// `design * N`, and then rescales so that the penalty `U' K U` is the
/// identity. A centered design drops no more than the null space's
/// dimension in columns, and unlike a projection in coefficient space it
/// leaves no component of the unpenalized functions in the fitted surface.
///
/// Prediction at new rows is `new_design * U`. The orthogonality holds over
/// the rows the map was computed from, with equal row weights; smooth
/// functions that are not in the null space remain in the centered term.
pub fn orthogonal_centering_transform(
    design: ArrayView2<f64>,
    penalty: ArrayView2<f64>,
) -> Result<Array2<f64>, MboostrsError> {
    let (rows, cols) = penalty.dim();
    if rows != cols {
        return Err(MboostrsError::Shape(format!(
            "a penalty must be square; got {rows} x {cols}"
        )));
    }
    if design.ncols() != rows {
        return Err(MboostrsError::Shape(format!(
            "the design has {} columns but the penalty is {rows} x {rows}",
            design.ncols()
        )));
    }
    if penalty.iter().any(|v| !v.is_finite()) || design.iter().any(|v| !v.is_finite()) {
        return Err(MboostrsError::Control(
            "the design and the penalty must be finite".into(),
        ));
    }
    let (values, vectors) = symmetric_eigen(&penalty.to_owned());
    let largest = values.iter().copied().fold(0.0_f64, f64::max);
    if largest <= 0.0 {
        return Err(MboostrsError::Control(
            "the penalty has no positive eigenvalue".into(),
        ));
    }
    let threshold = 1e-10 * largest;
    let range: Vec<usize> = (0..rows).filter(|&i| values[i] > threshold).collect();
    let null: Vec<usize> = (0..rows).filter(|&i| values[i] <= threshold).collect();
    let columns = |indices: &[usize]| {
        Array2::from_shape_fn((rows, indices.len()), |(i, j)| vectors[[i, indices[j]]])
    };
    let range_vectors = columns(&range);
    let mut basis = range_vectors.clone();
    if !null.is_empty() {
        let null_vectors = columns(&null);
        let null_design = design.dot(&null_vectors);
        let gram = null_design.t().dot(&null_design);
        let factor = crate::linalg::CachedCholesky::new(&gram).map_err(|_| {
            MboostrsError::Control(
                "the unpenalized functions of the term are linearly dependent over the \
                 data, so they cannot be projected out; a margin needs at least as many \
                 distinct values as its penalty order"
                    .into(),
            )
        })?;
        let delta = factor.solve_mat(&null_design.t().dot(&design.dot(&range_vectors)));
        basis = &range_vectors - &null_vectors.dot(&delta);
    }
    // Whiten: an eigendecomposition of the penalty on the new coordinates.
    let reduced = basis.t().dot(&penalty).dot(&basis);
    let (reduced_values, reduced_vectors) = symmetric_eigen(&reduced);
    let reduced_largest = reduced_values.iter().copied().fold(0.0_f64, f64::max);
    if reduced_values.iter().any(|&v| v <= 1e-10 * reduced_largest) {
        return Err(MboostrsError::Control(
            "the penalty is singular after the unpenalized functions are projected out".into(),
        ));
    }
    let scaled = Array2::from_shape_fn(reduced_vectors.dim(), |(i, j)| {
        reduced_vectors[[i, j]] / reduced_values[j].sqrt()
    });
    Ok(basis.dot(&scaled))
}

/// Eigenvalues and eigenvectors (as columns) of a symmetric matrix.
fn symmetric_eigen(matrix: &Array2<f64>) -> (Vec<f64>, Array2<f64>) {
    let n = matrix.nrows();
    let faer_matrix = faer::Mat::from_fn(n, n, |i, j| matrix[[i, j]]);
    let eig = faer_matrix.selfadjoint_eigendecomposition(faer::Side::Lower);
    let values = eig.s().column_vector();
    let vectors = eig.u();
    (
        (0..n).map(|i| values.read(i)).collect(),
        Array2::from_shape_fn((n, n), |(i, j)| vectors.read(i, j)),
    )
}

/// `transform' * penalty * transform`: a penalty on the coordinates of a
/// reparametrized term. A centered tensor keeps one penalty per margin, each
/// carried through the centering map this way.
pub fn congruence_transform(
    penalty: ArrayView2<f64>,
    transform: ArrayView2<f64>,
) -> Result<Array2<f64>, MboostrsError> {
    if penalty.nrows() != penalty.ncols() || penalty.nrows() != transform.nrows() {
        return Err(MboostrsError::Shape(format!(
            "a {} x {} penalty cannot be carried through a transform with {} rows",
            penalty.nrows(),
            penalty.ncols(),
            transform.nrows()
        )));
    }
    let out = transform.t().dot(&penalty).dot(&transform);
    // Symmetrize against rounding.
    Ok((&out + &out.t()) * 0.5)
}
