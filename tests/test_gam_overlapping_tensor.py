"""REML fits whose tensor terms overlap their main effects (issue #297)."""

import numpy as np
import polars as pl

import mboostrs as mb


def test_row_order_does_not_change_the_fit():
    """The tensor columns dropped as redundant were chosen by rounding among
    exact ties, so another row order gave another model: fitted values moved
    by up to 0.65 on this design."""
    rng = np.random.default_rng(7)
    n = 500
    x = rng.normal(size=(n, 2))
    data = pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1],
                         "y": x[:, 0] * x[:, 1] + rng.normal(size=n)})
    formula = "y ~ bbs(x1) + bbs(x2) + bbs(x1) %X% bbs(x2)"
    first = mb.gam(formula, data)
    for seed in (1, 2, 3):
        order = np.random.default_rng(seed).permutation(n)
        other = mb.gam(formula, data[order.tolist()])
        np.testing.assert_allclose(other.predict(data), first.predict(data), atol=1e-6)
        assert abs(other.reml_score - first.reml_score) < 1e-6


def test_count_fit_with_a_tensor_term_reaches_the_reml_optimum():
    """The performance iteration only starts the outer iteration, and may stop
    early; the outer iteration must still converge."""
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=(n, 2))
    mu = np.exp(0.8 + 0.5 * np.tanh(x[:, 0]) + 0.3 * x[:, 0] * x[:, 1])
    data = pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1],
                         "y": rng.negative_binomial(1.5, 1.5 / (1.5 + mu))})
    fit = mb.gam("y ~ bbs(x1, knots=8) + bbs(x2, knots=8) + "
                 "bbs(x1, knots=8) %X% bbs(x2, knots=8)", data, family="nbinomial")
    assert fit.convergence["converged"]
    assert fit.convergence["pirls_iterations"] <= 10
    assert np.corrcoef(np.log(mu), fit.predict(data, type="link"))[0, 1] > 0.8
