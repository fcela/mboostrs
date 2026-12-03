"""R-parity test for `bbs(x, knots = c(...))`: explicit inner knot positions."""

import mboostrs as mboost
import numpy as np
import pytest
from mboostrs.families import Gaussian

KNOTS = [0.08, 0.15, 0.4, 0.45, 0.8, 0.93]


def _run_r(mstop, nu, center, n=150, seed=7):
    import rpy2.robjects as ro

    r_func = ro.r(
        """
        function(mstop, nu, n, seed, knots, center) {
            library(mboost)
            set.seed(seed)
            x1 <- runif(n, 0, 1)
            y <- sin(2 * pi * x1) + rnorm(n, sd = 0.3)
            fit <- gamboost(
                y ~ bbs(x1, df = 4, knots = knots, center = center),
                data = data.frame(x1 = x1, y = y),
                family = Gaussian(),
                control = boost_control(mstop = mstop, nu = nu)
            )
            grid <- data.frame(x1 = seq(-0.1, 1.1, length.out = 40))
            list(x1 = as.numeric(x1), y = as.numeric(y),
                 fitted = as.numeric(fitted(fit)),
                 risk = as.numeric(risk(fit)),
                 grid = as.numeric(predict(fit, newdata = grid)))
        }
        """
    )
    result = r_func(mstop, nu, n, seed, ro.FloatVector(KNOTS), center)
    return {
        "x1": np.asarray(result[0], dtype=np.float64),
        "y": np.asarray(result[1], dtype=np.float64),
        "fitted": np.asarray(result[2], dtype=np.float64),
        "risk": np.asarray(result[3], dtype=np.float64),
        "grid": np.asarray(result[4], dtype=np.float64),
    }


@pytest.mark.r_parity
@pytest.mark.parametrize("center", [False, True])
def test_bbs_knot_vector_matches_r(center):
    r = _run_r(50, 0.1, center)
    data = {"y": r["y"], "x1": r["x1"]}
    knots = "c(" + ", ".join(repr(k) for k in KNOTS) + ")"
    model = mboost.gamboost(
        f"y ~ bbs(x1, df=4, knots={knots}, center={'TRUE' if center else 'FALSE'})",
        data=data, family=Gaussian(), control=mboost.boost_control(50, 0.1),
    )
    np.testing.assert_allclose(model.risk_, r["risk"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(model.fitted(), r["fitted"], rtol=1e-6, atol=1e-9)
    grid = {"x1": np.linspace(-0.1, 1.1, 40)}
    ours = model.predict(newdata=grid, extrapolation="allow")
    np.testing.assert_allclose(ours, r["grid"], rtol=1e-6, atol=1e-9)
