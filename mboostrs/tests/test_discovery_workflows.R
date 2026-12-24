library(mboostrs)
set.seed(016)
n <- 150L
x <- seq(-1, 1, length.out = n)
g <- rep(seq_len(6), each = 25)
data <- data.frame(x = x, z = rnorm(n), g = factor(g), duplicate = 3 * x)
data$y <- 1 + 2*x + 0.25*data$z + rnorm(n, sd = .2)
audit <- explore_table(data, seed = 7L)
stopifnot("x" %in% unlist(audit$one_column_keys),
          "g" %in% unlist(audit$group_codes),
          length(audit$predictability) == ncol(data),
          any(vapply(audit$replicated_associations,
                     function(row) setequal(unlist(row$columns), c("x", "duplicate")), FALSE)))

fit <- gamboost(y ~ bols(x) + bols(z), data, control = boost_control(mstop = 30))
curve <- accumulated_local_effect(fit, data, "x", bins = 5)
stopifnot(abs(mean(curve$observation_effect)) < 1e-12,
          all(diff(curve$effect) > 0), sum(curve$counts) == nrow(data))

graph <- list(directed = list(c("z", "x"), c("z", "y"), c("x", "y")))
search <- graph_search(data[, c("x", "z", "y")], "y", graph,
                       exposure = "x", folds = 3L, mstop = 25L)
stopifnot(length(search$folds) == 3L, setequal(search$graph_only, c("x", "z")))
for (fold in search$folds) {
  stopifnot(length(intersect(fold$training_rows, fold$assessment_rows)) == 0L,
            identical(unlist(fold$graph$adjustment_sets[[1L]]), "z"))
}

model <- list(mu = y ~ bmono(x, constraint = "increasing_concave", knots = 8) + bols(z),
              sigma = y ~ bols(z))
result <- check_declarations(model, data, mstop = 35L, folds = 3L, bins = 5L,
                             contrast = c(-.5, .5))
stopifnot(length(result) == 1L,
          result[[1L]]$enforcement == "exact on the fitted spline",
          result[[1L]]$parameter == "mu", length(result[[1L]]$fold_scores) == 3L,
          is.finite(result[[1L]]$contrast))

double <- double_model(y ~ bols(x) + bols(z), y ~ bols(x), data, folds = 3L, mstop = 30L)
distribution <- predict(double, data)
stopifnot(length(distribution$mu) == n, all(is.finite(distribution$mu)),
          all(distribution$sigma > 0), length(double$spread_rows) == n,
          length(double$rounds) >= 2L,
          abs(mean(double$location_weights) - 1) < 1e-12)

q <- quantile_boost(y ~ bols(x), data, quantiles = c(.25, .75), folds = 3L, max_mstop = 30L)
qhat <- predict(q, data)
stopifnot(nrow(qhat) == n, ncol(qhat) == 2L, all(is.finite(qhat)), all(qhat[, 1] <= qhat[, 2]))

# A term that boosting never selects is not reported as tested.
short <- graph_search(data[, c("x", "z", "y")], "y", graph, folds = 3L, mstop = 1L)
notes <- unlist(lapply(short$folds, function(f) vapply(f$links, function(l) as.character(l$note), "")))
stopifnot(any(grepl("never selected", notes)), !"z" %in% short$supported_links,
          setequal(search$supported_links, c("x", "z")))

# The residual scan finds a pair without main effects and one shifted group.
panel <- expand.grid(day = 1:120, shop = sprintf("s%02d", 1:15))
panel$a <- rnorm(nrow(panel)); panel$b <- rnorm(nrow(panel)); panel$w <- rnorm(nrow(panel))
panel$y <- panel$w + 0.3 * panel$a * panel$b -
  1.2 * (panel$shop == "s03" & panel$day >= 70) + rnorm(nrow(panel), sd = .4)
base <- gamboost(y ~ bols(w), panel, control = boost_control(mstop = 200))
scan <- scan_residuals(base, panel, groups = "shop", time = "day")
stopifnot(setequal(scan$findings$kind, c("pair", "group shift")),
          scan$findings$columns[scan$findings$kind == "pair"] == "a : b",
          all(scan$findings$z >= 2.5))
# A column of rare events is lagged further than others, and the limits say so.
panel$mail <- rbinom(nrow(panel), 1L, .05)
late <- ave(panel$mail, panel$shop, FUN = function(v) c(rep(0, 12), head(v, -12)))
delayed <- scan_residuals(0.9 * late + rnorm(nrow(panel), sd = .4), panel[c("day", "shop", "mail")],
                          groups = "shop", time = "day")
stopifnot(identical(delayed$findings$kind, "lag"), delayed$limits$max_event_lag == 30L)
quiet <- scan_residuals(rnorm(nrow(panel)), panel, response = "y", groups = "shop", time = "day")
stopifnot(nrow(quiet$findings) == 0L)
