# Shared discovery calculations with R formula and data-frame adapters.

.discover_folds <- function(n, folds, seed) {
  if (is.matrix(folds)) {
    if (nrow(folds) != n || ncol(folds) < 2L || any(!is.finite(folds) | folds < 0))
      stop("folds must provide at least two finite non-negative columns over the input rows")
    return(folds)
  }
  if (length(folds) != 1L || !is.finite(folds) || folds < 2L || folds > n || folds != as.integer(folds))
    stop("folds must be an integer between two and the number of rows")
  cv_weights(n, fold_type = "kfold", b = folds, seed = seed)
}

#' @export
explore_table <- function(data, seed = 0L, min_correlation = 0.3) {
  data <- as.data.frame(data)
  categorical <- vapply(data, function(x) is.factor(x) || is.character(x) || is.logical(x),
                        logical(1L))
  values <- vapply(seq_along(data), function(j) {
    x <- data[[j]]
    if (categorical[[j]]) as.double(factor(x)) else as.double(x)
  }, numeric(nrow(data)))
  labels <- function(k) {
    assignment <- .discover_folds(nrow(data), k, seed) == 0
    if (any(rowSums(assignment) != 1L)) stop("expected a partition of the rows")
    max.col(assignment, ties.method = "first")
  }
  halves <- labels(2L)
  assessment <- labels(5L)
  started <- proc.time()[["elapsed"]]
  out <- .Call("wrap__r_table_exploration", names(data), values, as.integer(categorical),
               halves, assessment, as.double(min_correlation), as.integer(seed), PACKAGE = "mboostrs")
  out$elapsed_seconds <- proc.time()[["elapsed"]] - started
  out$partition <- list(association_halves = halves, predictability_folds = assessment)
  out
}

#' @export
accumulated_local_effect <- function(model, data, variable, bins = 10L,
                                     type = "response", parameter = NULL,
                                     weights = NULL, extrapolation = "clip") {
  data <- as.data.frame(data)
  if (!variable %in% names(data) || !is.numeric(data[[variable]]))
    stop("variable must name a numeric column of data")
  x <- as.double(data[[variable]])
  if (length(unique(x)) < 3L) stop("variable needs at least three distinct values")
  w <- if (is.null(weights)) rep.int(1, length(x)) else as.double(weights)
  d <- .Call("wrap__r_ale_design", x, w, as.integer(bins), PACKAGE = "mboostrs")
  predict_at <- function(value) {
    rows <- data[d$rows, , drop = FALSE]
    rows[[variable]] <- value
    arguments <- list(object = model, newdata = rows, type = type,
                      extrapolation = extrapolation, unseen_levels = "average")
    if (!is.null(parameter)) arguments$parameter <- parameter
    ans <- do.call(stats::predict, arguments)
    if (is.list(ans)) stop("parameter must select one distribution parameter")
    as.double(ans)
  }
  curve <- .Call("wrap__r_ale_integrate", d$edges, d$index, w, predict_at(d$low), predict_at(d$high),
                 PACKAGE = "mboostrs")
  list(variable = variable, parameter = parameter, scale = type, edges = d$edges,
       grid = (d$edges[-length(d$edges)] + d$edges[-1L]) / 2,
       bin_index = d$index, observation_effect = curve$effect[d$index],
       effect = curve$effect, local_change = curve$local_change, counts = curve$counts,
       weight_totals = curve$weight_totals)
}

.as_graph_edges <- function(x) {
  if (is.null(x)) return(list())
  if (is.matrix(x) || is.data.frame(x)) {
    if (ncol(x) != 2L) stop("graph edge tables need two columns")
    return(lapply(seq_len(nrow(x)), function(i) as.character(unlist(x[i, , drop = TRUE]))))
  }
  if (!is.list(x)) stop("graph edges must be a list of column-name pairs")
  lapply(x, as.character)
}

#' @export
graph_search <- function(data, target, graph, exposure = NULL,
                         temporal_order = character(), required_edges = NULL,
                         forbidden_edges = NULL, folds = 5L, seed = 0L,
                         mstop = 200L, min_gain = 0.01,
                         contrast = NULL, orientation_budget = 4096L) {
  data <- as.data.frame(data)
  if (!target %in% names(data) || !is.numeric(data[[target]]) || any(!is.finite(data[[target]])))
    stop("target must name a finite numeric response")
  if (anyNA(data)) stop("graph_search needs complete rows")
  if (!is.null(exposure) && (!exposure %in% names(data) || !is.numeric(data[[exposure]])))
    stop("exposure must name a numeric column")
  if (min_gain < 0 || min_gain >= 1) stop("min_gain must be in [0, 1)")
  bag <- .discover_folds(nrow(data), folds, seed)
  features <- setdiff(names(data), target)
  control <- boost_control(mstop = mstop)
  records <- lapply(seq_len(ncol(bag)), function(b) {
    training <- which(bag[, b] > 0)
    assessment <- which(bag[, b] == 0)
    train <- data[training, , drop = FALSE]
    held <- data[assessment, , drop = FALSE]
    candidate <- if (is.function(graph)) graph(train, target) else graph
    proposal <- .Call(
      "wrap__r_graph_candidates", names(data), .as_graph_edges(candidate$directed),
      .as_graph_edges(candidate$undirected), target, exposure, temporal_order,
      .as_graph_edges(required_edges), .as_graph_edges(forbidden_edges),
      as.integer(orientation_budget), PACKAGE = "mboostrs")
    marked <- vapply(proposal$variables, `[[`, "", "column")
    sets <- if (is.null(exposure)) list(marked) else
      lapply(proposal$adjustment_sets, function(cols) c(exposure, unlist(cols)))
    compatible <- length(sets) > 0L
    if (!compatible) sets <- list(marked)
    learners <- vapply(features, function(column) {
      name <- .quote_name(column)
      if (is.numeric(train[[column]]) && length(unique(train[[column]])) >= 8L)
        paste0("bbs(", name, ")")
      else paste0("bols(", name, ")")
    }, "")
    cache <- new.env(parent = emptyenv())
    fitted <- function(columns) {
      columns <- sort(unique(columns))
      rhs <- if (!length(columns)) "1" else paste(learners[columns], collapse = " + ")
      if (exists(rhs, envir = cache, inherits = FALSE)) return(cache[[rhs]])
      formula <- stats::as.formula(paste(.quote_name(target), "~", rhs))
      fit <- gamboost(formula, train, control = control)
      pred <- stats::predict(fit, newdata = held, type = "response", extrapolation = "clip",
                             unseen_levels = "average")
      scale <- max(sqrt(mean(stats::residuals(fit)^2)), .Machine$double.eps)
      loss <- mean(.Call("wrap__r_graph_crps", as.double(held[[target]]),
                         as.double(pred), rep.int(scale, nrow(held)), PACKAGE = "mboostrs"))
      cache[[rhs]] <- list(model = fit, formula = deparse(formula), held_out_crps = loss)
      cache[[rhs]]
    }
    links <- list()
    candidates <- lapply(sets, function(cols) {
      f <- fitted(cols)
      for (var in features) {
        without <- fitted(setdiff(cols, var))$held_out_crps
        with <- fitted(union(cols, var))$held_out_crps
        # A learner that boosting never selected leaves the score unchanged,
        # which says nothing about the variable.
        tested <- var %in% selected(fitted(union(cols, var))$model)
        links[[length(links) + 1L]] <<- list(
          variable = var, graph_link = var %in% marked, without = without, with = with,
          supported = tested && with <= (1 - min_gain) * without,
          note = if (tested) NA_character_ else sprintf(
            "not compared: %s was never selected in %d boosting steps; raise mstop",
            var, as.integer(mstop)))
      }
      row <- list(columns = cols, formula = f$formula, held_out_crps = f$held_out_crps)
      if (!is.null(exposure) && compatible) {
        ends <- if (is.null(contrast))
          as.double(stats::quantile(train[[exposure]], c(.1, .9), na.rm = TRUE)) else contrast
        lo <- hi <- held
        lo[[exposure]] <- ends[1L]
        hi[[exposure]] <- ends[2L]
        pred <- function(rows) stats::predict(f$model, newdata = rows, type = "response",
                                             extrapolation = "clip", unseen_levels = "average")
        row$contrast <- mean(pred(hi) - pred(lo))
        row$endpoints <- ends
      }
      row
    })
    list(fold = b, training_rows = training, assessment_rows = assessment,
         graph = proposal, candidates = candidates, links = links,
         fit_formulas = lapply(as.list(cache), `[[`, "formula"))
  })
  supported <- function(feature, field) {
    votes <- vapply(records, function(fold) {
      rows <- Filter(function(row) identical(row$variable, feature), fold$links)
      length(rows) > 0L && all(vapply(rows, `[[`, FALSE, field))
    }, FALSE)
    sum(votes) > length(votes) / 2
  }
  graph_only <- Filter(function(x) supported(x, "graph_link"), features)
  positive <- Filter(function(x) supported(x, "supported"), features)
  list(target = target, exposure = exposure, metric = "CRPS", folds = records,
       graph_only = graph_only, supported_links = positive, combined = union(graph_only, positive),
       assumptions = "Effect contrasts condition on the candidate graph and its adjustment assumptions.")
}

#' @export
check_declarations <- function(formulas, data, family = NULL, mstop = 200L,
                               folds = 5L, seed = 0L, bins = 10L,
                               contrast = NULL) {
  data <- as.data.frame(data)
  distributional <- !inherits(formulas, "formula")
  if (!distributional) formulas <- list(mu = formulas)
  if (is.null(family)) family <- if (distributional) GaussianLSS() else Gaussian()
  lhs <- all.vars(formulas[[1L]][[2L]])
  if (length(lhs) != 1L || !lhs %in% names(data) || anyNA(data))
    stop("declaration comparisons need complete rows and one plain response")
  control <- boost_control(mstop = mstop)
  bag <- .discover_folds(nrow(data), folds, seed)
  fit <- function(spec, rows) {
    if (distributional) gamboostLSS(spec, rows, families = family, control = control)
    else gamboost(spec[[1L]], rows, family = family, control = control)
  }
  scored <- function(model, held) {
    pred <- stats::predict(model, newdata = held, type = "response", extrapolation = "clip",
                           unseen_levels = "average")
    y <- held[[lhs]]
    if (!distributional) return(c(rmse = sqrt(mean((y - pred)^2))))
    mu <- lss_mean(family, pred)
    lo <- lss_quantile(family, 0.05, pred)
    hi <- lss_quantile(family, 0.95, pred)
    c(nll = mean(lss_deviance_increment(family, y, pred)) / 2,
      rmse = sqrt(mean((y - mu)^2)), coverage = mean(lo <= y & y <= hi), width = mean(hi - lo))
  }
  slope_shapes <- c("increasing", "decreasing", "convex", "concave",
                    "increasing_convex", "increasing_concave", "decreasing_convex", "decreasing_concave")
  out <- list()
  for (name in names(formulas)) {
    form <- formulas[[name]]
    terms <- attr(stats::terms(form, keep.order = TRUE), "term.labels")
    for (j in seq_along(terms)) {
      expr <- str2lang(terms[j])
      if (!is.call(expr) || !identical(expr[[1L]], as.name("bmono"))) next
      args <- as.list(expr)[-1L]
      variable <- as.character(args[[1L]])
      if (length(variable) != 1L || !variable %in% names(data)) next
      shape <- args$constraint
      if (is.null(shape)) shape <- "increasing"
      if (!is.character(shape) || length(shape) != 1L || !shape %in% slope_shapes) next
      solver <- if (!is.null(args$type)) args$type else args$solver
      keep <- names(args) %in% c("knots", "degree", "differences", "df", "by", "center")
      if (length(keep) == 0L) keep <- rep(FALSE, length(args))
      bbs <- as.call(c(list(as.name("bbs"), args[[1L]]), args[keep & seq_along(args) > 1L]))
      terms_u <- terms
      terms_u[j] <- paste(deparse(bbs), collapse = "")
      formulas_u <- formulas
      formulas_u[[name]] <- stats::reformulate(terms_u, response = .quote_name(lhs),
                                              env = environment(form))
      evaluation <- lapply(seq_len(ncol(bag)), function(b) {
        tr <- data[bag[, b] > 0, , drop = FALSE]
        te <- data[bag[, b] == 0, , drop = FALSE]
        list(restricted = scored(fit(formulas, tr), te),
             unrestricted = scored(fit(formulas_u, tr), te))
      })
      criterion <- if (distributional) "nll" else "rmse"
      decision <- .Call(
        "wrap__r_declaration_restriction_cost",
        vapply(evaluation, function(rec) rec$restricted[[criterion]], 0.),
        vapply(evaluation, function(rec) rec$unrestricted[[criterion]], 0.), 0.01, PACKAGE = "mboostrs")
      curve <- accumulated_local_effect(fit(formulas_u, data), data, variable, bins = bins,
                                        parameter = if (distributional) name else NULL)
      endpoints <- if (is.null(contrast)) stats::quantile(data[[variable]], c(.1, .9)) else contrast
      measure <- .Call("wrap__r_ale_shape", curve$edges, curve$local_change, shape,
                       as.double(endpoints[1L]), as.double(endpoints[2L]), PACKAGE = "mboostrs")
      row <- list(variable = variable, parameter = name, shape = shape, scale = "response",
                  enforcement = if (identical(solver, "iterative")) "approximate" else "exact on the fitted spline",
                  prediction_tradeoff = decision$verdict, loss = criterion,
                  mean_paired_loss_change = decision$mean,
                  paired_standard_error = decision$se, fold_scores = evaluation, endpoints = endpoints,
                  curve = curve)
      out[[length(out) + 1L]] <- c(row, measure)
    }
  }
  out
}

#' @export
double_model <- function(mean_formula, spread_formula, data,
                         family = GaussianLSS(), folds = 5L, seed = 0L,
                         mstop = 200L, rounds = 3L, weights = NULL) {
  data <- as.data.frame(data)
  response <- all.vars(mean_formula[[2L]])
  if (length(response) != 1L || !response %in% names(data) || !is.numeric(data[[response]]) ||
      anyNA(data))
    stop("double_model requires a complete frame and one numeric response")
  if (length(rounds) != 1L || !rounds %in% 1:3) stop("rounds must be 1, 2, or 3")
  family_parser <- switch(family$name,
      GaussianLSS = list(name = "GaussianLSS", mean = Gaussian()),
      GammaLSS = list(name = "GammaLSS", mean = GammaReg()),
      NBinomialLSS = list(name = "NBinomialLSS", mean = NBinomial()),
      stop("double_model supports GaussianLSS, GammaLSS and NBinomialLSS"))
  response_values <- as.double(data[[response]])
  bag <- .discover_folds(nrow(data), folds, seed)
  prior <- if (is.null(weights)) rep.int(1, nrow(data)) else as.double(weights)
  if (length(prior) != nrow(data) || any(!is.finite(prior) | prior < 0) || !any(prior > 0))
    stop("weights must be finite, non-negative and aligned, with at least one positive entry")
  spread_column <- make.unique(c(names(data), ".spread_target"))[[ncol(data) + 1L]]
  spread_formula[[2L]] <- as.name(spread_column)
  spread_data <- data
  spread_data[[response]] <- NULL
  control <- boost_control(mstop = mstop)
  means <- current <- prior
  history <- list()
  previous <- NULL
  for (round in seq_len(rounds)) {
    mean_fit <- gamboost(mean_formula, data, family = family_parser$mean,
                         control = control, weights = current)
    totals <- count <- numeric(nrow(data))
    for (j in seq_len(ncol(bag))) {
      tr <- bag[, j] > 0 & current > 0
      te <- bag[, j] == 0
      if (!any(te)) next
      fold <- gamboost(mean_formula, data[tr, , drop = FALSE], family = family_parser$mean,
                       control = control, weights = current[tr] * bag[tr, j])
      p <- stats::predict(fold, newdata = data[te, , drop = FALSE], type = "response",
                          extrapolation = "clip", unseen_levels = "average")
      totals[te] <- totals[te] + p
      count[te] <- count[te] + 1
    }
    valid <- count > 0 & prior > 0
    if (!any(valid)) stop("No positively weighted out-of-fold means for the spread model")
    target <- .Call("wrap__r_double_spread_target", family_parser$name,
                    response_values[valid], totals[valid] / count[valid], PACKAGE = "mboostrs")
    average <- stats::weighted.mean(target, prior[valid])
    if (!is.finite(average) || average <= 0)
      stop("The spread fit needs positive average out-of-fold deviance")
    dispersion_frame <- spread_data[valid, , drop = FALSE]
    dispersion_frame[[spread_column]] <- pmax(target, average * 1e-6, .Machine$double.xmin)
    spread_fit <- gamboost(spread_formula, dispersion_frame, family = GammaReg(),
                           control = control, weights = prior[valid])
    choices <- list(mu = sort(unique(selected(mean_fit))), sigma = sort(unique(selected(spread_fit))))
    history[[round]] <- choices
    means <- current
    if (identical(choices, previous) || round == rounds) break
    previous <- choices
    disp <- stats::predict(spread_fit, newdata = spread_data, type = "response",
                           extrapolation = "clip", unseen_levels = "average")
    if (family_parser$name == "NBinomialLSS")
      disp <- disp * stats::fitted(mean_fit)^2
    current <- .Call("wrap__r_double_mean_weights", prior, as.double(disp), PACKAGE = "mboostrs")
  }
  structure(list(mean_model = mean_fit, spread_model = spread_fit, family = family,
                 rounds = history, location_weights = means, spread_rows = which(valid),
                 spread_target = dispersion_frame[[spread_column]],
                 mean_formula = mean_formula, spread_formula = spread_formula,
                 control = control, folds = bag, seed = seed), class = "mboostrs_double_model")
}

#' @export
predict.mboostrs_double_model <- function(object, newdata, ...) {
  if (length(list(...))) stop("predict(double_model) takes newdata")
  mu <- stats::predict(object$mean_model, newdata = newdata, type = "response",
                       extrapolation = "clip", unseen_levels = "average")
  dispersion <- stats::predict(object$spread_model, newdata = newdata, type = "response",
                               extrapolation = "clip", unseen_levels = "average")
  sigma <- switch(object$family$name, GammaLSS = 1 / dispersion,
                  NBinomialLSS = 1 / pmax(dispersion - 1 / mu, 1e-6),
                  sqrt(dispersion))
  list(mu = mu, sigma = sigma)
}

#' @export
scan_residuals <- function(model, data, response = NULL, groups = NULL, time = NULL,
                           exclude = character(), max_lag = 7L, threshold = 3.5,
                           max_findings = 12L, seed = 0L, max_event_lag = 30L) {
  data <- as.data.frame(data)
  if (is.numeric(model)) {
    residual <- as.double(model)
  } else {
    residual <- as.double(stats::residuals(model))
    if (is.null(response) && inherits(model$formula, "formula"))
      response <- all.vars(model$formula[[2L]])
  }
  if (length(residual) != nrow(data))
    stop("pass one residual per row of data: the rows the model was fitted on")
  unknown <- setdiff(c(groups, time, exclude), names(data))
  if (length(unknown)) stop("data has no column ", paste(unknown, collapse = ", "))
  steps <- double()
  if (!is.null(time)) {
    raw <- as.double(data[[time]])
    distinct <- sort(unique(raw))
    if (anyNA(raw) || length(distinct) < 2L) stop("time needs two distinct values and none missing")
    gaps <- table(diff(distinct))
    steps <- round((raw - distinct[1L]) / as.double(names(gaps)[which.max(gaps)]))
  }
  codes <- if (is.null(groups)) integer() else as.integer(factor(data[[groups]])) - 1L
  if (anyNA(codes)) stop("groups must not be missing")
  if (length(codes) && length(steps) && max_lag > 0L && anyDuplicated(cbind(codes, steps)))
    stop("groups has more than one row at the same time, so earlier values are not defined")
  names_in <- setdiff(names(data), c(response, groups, time, exclude))
  labelled <- vapply(data[names_in], function(x) is.factor(x) || is.character(x), FALSE)
  usable <- labelled | vapply(data[names_in], function(x) is.numeric(x) || is.logical(x), FALSE)
  names_in <- names_in[usable]
  labelled <- labelled[usable]
  x <- vapply(names_in, function(name) {
    v <- data[[name]]
    if (labelled[[name]]) as.double(addNA(factor(v), ifany = TRUE)) - 1 else as.double(v)
  }, double(nrow(data)))
  x <- matrix(x, nrow = nrow(data))
  levels <- vapply(seq_along(names_in), function(j)
    if (labelled[[j]]) as.integer(max(x[, j])) + 1L else 0L, 1L)
  varies <- vapply(seq_along(names_in), function(j) length(unique(x[!is.na(x[, j]), j])) > 1L, FALSE)
  if (!is.null(time)) {
    x <- cbind(x, steps)
    names_in <- c(names_in, time)
    levels <- c(levels, 0L)
    labelled <- c(labelled, TRUE)
    varies <- c(varies, TRUE)
  }
  names_in <- names_in[varies]
  raw <- .Call("wrap__r_residual_scan", residual, x[, varies, drop = FALSE], levels[varies],
               as.integer(!labelled[varies]),
               if (is.null(time)) -1L else length(names_in) - 1L, codes,
               if (length(codes)) max(codes) + 1L else 0L, as.double(steps), as.integer(max_lag),
               as.integer(max_event_lag), as.double(threshold), as.integer(max_findings), as.integer(seed), FALSE, PACKAGE = "mboostrs")
  named <- function(row) {
    at <- unlist(row$columns)
    if (is.null(at)) groups else paste(names_in[at + 1L], collapse = " : ")
  }
  field <- function(name, type) vapply(raw$findings, function(row) {
    value <- row[[name]]
    methods::as(if (is.null(value)) NA else value, type)
  }, methods::as(NA, type))
  findings <- data.frame(kind = field("kind", "character"),
                         columns = vapply(raw$findings, named, ""),
                         form = field("form", "character"), lag = field("lag", "integer"),
                         gain = field("gain", "numeric"), se = field("se", "numeric"),
                         share = field("share", "numeric"), z = field("z", "numeric"))
  findings$detail <- lapply(raw$findings, `[[`, "detail")
  spread <- data.frame(column = vapply(raw$spread, named, ""),
                       ratio = vapply(raw$spread, function(row) as.double(row$ratio), 0),
                       z = vapply(raw$spread, function(row) as.double(row$z), 0))
  list(findings = findings, spread = spread, carry_over = raw$carry_over,
       tested = raw$tested, share = raw$share,
       limits = list(max_lag = as.integer(max_lag),
                     max_event_lag = as.integer(max_event_lag),
                     event_columns = names_in[unlist(raw$event_columns) + 1L]))
}
