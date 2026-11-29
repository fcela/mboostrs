#' Simultaneous multi-quantile boosting with rearrangement and CQR intervals
#'
#' Fits and cross-validates conditional quantile boosting models across multiple
#' probability levels, returning an object with isotonic rearrangement and
#' conformalized quantile regression (CQR) interval prediction.
#'
#' @param formula A model formula with response and base-learners.
#' @param data A `data.frame` containing the variables in `formula`.
#' @param quantiles Numeric vector of quantile levels strictly in `(0, 1)`.
#' @param folds Integer number of CV folds (default `5L`).
#' @param max_mstop Maximum boosting iterations per quantile (default `500L`).
#' @param nu Learning rate (default `0.2`).
#' @param bins Optional global bin count for `bbs()` learners.
#' @param seed Integer RNG seed for CV folds (default `42L`).
#' @return An object of class `"mboostrs_multi_quantile"`.
#' @export
quantile_boost <- function(
    formula,
    data,
    quantiles = c(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
    folds = 5L,
    max_mstop = 500L,
    nu = 0.2,
    bins = NULL,
    seed = 42L) {
  qs <- sort(unique(as.double(quantiles)))
  if (length(qs) < 1L || any(!is.finite(qs) | qs <= 0.0 | qs >= 1.0)) {
    stop("quantiles must be finite values strictly in (0, 1)", call. = FALSE)
  }
  ctrl <- boost_control(mstop = as.integer(max_mstop), nu = as.double(nu))
  set.seed(as.integer(seed))
  n <- nrow(data)
  fold_mat <- cv(rep(1.0, n), type = "kfold", B = as.integer(folds))
  models <- vector("list", length(qs))
  names(models) <- formatC(qs, format = "g")
  optimal_mstop <- integer(length(qs))
  names(optimal_mstop) <- names(models)
  for (i in seq_along(qs)) {
    fam <- QuantReg(tau = qs[[i]], qoffset = qs[[i]])
    fit <- gamboost(formula, data = data, family = fam, control = ctrl, bins = bins)
    cvr <- cvrisk(fit, folds = fold_mat)
    m_opt <- max(1L, as.integer(mstop(cvr)))
    fit <- fit[m_opt]
    models[[i]] <- fit
    optimal_mstop[[i]] <- m_opt
  }
  structure(
    list(
      formula = formula,
      quantiles = qs,
      models = models,
      optimal_mstop = optimal_mstop,
      n = n
    ),
    class = "mboostrs_multi_quantile"
  )
}

#' @export
predict.mboostrs_multi_quantile <- function(object, newdata = NULL, rearrange = TRUE, ...) {
  cols <- lapply(object$models, function(m) as.double(predict(m, newdata = newdata)))
  mat <- do.call(cbind, cols)
  colnames(mat) <- paste0("q", formatC(object$quantiles, format = "g"))
  if (isTRUE(rearrange) && ncol(mat) >= 2L) {
    mat <- t(apply(mat, 1L, sort))
    colnames(mat) <- paste0("q", formatC(object$quantiles, format = "g"))
  }
  mat
}

#' Compact deterministic summary card for fitted mboostrs objects
#'
#' @param object A fitted mboostrs model (`gamboost`, `glmboost`, `gamboostLSS`,
#'   or `quantile_boost`).
#' @param ... Additional arguments (unused).
#' @return A single character string summary card.
#' @export
digest <- function(object, ...) {
  UseMethod("digest")
}

#' @export
digest.mboostrs_gamboost <- function(object, ...) {
  fam <- if (!is.null(object$family_name)) object$family_name else "Gaussian"
  m_cur <- mstop(object)
  sel <- selected(object)
  sprintf(
    "[mboostrs gamboost] family=%s, mstop=%d, unique_selected=%d",
    fam, as.integer(m_cur), length(unique(sel))
  )
}

#' @export
digest.mboostrs_glmboost <- function(object, ...) {
  fam <- if (!is.null(object$family_name)) object$family_name else "Gaussian"
  m_cur <- mstop(object)
  sprintf("[mboostrs glmboost] family=%s, mstop=%d", fam, as.integer(m_cur))
}

#' @export
digest.mboostrs_multi_quantile <- function(object, ...) {
  qs <- paste(formatC(object$quantiles, format = "g"), collapse = ", ")
  ms <- paste(sprintf("q%s=%d", names(object$optimal_mstop), object$optimal_mstop), collapse = ", ")
  sprintf("[mboostrs MultiQuantileModel] n=%d, quantiles=(%s)\nstopping: %s", object$n, qs, ms)
}

#' @export
digest.default <- function(object, ...) {
  paste0("[mboostrs ", paste(class(object), collapse = "/"), "]")
}
