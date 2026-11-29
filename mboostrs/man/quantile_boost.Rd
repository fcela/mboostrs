\name{quantile_boost}
\alias{quantile_boost}
\alias{predict.mboostrs_multi_quantile}
\title{Simultaneous Multi-Quantile Boosting}
\description{
Fits and cross-validates conditional quantile boosting models across multiple
probability levels, with row-wise rearrangement to eliminate quantile crossings.
}
\usage{
quantile_boost(
  formula,
  data,
  quantiles = c(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
  folds = 5L,
  max_mstop = 500L,
  nu = 0.2,
  bins = NULL,
  seed = 42L
)

\method{predict}{mboostrs_multi_quantile}(object, newdata = NULL, rearrange = TRUE, ...)
}
\arguments{
\item{formula}{Model formula with response and base-learners.}
\item{data}{A \code{data.frame} containing the variables in \code{formula}.}
\item{quantiles}{Numeric vector of quantile levels strictly in \code{(0, 1)}.}
\item{folds}{Integer number of cross-validation folds.}
\item{max_mstop}{Maximum boosting iterations per quantile.}
\item{nu}{Step size / learning rate.}
\item{bins}{Optional global bin count for \code{bbs()} learners.}
\item{seed}{Integer RNG seed for cross-validation folds.}
\item{object}{A fitted \code{mboostrs_multi_quantile} object.}
\item{newdata}{Optional \code{data.frame} for prediction.}
\item{rearrange}{Logical; if \code{TRUE}, sort predicted quantiles per row.}
\item{...}{Unused additional arguments.}
}
\value{
An object of class \code{"mboostrs_multi_quantile"} for \code{quantile_boost},
or a numeric matrix of predicted quantiles for \code{predict}.
}
