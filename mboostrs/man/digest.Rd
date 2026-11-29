\name{digest}
\alias{digest}
\alias{digest.mboostrs_gamboost}
\alias{digest.mboostrs_glmboost}
\alias{digest.mboostrs_multi_quantile}
\alias{digest.default}
\title{Compact Deterministic Summary Card for mboostrs Objects}
\description{
Returns a compact, deterministic plain-text summary card for fitted
\code{mboostrs} models.
}
\usage{
digest(object, ...)

\method{digest}{mboostrs_gamboost}(object, ...)

\method{digest}{mboostrs_glmboost}(object, ...)

\method{digest}{mboostrs_multi_quantile}(object, ...)

\method{digest}{default}(object, ...)
}
\arguments{
\item{object}{A fitted \code{mboostrs} model.}
\item{...}{Unused additional arguments.}
}
\value{
A length-1 character vector summarizing the fitted model.
}
