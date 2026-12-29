\name{predict_linearized}
\alias{predict_linearized}
\title{Linearized Laplace / GGN predictive distribution for a \code{cvb()} fit}
\usage{
predict_linearized(fit, outcome = NULL, theta = NULL, level = 0.95)
}
\arguments{
\item{fit}{A \code{jaba_graph_fit} or \code{jaba_torch_fit} object produced by \code{\link{cvb}}.}
\item{outcome}{Optional character name of the outcome variable (defaults to the first outcome).}
\item{theta}{Optional numeric vector or matrix of latent ability values at which to evaluate
predictions (defaults to the fitted posterior unit means \code{unit_scores$mean}).}
\item{level}{Credible interval probability level in \code{(0, 1)} (default \code{0.95}).}
}
\value{
A named list of numeric arrays containing \code{eta_mean}, \code{eta_sd}, \code{eta_lower},
\code{eta_upper}, and (when applicable) \code{prob_mean}, \code{prob_lower},
\code{prob_upper}, or \code{y_sd}.
}
\description{
Computes deterministic function-space predictive means, epistemic standard deviations,
credible intervals, and MacKay probit-approximated probabilities (for binary logit
outcomes) directly through the fitted fit's dense or banded RCM Cholesky factor.
}
