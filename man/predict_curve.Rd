\name{predict_curve}
\alias{predict_curve}
\title{Response curves with intervals from a \code{cvb()} fit}
\usage{
predict_curve(fit, outcome = NULL, theta = NULL, level = 0.95)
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
Gives the linear predictor at chosen values of the latent variables, with its standard deviation and interval, and the
probability for a binary outcome. The interval comes from the delta method: the curve is treated as linear in the
parameters around the estimate. The hyperparameters are held at their mode.
}
\details{
For the usual item response models the draws of the fit serve as well. Use this function for a neural predictor
(\code{nn_monotone()}, \code{nn_mlp()}): there, curves computed from draws of the weights are far too wide. In 6 simulated
data sets they were 2.3 times as wide as those of a long HMC run, and the curves of this function 1.1 to 1.2 times.
}
