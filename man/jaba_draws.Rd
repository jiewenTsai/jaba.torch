\name{jaba_draws}
\alias{jaba_draws}
\alias{jaba_report}
\title{Posterior draws and natural-scale reports}
\usage{
jaba_draws(fit, data = NULL, sampler = c("chees_hmc", "mala"), ...)

jaba_report(fit, level = 0.95)
}
\arguments{
\item{data}{Named list or data.frame of observed data and sizes: only with a model, not with a fit.}
\item{fit}{For \code{jaba_draws()}: a fit from \code{jaba_fit()} with standard errors, or a model from \code{jaba_model()} / \code{jaba_check()}; a model is first fitted by MAP (with priors and Jacobians) and its covariance preconditions the sampler. For \code{jaba_report()}: a fit or draws.}
\item{sampler}{\code{"chees_hmc"} (default) or \code{"mala"}.}
\item{level}{Confidence / credible interval level.}
\item{...}{Arguments of \code{lumos::lumos_draws()} (\code{n_chains}, \code{n_warmup}, \code{n_samples}, \code{units}, ...); with a model also arguments of \code{jaba_fit()} for the MAP fit. \code{seed} and \code{threads} go to both.}
}
\value{
\code{jaba_draws()} returns a \code{lumos_draws} object (with a model, \code{$map_fit} holds the MAP fit), and \code{jaba_report()} a data.frame of natural-scale estimates, standard errors and intervals.
}
\description{
The estimation engine is in \pkg{lumos} (see \code{?lumos::lumos_fit}); these functions compile a \code{jaba_model()} and call it. Posterior sampling is done only by \code{jaba_draws()}. With \code{units = TRUE} the draws of the latent variables of each unit come from its continuous posterior, one for every outer draw, so they can be used as plausible values and for quantiles.
}
\details{
The sampler integrates shared variables, such as rater effects, by the Laplace approximation, also when the model marks them with \code{variational()}. A message says so.
}
