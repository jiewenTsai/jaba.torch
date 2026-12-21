\name{jaba_draws}
\alias{jaba_draws}
\alias{jaba_cut}
\alias{jaba_report}
\title{Posterior draws, two-stage Cut inference and natural-scale reports}
\usage{
jaba_cut(model, data, inits = list(), se = c("corrected", "naive"), ...)

jaba_draws(fit, data = NULL, sampler = c("chees_hmc", "mala"), ...)

jaba_report(fit, level = 0.95)
}
\arguments{
\item{model}{A model from \code{jaba_model()} containing \code{cut()} declarations.}
\item{data}{Named list or data.frame of observed data and sizes. For \code{jaba_draws()}: only with a model, not with a fit.}
\item{inits}{Optional named list of starting values.}
\item{se}{Either \code{"corrected"} (default) or \code{"naive"}. When not given, a \code{cut(se = )} in the model decides.}
\item{fit}{For \code{jaba_draws()}: a fit from \code{jaba_fit()} with standard errors, or a model from \code{jaba_model()} / \code{jaba_check()}; a model is first fitted by MAP (with priors and Jacobians) and its covariance preconditions the sampler. For \code{jaba_report()}: a fit or draws.}
\item{sampler}{\code{"chees_hmc"} (default) or \code{"mala"}.}
\item{level}{Confidence / credible interval level.}
\item{...}{For \code{jaba_cut()}: generator arguments (\code{points}, \code{coords}, \code{latent}, \code{share}) and arguments of \code{lumos::lumos_setup()} and \code{lumos::lumos_fit()}. For \code{jaba_draws()}: arguments of \code{lumos::lumos_draws()} (\code{n_chains}, \code{n_warmup}, \code{n_samples}, \code{units}, ...); with a model also arguments of \code{jaba_fit()} for the MAP fit. \code{seed} and \code{threads} go to both.}
}
\value{
\code{jaba_cut()} returns a list with the two stage fits and the corrected covariance matrix, \code{jaba_draws()} a \code{lumos_draws} object (with a model, \code{$map_fit} holds the MAP fit), and \code{jaba_report()} a data.frame of natural-scale estimates, standard errors and intervals.
}
\description{
The estimation engine is in \pkg{lumos} (see \code{?lumos::lumos_fit}); these functions compile a \code{jaba_model()} and call it. Posterior sampling is done only by \code{jaba_draws()}.
}
