\name{jaba_draws}
\alias{jaba_draws}
\alias{jaba_cut}
\alias{jaba_report}
\title{Posterior draws, two-stage Cut inference and natural-scale reports}
\usage{
jaba_cut(model, data, inits = list(), se = c("corrected", "naive"), ...)

jaba_draws(fit, sampler = c("chees_hmc", "mala"), ...)

jaba_report(fit, level = 0.95)
}
\arguments{
\item{model}{A model from \code{jaba_model()} containing \code{cut()} declarations.}
\item{data}{Named list or data.frame of observed data and sizes.}
\item{inits}{Optional named list of starting values.}
\item{se}{Either \code{"corrected"} (default) or \code{"naive"}.}
\item{fit}{A fit from \code{jaba_fit()} (fitted with \code{se = TRUE} for \code{jaba_draws()}), or draws from \code{jaba_draws()} for \code{jaba_report()}.}
\item{sampler}{Outer sampler: \code{"chees_hmc"} (default) or \code{"mala"}.}
\item{level}{Confidence / credible interval level.}
\item{...}{For \code{jaba_cut()}: generator arguments (\code{points}, \code{coords}, \code{latent}, \code{share}) and arguments of \code{lumos::lumos_setup()} and \code{lumos::lumos_fit()}. For \code{jaba_draws()}: arguments of \code{lumos::lumos_draws()}.}
}
\value{
\code{jaba_cut()} returns a list with the two stage fits and the corrected covariance matrix, \code{jaba_draws()} a \code{lumos_draws} object, and \code{jaba_report()} a data.frame of natural-scale estimates, standard errors and intervals.
}
\description{
The estimation engine is in \pkg{lumos} (see \code{?lumos::lumos_fit}); these functions compile a \code{jaba_model()} and call it.
}
