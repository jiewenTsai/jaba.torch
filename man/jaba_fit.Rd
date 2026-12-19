\name{jaba_fit}
\alias{jaba_fit}
\alias{jaba_check}
\alias{jaba_ranef}
\alias{fit.jaba_dsl}
\alias{fit.jaba_check_result}
\title{Check, fit, and inspect jaba_model() specifications}
\usage{
jaba_check(model, data, inits = list(), coords = NULL, bayes = FALSE)

jaba_fit(model, data = NULL,
  method = c("mml", "map", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
  inits = list(), coords = NULL, se = TRUE, units = FALSE,
  points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
  threads = NULL, maxit = 500L, seed = 1L, ...)

jaba_ranef(fit)

\method{fit}{jaba_dsl}(object, data = NULL, ...)

\method{fit}{jaba_check_result}(object, ...)
}
\arguments{
\item{model}{A model created with \code{jaba_model()} or \code{advb_from_jaba()}.}
\item{data}{Named list or data.frame of observed data and sizes.}
\item{inits}{Optional named list of starting values.}
\item{coords}{Optional named list of coordinate labels (DSL v2).}
\item{bayes}{Logical: include priors and Jacobians?}
\item{method}{Estimation method: \code{"mml"}, \code{"map"}, \code{"laplace"}, \code{"elbo"}, \code{"iwvi"}, \code{"mala"}, or \code{"chees_hmc"}.}
\item{se}{Logical: compute standard errors (default \code{TRUE}).}
\item{units}{Logical: compute unit-level posterior summaries / SIR draws.}
\item{points}{Optional integer quadrature points per dimension.}
\item{K}{Optional integer node count (Halton for d >= 4 or IWVI).}
\item{hessian}{Outer Hessian method: \code{"auto"}, \code{"fixed"}, or \code{"exact"}.}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{maxit}{Maximum outer optimizer iterations.}
\item{seed}{Integer random seed.}
\item{fit}{An \code{advb_fit} or \code{advb_mala} object fitted with \code{units = TRUE}.}
\item{object}{A \code{jaba_dsl} or \code{jaba_check_result} object.}
\item{...}{Additional arguments forwarded to \code{advb_setup()}, \code{advb_fit()}, or \code{advb_mala()}.}
}
\value{
An \code{advb_fit}, \code{advb_mala}, \code{jaba_check_result}, or unit-level posterior list.
}
\description{
Unified high-level interface to compile, check, fit, and sample hierarchical latent-variable models on \pkg{torch} and \pkg{lumos}.
}
