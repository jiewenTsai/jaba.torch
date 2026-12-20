\name{jaba_fit}
\alias{jaba_fit}
\alias{jaba_check}
\alias{jaba_ranef}
\alias{jaba_weak}
\alias{jaba_profile}
\alias{fit.jaba_dsl}
\alias{fit.jaba_check_result}
\title{Check, fit, and inspect jaba_model() specifications}
\usage{
jaba_check(model, data, inits = list(), coords = NULL, bayes = FALSE)

jaba_fit(model, data = NULL,
  method = c("mml", "map", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
  inits = list(), coords = NULL, se = TRUE, units = FALSE,
  points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
  fixed = NULL, threads = NULL, maxit = 500L, seed = 1L, ...)

jaba_ranef(fit)

jaba_weak(fit, k = 3L, top = 5L)

jaba_profile(fit, par, index = 1L, grid = NULL, n_points = 7L, span = 2,
  level = 0.95, natural = TRUE, ...)

\method{fit}{jaba_dsl}(object, data = NULL, ...)

\method{fit}{jaba_check_result}(object, ...)
}
\arguments{
\item{model}{A model created with \code{jaba_model()}.}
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
\item{fixed}{Optional named list of outer parameter elements fixed on the natural scale (\code{NA} for free elements).}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{maxit}{Maximum outer optimizer iterations.}
\item{seed}{Integer random seed.}
\item{fit}{A fit from \code{jaba_fit()} or draws from \code{jaba_draws()}.}
\item{k}{Number of smallest eigenvalues / flattest directions to display.}
\item{top}{Number of largest loadings to display per direction.}
\item{par}{Outer parameter name to profile.}
\item{index}{Element index within \code{par} (default \code{1L}).}
\item{grid}{Optional numeric vector of natural-scale grid values.}
\item{n_points}{Number of profile grid points when \code{grid} is \code{NULL}.}
\item{span}{Half-width in unconstrained SEs when \code{grid} is \code{NULL}.}
\item{level}{Confidence level for profile likelihood interval (default \code{0.95}).}
\item{natural}{Logical: is \code{grid} (and the reported interval) on the natural scale? Default \code{TRUE}.}
\item{object}{A \code{jaba_dsl} or \code{jaba_check_result} object.}
\item{...}{Additional arguments forwarded to \code{lumos::lumos_setup()}, \code{lumos::lumos_fit()}, or \code{lumos::lumos_draws()}.}
}
\value{
A \code{lumos_fit}, \code{lumos_draws}, \code{jaba_check_result}, or unit-level posterior list.
}
\description{
Unified high-level interface to compile, check, fit, and sample hierarchical latent-variable models on \pkg{torch} and \pkg{lumos}.
}
