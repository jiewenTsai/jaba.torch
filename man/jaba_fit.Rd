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
  method = c("map", "mml", "ml", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
  inits = list(), coords = NULL, se = TRUE, units = FALSE,
  points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
  fixed = NULL, threads = NULL, maxit = 500L, seed = 1L, checks = TRUE,
  jacobian = FALSE, boundary = TRUE, slope_prior = c("float", "model"), ...)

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
\item{method}{Estimation method: \code{"map"} (default), \code{"mml"} (\code{"ml"} is the same), \code{"laplace"}, \code{"elbo"} or \code{"iwvi"}.
  \code{"map"} is the posterior mode with the priors written in the model (empirical Bayes for the integrated latent
  variables, Bayes modal for the outer parameters); \code{"mml"} ignores the priors of the outer parameters, as mirt
  and TAM do by default. \code{"mala"} and \code{"chees_hmc"} are deprecated: they warn and call \code{\link{jaba_draws}()}.}
\item{se}{Logical: compute standard errors (default \code{TRUE}).}
\item{units}{Logical: compute unit-level posterior summaries / SIR draws.}
\item{points}{Optional integer quadrature points per dimension.}
\item{K}{Optional integer node count (Halton for d >= 4 or IWVI).}
\item{hessian}{Outer Hessian method: \code{"auto"}, \code{"fixed"}, or \code{"exact"}.}
\item{fixed}{Optional named list of outer parameter elements fixed on the natural scale (\code{NA} for free elements).}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{maxit}{Maximum outer optimizer iterations.}
\item{seed}{Integer random seed.}

\item{checks}{Run the default checks (\code{TRUE}). With \code{method = "mml"} or \code{"map"}: the quadrature check
(\code{\link[lumos:lumos-fit]{lumos::lumos_callback_quad_check()}}, two more points, one more evaluation at the estimates); it warns when
the estimates would move by more than 0.5 SE, or, without standard errors, when the objective changes by more
than 0.05 or the information matrix is not positive definite. With \code{"mml"}, \code{"map"} or \code{"laplace"}: the slope
check, which warns when a parameter multiplying a quadrature latent variable is above 5 latent SDs (the
integral then needs many points) or below 0.05 in absolute value. Results are in \code{fit$records$quad_check} and
\code{fit$records$latent_slope}.}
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
\item{jacobian}{With \code{method = "map"}: include the log-Jacobian of the transforms to the unconstrained scale.
  \code{FALSE} (default) gives the mode on the natural scale, as Stan's \code{optimize} and PyMC's \code{find_MAP} do, so a
  prior means what the literature means (for example gamma(2, rate) is the boundary-avoiding prior of Chung et
  al., 2013). The standard errors are then those of the penalized likelihood, not a Laplace approximation of the
  posterior. \code{TRUE} gives the mode on the unconstrained scale; \code{\link{jaba_draws}()} always uses it.}

\item{boundary}{With \code{method = "map"} and \code{jacobian = FALSE}: for the scale (\code{sigma}) of an integrated latent
  variable (\code{quadrature()}, \code{laplace()}) whose prior has positive density at 0 (half_normal, exponential, pc_sd,
  ...), multiply the prior by sigma, the boundary-avoiding gamma(2, 0) kernel (Chung et al., 2013, Psychometrika;
  Stan's prior recommendations for modal estimation), so that the mode is not at sigma = 0. Default \code{TRUE}.}

\item{slope_prior}{With \code{method = "map"}: \code{"float"} (default) replaces the prior of every parameter that multiplies
  a quadrature latent variable (\code{a[item] * theta[person]}, \code{exp(la[item]) * theta[person]}) by the floating prior of
  BILOG (Mislevy & Stocking, 1989): log a ~ normal(mu, 0.5), mu the mean of the log slopes. \code{"model"} keeps the
  priors written in the model. The choices are in \code{fit$records$map}.}

\item{...}{Additional arguments forwarded to \code{lumos::lumos_setup()} or \code{lumos::lumos_fit()}.}
}
\value{
\code{jaba_fit()} returns a \code{lumos_fit}; \code{jaba_check()} a \code{jaba_check_result}; \code{jaba_ranef()} the unit-level posterior list.
}
\description{
Compile, check and fit hierarchical latent-variable models with \pkg{lumos}. \code{jaba_fit()} only optimizes (or fits a variational approximation); sampling is done by \code{jaba_draws()}.
}
