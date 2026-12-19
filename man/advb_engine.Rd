\name{advb_engine}
\alias{advb_from_jaba}
\alias{advb_gen_ok}
\alias{advb_setup}
\alias{advb_set_hparams}
\alias{advb_fit}
\alias{advb_mala}
\alias{advb_cut}
\alias{advb_natural}
\alias{advb_report}
\alias{advb_weak}
\alias{advb_profile}
\alias{advb_callback}
\alias{advb_callback_log}
\alias{advb_callback_quad_check}
\alias{advb_callback_mode_check}
\alias{jaba_cut}
\alias{jaba_draws}
\alias{jaba_report}
\alias{print.advb_fit}
\alias{summary.advb_fit}
\alias{coef.advb_fit}
\alias{vcov.advb_fit}
\alias{logLik.advb_fit}
\alias{print.advb_mala}
\alias{summary.advb_mala}
\alias{print.advb_weak}
\alias{print.advb_profile}
\title{Unified SEAD / ADVB estimation and Preconditioned Batched MALA}
\usage{
advb_from_jaba(model, data = NULL, inits = list(), bayes = FALSE,
  latent = c("own", "std"), points = NULL, share = TRUE, check = TRUE, coords = NULL)

advb_gen_ok(m)

advb_setup(module, embedding = c("solved", "learned"),
  objective = c("mml", "laplace", "elbo", "iwae"), d = NULL, points = NULL,
  K = NULL, M = 1L, seed = 1L, psi = NULL, backend = c("auto", "r", "cpp"),
  nodes = c("auto", "grid", "halton"), k_tol = 0.05, k_max = 4096L,
  k_units = 4096L, refine = c("one_step", "none"), iwvi = list(),
  hessian = c("auto", "fixed", "exact"), node_scale = 1.3)

advb_set_hparams(spec, ...)

advb_fit(spec, data, chunk = 1000L, maxit = 500L, callbacks = list(),
  se = FALSE, units = FALSE, threads = NULL, fixed = NULL)

advb_mala(fit, sampler = c("mala", "chees_hmc"), n_chains = 16L, n_warmup = 100L,
  n_samples = 100L, step_size = 0.25, target_accept = NULL, precond = NULL,
  init_sd = 0.2, seed = 1L, threads = NULL, natural = TRUE, units = FALSE,
  unit_draws = 100L, trace = FALSE, space = c("marginal", "joint"), ...)

advb_cut(model, data, inits = list(), se = c("corrected", "naive"), h = 1e-4, ...)

advb_natural(fit)

advb_report(fit, level = 0.95)

advb_weak(fit, k = 3L, top = 5L)

advb_profile(fit, par, index = 1L, grid = NULL, n_points = 7L, span = 2,
  level = 0.95, natural = FALSE, maxit = 500L, threads = NULL)

advb_callback(name, ...)

advb_callback_log(every = 10L)

advb_callback_quad_check(extra = 2L)

advb_callback_mode_check(spread = 2, mass = 1e-3, chunk = 1000L)

jaba_cut(model, data, inits = list(), se = c("corrected", "naive"), ...)

jaba_draws(fit, sampler = c("mala", "chees_hmc"), ...)

jaba_report(fit, level = 0.95)
}
\arguments{
\item{model}{A \code{jaba_model()} object or compiled torch program.}
\item{data}{Named list or data.frame of observed data and sizes.}
\item{inits}{Optional named list of starting values.}
\item{bayes}{Logical: include priors and Jacobians?}
\item{latent}{Latent parameterization (\code{"own"} or \code{"std"}).}
\item{points}{Quadrature points per dimension (grid for d <= 3).}
\item{share}{Logical: deduplicate static data tensors across declarations.}
\item{check}{Logical: verify shape-independence and finiteness at starting values.}
\item{coords}{Optional named list of coordinate labels (DSL v2).}
\item{m}{Object returned by \code{advb_from_jaba()}.}
\item{module}{Functional model from \code{advb_from_jaba()} or \code{torch::nn_module}.}
\item{embedding}{Either \code{"solved"} or \code{"learned"}.}
\item{objective}{One of \code{"mml"}, \code{"laplace"}, \code{"elbo"}, \code{"iwae"}.}
\item{d}{Latent dimension per unit (\code{0} for models without \code{integrate()}/\code{quadrature()}).}
\item{K}{Node count for Halton (d >= 4) or IWVI.}
\item{M}{Number of node groups.}
\item{seed}{Integer random seed.}
\item{psi}{Character vector of shared Laplace latent variable names.}
\item{backend}{One of \code{"auto"}, \code{"r"}, \code{"cpp"}.}
\item{nodes}{One of \code{"auto"}, \code{"grid"}, \code{"halton"}.}
\item{k_tol}{Per-parameter SE stopping tolerance for Halton node doubling.}
\item{k_max}{Maximum Halton node count.}
\item{k_units}{Node count for unit-level posterior summaries.}
\item{refine}{Post-IWVI Newton refinement (\code{"one_step"} or \code{"none"}).}
\item{iwvi}{Named list of IWVI hyperparameters (\code{batch}, \code{steps}, \code{lr}, \code{k_mle}).}
\item{hessian}{Outer Hessian method: \code{"auto"} (default), \code{"fixed"}, or \code{"exact"}.}
\item{node_scale}{Positive scalar scale for shifted-Halton normal nodes (default \code{1.3}).}
\item{spec}{Model specification returned by \code{advb_setup()}.}
\item{chunk}{Maximum number of units per chunk.}
\item{maxit}{Maximum optimizer iterations.}
\item{callbacks}{List of callback objects from \code{advb_callback()}.}
\item{se}{Logical (compute standard errors) or character (\code{"corrected"} / \code{"naive"} for Cut).}
\item{units}{Logical: compute unit-level posterior summaries / SIR draws.}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{fixed}{Optional named list of outer parameter elements fixed on the unconstrained scale (\code{NA} for free elements).}
\item{fit}{An \code{advb_fit} object.}
\item{k}{Number of smallest eigenvalues / flattest directions to display.}
\item{top}{Number of largest loadings to display per direction.}
\item{par}{Outer parameter name to profile.}
\item{index}{Element index within \code{par} (default \code{1L}).}
\item{grid}{Optional numeric vector of grid values.}
\item{n_points}{Number of profile grid points when \code{grid} is \code{NULL}.}
\item{span}{Half-width in unconstrained SEs when \code{grid} is \code{NULL}.}
\item{sampler}{Outer MCMC sampler: \code{"mala"} or \code{"chees_hmc"}.}
\item{n_chains}{Number of parallel chains.}
\item{n_warmup}{Number of warmup iterations.}
\item{n_samples}{Number of post-warmup draws per chain.}
\item{step_size}{Initial MALA / HMC step size.}
\item{target_accept}{Optional target acceptance rate.}
\item{precond}{Optional preconditioning covariance matrix (defaults to \code{fit$vcov}).}
\item{init_sd}{Initial whitened chain jitter SD around \code{fit$par}.}
\item{natural}{Logical: also transform draws to natural parameter scale.}
\item{unit_draws}{Number of outer draws used for SIR unit resampling when \code{units = TRUE}.}
\item{trace}{Logical: print sampler progress.}
\item{space}{Sampling space: \code{"marginal"} (default, unit-level integration + outer MCMC) or \code{"joint"} (joint \code{(phi, psi, u)} sampling via C++ \code{"joint_fg"} without inner mode solving or quadrature).}
\item{h}{Finite-difference step size for Cut cross-Hessian.}
\item{level}{Confidence / credible interval level.}
\item{name}{Callback name.}
\item{every}{Logging interval in evaluations.}
\item{extra}{Extra quadrature points per dimension for \code{advb_callback_quad_check()}.}
\item{spread}{Mode-search perturbation distance for \code{advb_callback_mode_check()}.}
\item{mass}{Relative Laplace mass threshold for flagging secondary modes.}
\item{...}{Additional arguments.}
}
\value{
Fitted \code{advb_fit}, \code{advb_mala}, Cut result list, or natural-scale summary data.frame.
}
\description{
Unified estimation, two-stage Cut inference, and Preconditioned Batched MALA / ChEES-HMC outer sampling engine built on \pkg{jaba.ir} and \pkg{lumos}.
}
