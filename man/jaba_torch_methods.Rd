\name{jaba_torch_methods}
\alias{jaba_torch_methods}
\alias{cvb}
\alias{gva}
\alias{iwvi}
\title{PyTorch-based GLLVAM inference methods for \code{fit()}}
\usage{
cvb(
  points = 11L,
  outer_method = c("auto", "aghq", "psis"),
  outer_gh = 5L,
  S = 1000L,
  M = 800L,
  k_stop = 0.7,
  curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"),
  louis_gamma = NULL,
  fisher_mc_draws = 32L,
  threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)

gva(
  K = 16L,
  steps = 600L,
  lr = 0.04,
  S = 1000L,
  threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)

iwvi(
  K = 16L,
  batch = 500L,
  steps = 800L,
  lr = 0.04,
  S = 1000L,
  threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)
}
\arguments{
\item{points}{Quadrature points per continuous Layer 1 dimension.}
\item{outer_method}{Layer 3 integration rule: \code{"auto"}, \code{"aghq"}, or \code{"psis"}.}
\item{outer_gh}{Quadrature points per Layer 3 dimension when using \code{"aghq"}.}
\item{S}{Number of posterior draws.}
\item{M}{Number of antithetic PSIS proposal draws for Layer 3.}
\item{k_stop}{Vehtari Pareto-k hard stop for PSIS.}
\item{curvature}{Layer 2 curvature matrix for \code{cvb()}: \code{"auto"} (observed sparse \code{"hessian"}), \code{"hessian"}, \code{"ggn"}, \code{"louis_ggn"}, or \code{"fisher_mc"}.}
\item{louis_gamma}{Optional explicit damping factor in \code{(0, 1]} for \code{curvature = "louis_ggn"}.}
\item{fisher_mc_draws}{Integer number of simulated replicate datasets for \code{curvature = "fisher_mc"} (default \code{32L}).}
\item{K}{Monte Carlo / IWAE samples per unit for \code{gva()} and \code{iwvi()}.}
\item{batch}{Minibatch unit count for \code{iwvi()}.}
\item{steps}{Adam optimization steps for \code{gva()} and \code{iwvi()}.}
\item{lr}{Initial learning rate for \code{gva()} and \code{iwvi()}.}
\item{threads}{CPU thread cap for the persistent Python worker (default \code{1L}).}
\item{device}{Compute device: \code{"cpu"} or \code{"cuda"}.}
\item{seed}{Optional integer RNG seed; \code{NULL} draws from R's active RNG stream.}
\item{python}{Optional explicit path to a Python executable.}
\item{...}{Unused; passing \code{objective} raises an error.}
}
\value{
A \code{jaba_method} object for \code{\link[jaba.ir]{fit}}.
}
\description{
Constructs method specifications for three-layer collapsed variational / quadrature-Laplace
Bayes (\code{cvb}), Gaussian variational (\code{gva}), and importance-weighted variational
(\code{iwvi}) inference over certified \code{jaba.ir} GLLVAM graphs.
}
