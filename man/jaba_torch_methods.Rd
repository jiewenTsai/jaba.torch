\name{jaba_torch_methods}
\alias{jaba_torch_methods}
\alias{cvb}
\alias{iwvi}
\alias{gvaq}
\alias{gva}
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

iwvi(
  K = 16L,
  rule = c("mc", "gh"),
  points = 11L,
  batch = 500L,
  optimizer = c("auto", "adam", "lbfgs"),
  steps = 800L,
  lr = 0.04,
  S = 1000L,
  threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)

gvaq(
  points = 11L,
  optimizer = c("lbfgs", "adam"),
  steps = 200L,
  lr = 0.04,
  S = 1000L,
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
\item{K}{Importance / Monte Carlo samples per unit for \code{iwvi()} (\code{K = 1L} = GVA) and \code{gva()}.}
\item{rule}{Layer 1 integration rule for \code{iwvi()}: \code{"mc"} (reparameterized Monte Carlo for any \code{d_theta}) or \code{"gh"} (deterministic Gauss-Hermite quadrature for \code{d_theta <= 3}).}
\item{batch}{Minibatch unit count for \code{iwvi(rule = "mc")}.}
\item{steps}{Optimization iterations (\code{L-BFGS-B} iterations for \code{rule = "gh"} / \code{gvaq()}, Adam steps for \code{rule = "mc"} / \code{gva()}).}
\item{lr}{Initial Adam learning rate for \code{iwvi()}, \code{gva()}, or \code{gvaq(optimizer = "adam")}.}
\item{optimizer}{Optimizer for \code{iwvi()} / \code{gvaq()}: \code{"auto"} (\code{"lbfgs"} for \code{rule = "gh"}, \code{"adam"} for \code{rule = "mc"}), \code{"lbfgs"}, or \code{"adam"}.}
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
Bayes (\code{cvb}) and unified Importance-Weighted Variational Inference (\code{iwvi},
supporting \code{rule = "mc"} for high-dimensional latents and \code{rule = "gh"} for
deterministic Gauss-Hermite quadrature, with \code{K = 1L} recovering GVA), plus thin
aliases (\code{gvaq}, \code{gva}) over certified \code{jaba.ir} GLLVAM graphs.
}
