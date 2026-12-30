\name{jaba_torch_methods}
\alias{jaba_torch_methods}
\alias{cvb}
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
  sparse_curvature = c("auto", "on", "off"),
  align = FALSE,
  compile = "auto",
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
  cov = c("auto", "full", "diag"),
  se = c("auto", "schur", "cond", "qmc"),
  polish = 40L,
  amortized = FALSE,
  hidden = 64L,
  align = FALSE,
  compile = "auto",
  threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)
}
\arguments{
\item{points}{Quadrature points per continuous Layer 1 dimension (at least 3 for \code{cvb()}).}
\item{outer_method}{Layer 3 integration rule: \code{"auto"}, \code{"aghq"}, or \code{"psis"}.}
\item{outer_gh}{Quadrature points per Layer 3 dimension when using \code{"aghq"}.}
\item{S}{Number of posterior draws.}
\item{M}{Number of antithetic PSIS proposal draws for Layer 3.}
\item{k_stop}{Vehtari Pareto-k hard stop for PSIS.}
\item{curvature}{Layer 2 curvature matrix for \code{cvb()}: \code{"auto"}, \code{"hessian"}, \code{"ggn"}, \code{"louis_ggn"}, or \code{"fisher_mc"}.}
\item{louis_gamma}{Optional explicit damping factor in \code{(0, 1]} for \code{curvature = "louis_ggn"}.}
\item{fisher_mc_draws}{Integer number of simulated replicate datasets for \code{curvature = "fisher_mc"} (default \code{32L}).}
\item{sparse_curvature}{Sparse CSC curvature assembly mode for \code{cvb()}: \code{"auto"} (activates for sparse graphs with \code{q_u > 128}), \code{"on"} (force sparse CSC + banded RCM Cholesky), or \code{"off"} (dense).}
\item{K}{Importance / Monte Carlo samples per unit for \code{iwvi()} (\code{K = 1L} = GVA).}
\item{rule}{Layer 1 integration rule for \code{iwvi()}: \code{"mc"} (reparameterized Monte Carlo) or \code{"gh"} (deterministic Gauss-Hermite quadrature).}
\item{batch}{Minibatch unit count for \code{iwvi(rule = "mc")}.}
\item{optimizer}{Optimizer for \code{iwvi()}: \code{"auto"}, \code{"adam"}, or \code{"lbfgs"}.}
\item{steps}{Optimization iterations (Adam steps or L-BFGS-B iterations).}
\item{lr}{Initial Adam learning rate.}
\item{hidden}{Hidden layer width for the amortized recognition network (\code{iwvi(amortized = TRUE)}).}
\item{amortized}{Logical; when \code{TRUE}, \code{iwvi()} trains an amortized PyTorch MLP recognition network.}
\item{align}{Logical; when \code{TRUE}, applies \code{\link[jaba.graph]{align_draws}} to resolve sign-flipping, label-switching, or orthogonal rotational symmetries.}
\item{compile}{PyTorch 2.x \code{torch.compile()} mode: \code{"auto"} (default; enables Inductor kernel fusion on CUDA or large-scale fits), \code{"on"} / \code{TRUE} (force compile; cached across repeated calls in the persistent worker), or \code{"off"} / \code{FALSE} (eager mode).}
\item{cov}{Variational covariance structure for per-unit latents: \code{"auto"}, \code{"full"}, or \code{"diag"}.}
\item{se}{Parameter covariance / SE method: \code{"auto"} (LRVB Schur for ELBO, QMC/Sobol marginal Hessian for \code{iwvi(K > 1, rule = "mc")}), \code{"schur"}, \code{"qmc"}, \code{"cond"}, or \code{"naive"}.}
\item{polish}{Fixed-CRN L-BFGS-B polish iterations prior to Schur-complement SE computation.}
\item{threads}{CPU thread cap for the persistent Python worker (default \code{1L}).}
\item{device}{Compute device: \code{"cpu"} or \code{"cuda"}.}
\item{seed}{Optional integer RNG seed; \code{NULL} draws from R's active RNG stream.}
\item{python}{Optional explicit path to a Python executable.}
\item{...}{Unused; passing \code{objective} raises an error.}
}
\value{
A \code{jaba_method} object for \code{\link[jaba.graph]{fit}}.
}
\description{
Constructs method specifications for collapsed variational Bayes in three layers (\code{cvb}: latent variables
integrated out, a normal approximation of the shared parameters centred where its expected gradient is zero, and
hyperparameters integrated on a grid or by importance sampling; not the CVB algorithm for topic models), unified Importance-Weighted Variational Inference (\code{iwvi}, with
\code{rule = "mc"} or \code{"gh"}; \code{K = 1L} is GVA) over certified \code{jaba.graph} GLLVAM graphs.

To add a method of your own, see \code{\link{register_torch_solver}} and the three commented plugins in
\code{system.file("plugins", package = "jaba.torch")}.
}
