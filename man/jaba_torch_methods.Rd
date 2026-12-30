\name{jaba_torch_methods}
\alias{jaba_torch_methods}
\alias{cvb}
\alias{mml}
\alias{iwvi}
\title{PyTorch-based GLLVAM inference methods for \code{fit()}}
\usage{
cvb(
  n_points = 11L,
  outer_method = c("auto", "aghq", "psis"),
  outer_n_points = 5L,
  draws = 1000L,
  outer_draws = 800L,
  k_stop = 0.7,
  curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"),
  louis_gamma = NULL,
  fisher_draws = 32L,
  sparse_curvature = c("auto", "on", "off"),
  align = FALSE,
  compile = "auto",
  num_threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)

mml(
  n_points = 11L,
  max_iter = NULL,
  draws = 1000L,
  compile = "auto",
  num_threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)

iwvi(
  K = NULL,
  rule = NULL,
  n_points = NULL,
  batch_size = NULL,
  max_iter = NULL,
  lr = NULL,
  draws = 1000L,
  cov = c("auto", "full", "diag"),
  se = c("auto", "schur", "cond", "qmc"),
  polish = NULL,
  amortized = FALSE,
  hidden = NULL,
  align = FALSE,
  compile = "auto",
  num_threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL,
  ...
)
}

\arguments{
\item{n_points}{Quadrature points per latent dimension: 11 by default, at least 3 for \code{cvb()} and 5 for \code{iwvi()}. Not used by \code{rule = "mc"}.}

\item{outer_method}{How \code{cvb()} integrates the hyperparameters: \code{"aghq"} (a grid), \code{"psis"} (importance sampling), or \code{"auto"} (a grid for at most 3).}

\item{outer_n_points}{Points per hyperparameter of the grid.}

\item{draws}{Number of posterior draws.}

\item{outer_draws}{Number of proposals of \code{"psis"}.}

\item{k_stop}{Pareto k above which \code{"psis"} stops with an error.}

\item{curvature}{Curvature of the shared parameters: \code{"auto"} is the Hessian, or \code{"louis_ggn"} when the model has a network.}

\item{louis_gamma}{Damping factor in (0, 1] for \code{"louis_ggn"}.}

\item{fisher_draws}{Simulated data sets for \code{curvature = "fisher_mc"}.}

\item{sparse_curvature}{Use a sparse matrix for the curvature.}

\item{align}{Align the draws of models with symmetric solutions, see \code{jaba.graph::align_draws()}.}

\item{compile}{Use \code{torch.compile}: \code{"auto"}, \code{"on"} or \code{"off"}.}

\item{num_threads}{Threads of the Python process.}

\item{device}{\code{"cpu"} or \code{"cuda"}.}

\item{seed}{Seed. By default it is drawn from the random number stream of R.}

\item{python}{Path to a Python executable.}

\item{...}{Not used; an unknown argument is an error.}

\item{K}{Importance samples per unit for \code{iwvi()}: 1 is the Gaussian variational approximation. By default 64, and 16 for Adam and for \code{rule = "gh"}.}

\item{rule}{Nodes for \code{iwvi()}. \code{"mc"} (default), for any number of latent dimensions: with a predictor that is linear in them, natural gradient steps give the normal distribution of each unit, and the parameters are then found on quasi-random nodes with importance weights. For another predictor, or when \code{batch_size} or \code{lr} is given, Adam with new nodes in every step. \code{"gh"}: Gauss-Hermite nodes, for at most 3 dimensions unless \code{K = 1}.}

\item{max_iter}{Largest number of iterations. By default 800 steps of Adam, 400 for \code{rule = "gh"} with \code{K > 1}, and 500 for the other ways and for \code{mml()}.}

\item{batch_size,lr}{For \code{rule = "mc"} and \code{amortized} only: units per step of Adam (default 500, 0 takes all) and its learning rate (default 0.04).}

\item{cov}{Normal distribution of a unit: \code{"full"} or \code{"diag"}. \code{"auto"} is \code{"full"}, except above 8 latent variables with \code{rule = "mc"}.}

\item{se}{\code{"schur"} lets the distributions of the units move with the parameters (\code{K = 1}), \code{"cond"} holds them, \code{"qmc"} uses many quasi-random nodes (\code{rule = "mc"} with \code{K > 1}).}

\item{amortized}{A neural network returns the normal distribution of each unit. It uses the bound of \code{rule = "gh"} with \code{K = 1}.}

\item{hidden,polish}{For \code{amortized} only: width of the network (default 64), and iterations of L-BFGS-B after Adam that free the distributions of the units from it (default 40).}
}
\value{
A \code{jaba_method} object for \code{\link[jaba.graph]{fit}}.
}
\description{
Constructs method specifications for collapsed variational Bayes in three layers (\code{cvb}: latent variables
integrated out, a normal approximation of the shared parameters centred where its expected gradient is zero, and
hyperparameters integrated on a grid or by importance sampling; not the CVB algorithm for topic models), marginal maximum
likelihood (\code{mml}: the same integrals, all parameters at one point and without priors, so \code{logLik()}, \code{AIC()},
\code{BIC()} and \code{anova()} work; a model in which one parameter is the mean or the sd of another one needs \code{cvb()}), unified Importance-Weighted Variational Inference (\code{iwvi}, with
\code{rule = "mc"} or \code{"gh"}; \code{K = 1L} is GVA) over certified \code{jaba.graph} GLLVAM graphs.

To add a method of your own, see \code{\link{register_torch_solver}} and the three commented plugins in
\code{system.file("plugins", package = "jaba.torch")}.
}
