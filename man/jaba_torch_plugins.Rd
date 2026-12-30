\name{jaba_torch_plugins}
\alias{jaba_torch_plugins}
\alias{torch_solver}
\alias{register_torch_solver}
\alias{list_torch_solvers}
\alias{use_torch_solver_template}
\title{Plugin API for custom PyTorch solvers in \code{jaba.torch}}
\usage{
torch_solver(
  name,
  file = NULL,
  code = NULL,
  ...,
  mode = c("vi", "bayes", "point"),
  max_d_theta = Inf,
  max_C = 1L,
  max_dim_h = 15L,
  has_marginal_lik = FALSE,
  num_threads = 1L,
  device = "cpu",
  seed = NULL,
  python = NULL
)

register_torch_solver(
  name,
  file = NULL,
  code = NULL,
  ...,
  mode = c("vi", "bayes", "point"),
  max_d_theta = Inf,
  max_C = 1L,
  max_dim_h = 15L,
  has_marginal_lik = FALSE
)

list_torch_solvers(python = NULL)

use_torch_solver_template(
  path,
  name = "my_solver",
  kind = c("objective", "optimizer", "neural"),
  overwrite = FALSE
)
}
\arguments{
\item{name}{Registered Python solver name.}
\item{file}{Optional path to an external \code{.py} plugin file.}
\item{code}{Optional character vector of inline Python source code (alternative to \code{file}).}
\item{...}{Default or per-call solver-specific keyword arguments forwarded to Python.}
\item{mode}{Inference mode metadata for \code{jaba.graph}: \code{"vi"}, \code{"bayes"}, or \code{"point"}.}
\item{max_d_theta}{Maximum continuous Layer 1 dimension supported by the plugin.}
\item{max_C}{Maximum discrete Layer 1 states supported by the plugin.}
\item{max_dim_h}{Maximum Layer 3 hyperparameter dimension supported.}
\item{has_marginal_lik}{Logical; whether the plugin returns a valid marginal log-likelihood.}
\item{num_threads}{CPU thread cap for the persistent Python worker (default \code{1L}).}
\item{device}{Compute device (\code{"cpu"} or \code{"cuda"}).}
\item{seed}{Optional integer RNG seed.}
\item{python}{Optional explicit path to a Python executable.}
\item{path}{File path where \code{use_torch_solver_template()} writes the starter \code{.py} file.}
\item{kind}{Template tier: \code{"objective"}, \code{"optimizer"}, or \code{"neural"}.}
\item{overwrite}{Logical; overwrite an existing file in \code{use_torch_solver_template()}.}
}
\value{
\code{torch_solver()} returns a \code{jaba_method} object; \code{register_torch_solver()}
returns a ready-to-call method constructor; \code{list_torch_solvers()} returns a character
vector of solver names; \code{use_torch_solver_template()} invisibly returns the written path.
}
\description{
Load, register, list, and scaffold external Python/PyTorch solver plugins
(via \code{jaba_py.plugin}) directly on certified \code{jaba.graph} GLLVAM graphs.
}
