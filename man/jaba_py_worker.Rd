\name{jaba_py_worker}
\alias{jaba_py_worker}
\alias{jaba_py_python}
\alias{jaba_py_available}
\alias{jaba_py_sitrep}
\alias{jaba_py_start}
\alias{jaba_py_stop}
\alias{jaba_py_status}
\alias{install_jaba_py}
\title{Manage the persistent Python PyTorch worker for \pkg{jaba.torch}}
\usage{
jaba_py_python(python = NULL)

jaba_py_available(python = NULL)

jaba_py_sitrep(python = NULL)

jaba_py_start(
  num_threads = 1L,
  python = NULL,
  startup_timeout = getOption("jaba.torch.startup_timeout", 60)
)

jaba_py_stop()

jaba_py_status()

install_jaba_py(
  envdir = file.path(tools::R_user_dir("jaba.torch", "data"), "venv"),
  python = NULL,
  torch_index_url = NULL,
  extra_packages = character(),
  reinstall = FALSE
)
}
\arguments{
\item{python}{Optional explicit path to a Python executable.}
\item{num_threads}{Integer CPU thread cap (default \code{1L}).}
\item{startup_timeout}{Maximum seconds to wait for PyTorch startup banner.}
\item{envdir}{Target directory for the managed Python virtual environment.}
\item{torch_index_url}{Optional PyTorch wheel index URL.}
\item{extra_packages}{Optional character vector of additional Python packages.}
\item{reinstall}{Logical; recreate \code{envdir} if it already exists.}
}
\value{
Path, logical availability flag, status data frame, or ready metadata depending on the helper.
}
\description{
Discovery, installation, diagnostics, and lifecycle management for \pkg{jaba.torch}'s
fork-safe persistent Python PyTorch subprocess worker.
}
