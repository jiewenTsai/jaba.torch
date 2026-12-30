# jaba.torch

**Thin R bridge to the `pyjaba` float64 PyTorch + SciPy 3-layer GLLVAM inference engine.**

Version: 1.0.0. Status: under active development (not yet on CRAN).

`jaba.torch` brings deterministic and semi-deterministic 3-layer Bayesian and latent-variable inference (`cvb()`, `iwvi()`) to any certified [`jaba.graph`](https://github.com/jiewenTsai/jaba.graph) graph—with **zero C++ compilation**, **zero R `torch` dependency**, and **zero `lumos` ABI coupling**. Following a `cmdstanr`-style architecture, it manages a fork-safe persistent Python subprocess worker via `processx` and binary Fortran-order IPC, powered directly by the [`pyjaba`](https://github.com/jiewenTsai/pyjaba) runtime core.

## Key Features

- **Two Primary Inference Engines over Certified GLLVAM Graphs**
  - `cvb()`: Collapsed variational Bayes in three layers — Adaptive Gauss-Hermite Quadrature (**AGHQ**) or exact discrete enumeration in Layer 1, the exact Hessian from **Louis' identity** or another curvature (`curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc")`, with `louis_gamma` and `fisher_mc_draws`) + **RCM Cholesky** for a normal approximation in Layer 2, centred on the variational mean rather than the mode, and product **AGHQ** ($\dim(h) \le 3$) or **Vehtari et al. (2024) PSIS** ($\dim(h) \le 15$) with Pareto-$\hat{k}$ diagnostics in Layer 3.
  - `iwvi()`: Unified Importance-Weighted Variational Inference (Domke & Sheldon 2018; non-amortized / auto-decoding) — `rule = "mc"` scales to high-dimensional $d_\theta > 3$ with minibatching (`K = 1L` recovers MC-GVA ELBO); `rule = "gh"` uses deterministic Gauss-Hermite quadrature + L-BFGS-B for $d_\theta \le 3$ (`K = 1L` gives deterministic GVAQ, `K > 1L` gives deterministic importance-weighted GH-VI).
- **Production-Hardened Persistent Python Worker**
  - Per-PID worker pool (`Sys.getpid()` keyed) safe under `parallel::mclapply()` and `SimDesign` / `future` simulation workflows.
  - OS-level `fd-1` protocol isolation and Linux `PR_SET_PDEATHSIG(SIGTERM)` orphan prevention.
  - Automatic thread cap across 7 OpenMP/BLAS/Torch env vars (`num_threads = 1L` default) and periodic worker recycling (`max_jobs`, `max_rss_mb`) for large Monte Carlo studies.
  - Strict Schema v1.0 handshake and lossless binary `data.bin` / `result.bin` transfer.
- **Seamless `jaba.graph` Integration**
  - Full S3 support on `jaba_torch_fit`: `print()`, `summary()`, `coef()`, `vcov()`, `logLik()`, `predict()`, `simulate()`, `smooth_curve()`, `fit_worlds()`, `fit_values()`, and `fit_scores()`.
  - Bit-exact float64 parity with standalone Python [`pyjaba`](https://github.com/jiewenTsai/pyjaba).

## Installation

```r
# install.packages("remotes")
remotes::install_github("jiewenTsai/jaba.graph")
remotes::install_github("jiewenTsai/jaba.torch")
```

### Setting up the Python PyTorch Backend

Run `install_jaba_py()` once to create an isolated virtual environment (automatically prefers `uv` when available on `PATH`, falling back to `python3 -m venv` + `pip`):

```r
library(jaba.torch)
install_jaba_py()     # creates managed venv with torch, numpy, scipy
jaba_py_sitrep()      # verifies Python path, versions, and worker status
```

Alternatively, point `jaba.torch` to any existing Python environment containing `torch`, `numpy`, and `scipy`:

```r
options(jaba.torch.python = "/path/to/venv/bin/python")
# or set environment variable JABA_PY_PYTHON=/path/to/venv/bin/python
```

## Quick Start

```r
library(jaba.graph)
library(jaba.torch)

set.seed(1)
N <- 200L; J <- 8L
person <- rep(seq_len(N), each = J)
item   <- rep(seq_len(J), times = N)
theta  <- rnorm(N)
a      <- exp(seq(-0.3, 0.3, length.out = J))
b      <- seq(-1.2, 1.2, length.out = J)
y      <- rbinom(N * J, 1L, plogis(a[item] * theta[person] - b[item]))
dat    <- list(y = y, person = person, item = item, N = N, J = J)

m <- jaba_model({
  a     ~ lognormal(0, 0.5, dim = J)
  b     ~ normal(0, 2, dim = J)
  theta ~ normal(0, 1, dim = N) |> latent()
  eta   <- a[item] * (theta[person] - b[item])
  y     ~ bernoulli(logit = eta) |> manifest()
})

g <- jaba_graph(m, dat)
f <- fit(g, cvb(n_points = 11L, draws = 1000L, curvature = "auto", seed = 42L))

summary(f)
logLik(f)

# Manage persistent worker lifecycle
jaba_py_status()
jaba_py_stop()
```

## Write your own method in PyTorch

A plugin is one Python file. For a variational method you write the objective of one person; starting values, optimisation,
standard errors, person scores and the result object come from the framework:

```python
from jaba_py.plugin import variational_objective

@variational_objective("gvaq")
def gvaq(ctx):
    return ctx.elbo_1d_gh()  # with the n_points of the fit
```

```r
gvaq <- register_torch_solver("gvaq", file = system.file("plugins/gvaq.py", package = "jaba.torch"))
fit(g, gvaq(n_points = 15L, seed = 1L))
```

Three commented files in `system.file("plugins", package = "jaba.torch")` go from one line to a neural encoder:

| File | Shows | Same answer from |
|---|---|---|
| `gvaq.py` | an objective in closed form plus quadrature | `iwvi(K = 1L, rule = "gh")` |
| `gva.py` | the same objective by Monte Carlo, for any predictor | `iwvi(K = 1L)`, up to simulation error |
| `amvi.py` | your own training loop with a neural network | `iwvi(amortized = TRUE)` |

## The `jaba` Big 5 Ecosystem

| Package | Language | Role |
|---|---|---|
| **[jaba.graph](https://github.com/jiewenTsai/jaba.graph)** | R | Shared model DSL, `jaba_graph()`, 5-slot GLLVAM view/spec exporter, and post-processing generics. |
| **[pyjaba](https://github.com/jiewenTsai/pyjaba)** | Python | Standalone float64 PyTorch + SciPy 3-layer GLLVAM & MADL inference engine (single source of truth for `jaba.torch`). |
| **[jaba.torch](https://github.com/jiewenTsai/jaba.torch)** | R | **This package.** Thin R bridge (`cmdstanr`-style) driving `pyjaba` via a fork-safe persistent worker (`cvb()`, `iwvi()`). |
| **[jaba.nuts](https://github.com/jiewenTsai/jaba.nuts)** | R | Lightweight direct `jaba_graph()` → `RTMB` → `tmbstan` HMC/NUTS backend (`laplace = FALSE/TRUE`) covering both GLLVAM and general models. |
| **[jaba](https://github.com/jiewenTsai/jaba)** | R / Rcpp | Self-contained C++ `gibbs()` (universal MCMC fallback) and `ecm()` (MAP/ML/CML) engine plus psychometric scoring, SE, and diagnostic tools. |

## License

`jaba.torch` is free software under the GNU General Public License, version 3 or later (`GPL (>= 3)`); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.
