# jaba.torch

**Thin R bridge to the `pyjaba` float64 PyTorch + SciPy 3-layer GLLVAM inference engine.**

Version: 1.0.0. Status: under active development (not yet on CRAN).

`jaba.torch` brings deterministic and semi-deterministic 3-layer Bayesian and latent-variable inference (`variational()`) to any certified [`jaba.graph`](https://github.com/jiewenTsai/jaba.graph) graph—with **zero C++ compilation**, **zero R `torch` dependency**, and **zero `lumos` ABI coupling**. Following a `cmdstanr`-style architecture, it manages a fork-safe persistent Python subprocess worker via `processx` and binary Fortran-order IPC, powered directly by the [`pyjaba`](https://github.com/jiewenTsai/pyjaba) runtime core.

## Key Features

- **The posterior as an optimisation problem: `variational()`**
  - You write the model, likelihood and priors, and nothing else. Of all distributions in a family, `variational()` finds the one with the smallest *expected loss of the data + distance from the prior*. When the family has every distribution, that is the posterior of Bayes' theorem.
  - One family for each layer: `theta` (latent variables of a unit) `"exact"` or `"normal"`, `parameters` `"normal"` or `"point"`, `hyper` `"exact"` or `"point"`. What you leave out follows from the graph, and the fit prints what was used.

| `theta` | `parameters` | `hyper` | known as |
|---|---|---|---|
| `"exact"` | `"normal"` | `"exact"` | normal approximation after the latent variables are integrated out (default up to 3 latent variables) |
| `"exact"` | `"point"` | `"point"` | posterior mode; with `prior = FALSE` marginal maximum likelihood |
| `"normal"` | `"point"` | `"point"` | Gaussian variational approximation (`K = 1`), importance weighted (`K > 1`); default above 3 |
| `"normal"` | `"normal"` | `"exact"` | as the first row, for any number of latent variables |

Random effects (parameters whose mean or sd is unknown) always keep a distribution. `parameters = c(b = "normal")` asks for one for a single variable.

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
f <- fit(g, variational(seed = 42L))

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

What the objective gets, for N units and d latent dimensions (`z` is standard normal under the prior):

| `ctx.` | Shape | What it is |
|---|---|---|
| `params["b"]` | as in the model | a parameter on its own scale |
| `sample_z(K, return_log_q=True)` | `[N, K, d]`, `[N, K]` | draws of q, and log q of each |
| `log_joint(z)` | `[N, K]` | log p(answers of the unit, z) |
| `log_lik(z)` | `[N, K]` | log p(answers of the unit given z) |
| `mu`, `log_sd`, `L` | `[N, d]`, `[N, d]`, `[N, d, d]` | the normal q: mean, log sd, Cholesky factor |
| `kl_neg`, `entropy` | `[N]` | minus the distance of the normal q from the prior; its entropy |
| `elbo_1d_gh()` | `[N]` | the bound for a normal q, by quadrature, for a linear predictor |

Return one number for each unit, `[N]`: larger is better.

### Another distribution for theta

Give `q`, a function that turns `n_phi` free numbers for each unit into a `torch.distributions` object. They start at 0:

```python
from torch.distributions import StudentT

@variational_objective("robust", q=lambda phi: StudentT(5.0, phi[:, :1], 0.7 * phi[:, 1:].exp()), n_phi=2)
def robust(ctx, K=1000):
    z, log_q = ctx.sample_z(K, return_log_q=True)
    return (ctx.log_joint(z) - log_q).mean(dim=1)
```

PyTorch draws, gives log q and all derivatives. When the distribution has quantiles (`icdf()`: `Normal`, `Uniform`, `Weibull`, and
any `TransformedDistribution` of them), `sample_z()` uses evenly spread points and `K = 64` is enough; `StudentT` has none, so it needs
many random draws. [`shash.py`](inst/plugins/shash.py) makes a skewed q this way.

Five commented files in `system.file("plugins", package = "jaba.torch")` go from one line to a neural encoder:

| File | Shows | Same answer from |
|---|---|---|
| `gvaq.py` | an objective in closed form plus quadrature | `variational(theta = "normal", K = 1)` |
| `gva.py` | the same objective by Monte Carlo, for any predictor | the same, up to simulation error |
| `shash.py` | a distribution of your own for theta, here a skewed one | a tighter bound than `K = 1`; one latent dimension |
| `parts.py` | putting the parts together: objective, layer of the units, optimiser | `variational(theta = "normal", K = 64)` |
| `amvi.py` | your own training loop with a neural network | `variational(theta = "normal", amortized = TRUE)` |

## The `jaba` Big 5 Ecosystem

| Package | Language | Role |
|---|---|---|
| **[jaba.graph](https://github.com/jiewenTsai/jaba.graph)** | R | Shared model DSL, `jaba_graph()`, 5-slot GLLVAM view/spec exporter, and post-processing generics. |
| **[pyjaba](https://github.com/jiewenTsai/pyjaba)** | Python | Standalone float64 PyTorch + SciPy 3-layer GLLVAM & MADL inference engine (single source of truth for `jaba.torch`). |
| **[jaba.torch](https://github.com/jiewenTsai/jaba.torch)** | R | **This package.** Thin R bridge (`cmdstanr`-style) driving `pyjaba` via a fork-safe persistent worker (`variational()`). |
| **[jaba.nuts](https://github.com/jiewenTsai/jaba.nuts)** | R | Writes a `jaba_graph()` as a Stan program (`stan_code()`) and samples it with CmdStan: `nuts()`. |
| **[jaba](https://github.com/jiewenTsai/jaba)** | R / Rcpp | Self-contained C++ `gibbs()` (universal MCMC fallback) and `ecm()` (MAP/ML/CML) engine plus psychometric scoring, SE, and diagnostic tools. |

## License

`jaba.torch` is free software under the GNU General Public License, version 3 or later (`GPL (>= 3)`); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.
