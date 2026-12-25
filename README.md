# jaba.torch

**Writes `jaba_model()` models as lumos functional models and estimates them with lumos (R `torch`).**

`jaba.torch` is built on [`jaba.ir`](https://github.com/jiewenTsai/jaba.ir) (declarative DSL + graph IR) and [`lumos`](https://github.com/jiewenTsai/lumos) (strict float64 C++ libtorch tape, the unit-marginal estimation engines, and batched MCMC). jaba.torch itself is the compiler from the IR to a lumos functional model and the `jaba_*` functions. It estimates hierarchical, psychometric (IRT, MIRT, MNLFA, GRM, DCM/LCA), cross-classified random-effects (CCREM), and dynamic structural equation (DSEM) models with **zero `RTMB`/`TMB` runtime dependency**.

Status: under development. The interface may still change, the package is not on CRAN, and there is no paper describing it yet.

## Three-Layer Architecture

```text
Layer 1: jaba.ir     — Declarative DSL (jaba_model), Graph IR, Parameter Transforms
Layer 2: lumos       — C++ libtorch Tape; unit-marginal engines (lumos_fit: MML, MAP, Laplace, ELBO, IWAE);
                       batched ChEES-HMC/MALA (lumos_draws); diagnostics (lumos_weak, lumos_profile)
Layer 3: jaba.torch  — IR -> lumos functional model compiler; jaba_* API; two-stage Cut
```

## Key Capabilities

- **Stratified Marginalization (`jaba_fit()`, `method = "mml"` (or `"ml"`), `"map"`, `"laplace"`, `"elbo"`, `"iwvi"`)**:
  - **Low-information unit embeddings (`|> quadrature()`, `d = 1..3`)**: per-unit Newton mode search + adaptive Gauss–Hermite quadrature in C++ (`lumos`), avoiding Laplace bias on binary, ordinal, and short-test data.
  - **High-dimensional unit embeddings (`d >= 4`)**: shifted-Halton quasi-Monte Carlo with inflated Gaussian proposal (`gauss_s1.3`, automatic `K` refinement) or `method = "iwvi"`, which ends with up to 3 Newton steps towards the marginal likelihood estimates.
  - **High-information shared effects (`|> laplace()`, `psi` layer)**: crossed raters, items, schools, or time shocks integrated via damped C++ Newton Laplace (`laplace_psi`), with row-by-row fixed-node outer Hessian (`hessian = "auto"`).
  - **Discrete latent classes (`|> enumerate()`)** and pure outer / `d = 0` models.
- **Checks of the integral**: at the estimates `jaba_fit()` computes the integral of each unit again on another grid (up to three latent variables per unit; a fine one where the posterior is not simple) and warns when the log-likelihood is wrong. With the default number of points and one or two latent variables per unit it first refits once with more points. Models with a jump in an unknown (`step(theta - b)`) stop; functions with a bend (`max(theta, 0)`) are fitted, warned about, or stopped with the name of the function.
- **Outer Bayesian Sampling (`jaba_draws()`)**:
  - Preconditioned batched **ChEES-HMC** (default) and **MALA** on the marginalized outer posterior (`fit$vcov` Cholesky whitening, independent C++ chain engines), with optional unit-level draws from each unit's continuous posterior (`units = TRUE`, including models with a `psi` layer).
  - `jaba_draws(fit)` samples from an existing fit; `jaba_draws(model, data)` fits the MAP first and uses its covariance. Sampling is only through `jaba_draws()` (`jaba_fit(method = "chees_hmc")` is deprecated).
- **Identifiability, Profile Likelihood & Modular Inference**:
  - `fit$hessian` retained even when non-positive-definite; `jaba_weak(fit)` diagnoses flat directions and condition numbers.
  - `|> fix(values)` holds elements at known values. They do not count as data for the parameters of their prior; `|> fix(values, as_data = TRUE)` counts them, and each fit prints which rule it used.
  - Natural-scale `fixed = list(...)` parameter fixing and `jaba_profile()` for profile-likelihood confidence intervals.
  - Two-stage Cut inference (`jaba_cut()`) with the standard errors of the cut posterior, or the stacked sandwich (`se = "sandwich"`) when the same units enter both stages. It works out from the model what sets the origin and the unit of the latent variable, with the same rule as jaba.rtmb.

## Installation

```r
# From GitHub (pulls jaba.ir and lumos via Remotes)
# install.packages("remotes")
remotes::install_github("jiewenTsai/jaba.ir")
remotes::install_github("jiewenTsai/lumos")
remotes::install_github("jiewenTsai/jaba.torch")
```

## Quick Example

```r
library(jaba.torch)

# Simulated 2PL data in long format: one row per response
set.seed(1)
N <- 500
J <- 10
person <- rep(seq_len(N), times = J)
item <- rep(seq_len(J), each = N)
theta <- rnorm(N)
y <- rbinom(N * J, 1, plogis(runif(J, 0.7, 1.5)[item] * theta[person] - rnorm(J)[item]))
dat <- list(y = y, person = person, item = item, N = N, J = J)   # the sizes N and J go in the list too

m <- jaba_model({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 2, dim = J)
  theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
  y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
})

# Point estimates and SEs. method = "map" is the default; method = "mml" is marginal maximum likelihood
fit <- jaba_fit(m, dat, method = "map", se = TRUE)
jaba_report(fit)
jaba_weak(fit)

# Outer Bayesian sampling (default: preconditioned batched ChEES-HMC)
draws <- jaba_draws(fit, n_chains = 16, n_warmup = 100, n_samples = 150)
summary(draws)
# or in one step: MAP, then sampling
draws <- jaba_draws(m, dat, n_chains = 16, n_warmup = 100, n_samples = 150)
```

> Legacy v0.1–v0.3 solvers (`jaba_gva`, `jaba_smi`, `method = "elgm"`) are archived in [`jiewenTsai/jaba.torch-legacy`](https://github.com/jiewenTsai/jaba.torch-legacy).

## Related packages

| Package | What it does |
|---|---|
| jaba.ir | The model language `jaba_model()`, the graph intermediate representation, the transforms and the declaration-level graph plan. Every other package reads it |
| jaba.rtmb | The RTMB engine: each unknown gets its own integration method (quadrature, grid, sum, Laplace); the outer layer is fitted by ML, ELGM or MCMC |
| jaba.torch | This package. The R torch engine. Writes a model as a lumos functional model: MML, MAP, Laplace, variational inference and sampling |
| lumos | Float64 torch primitives, bijectors, quadrature and batched engines under jaba.torch |
| jaba | Conditional updates planned from the graph: Gibbs sampling and ECM, with a C++ core |
| jaba.code | Writes a jaba model's sampler or ECM as plain R code; the message graph and the rules can be edited |
| libjaba | Header-only C++ core (Polya-Gamma, truncated normal, ordinal responses, elementary symmetric functions) that jaba links to |

## License

jaba.torch is free software under the GNU General Public License, version 3 or later (GPL (>= 3)); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.

jaba.torch calls, but does not include, torch (MIT) and lumos (GPL (>= 3)).
