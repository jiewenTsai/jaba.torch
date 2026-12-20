# jaba.torch

**Writes `jaba_model()` models as lumos functional models and estimates them with lumos (R `torch`).**

`jaba.torch` is built on [`jaba.ir`](https://github.com/jiewenTsai/jaba.ir) (declarative DSL + graph IR) and [`lumos`](https://github.com/jiewenTsai/lumos) (strict float64 C++ libtorch tape, the unit-marginal estimation engines, and batched MCMC). jaba.torch itself is the compiler from the IR to a lumos functional model and the `jaba_*` functions. It estimates hierarchical, psychometric (IRT, MIRT, MNLFA, GRM, DCM/LCA), cross-classified random-effects (CCREM), and dynamic structural equation (DSEM) models with **zero `RTMB`/`TMB` runtime dependency**.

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
  - **High-dimensional unit embeddings (`d >= 4`)**: shifted-Halton quasi-Monte Carlo with inflated Gaussian proposal (`gauss_s1.3`, automatic `K` refinement) or `method = "iwvi"` + one-step Newton.
  - **High-information shared effects (`|> laplace()`, `psi` layer)**: crossed raters, items, schools, or time shocks integrated via damped C++ Newton Laplace (`laplace_psi`), with row-by-row fixed-node outer Hessian (`hessian = "auto"`).
  - **Discrete latent classes (`|> enumerate()`)** and pure outer / `d = 0` models.
- **Outer Bayesian Sampling (`jaba_draws()`)**:
  - Preconditioned batched **ChEES-HMC** (default) and **MALA** on the marginalized outer posterior (`fit$vcov` Cholesky whitening, independent C++ chain engines), with optional SIR unit-level posterior draws (`units = TRUE`, including models with a `psi` layer).
  - `jaba_draws(fit)` samples from an existing fit; `jaba_draws(model, data)` fits the MAP first and uses its covariance. Sampling is only through `jaba_draws()` (`jaba_fit(method = "chees_hmc")` is deprecated).
- **Identifiability, Profile Likelihood & Modular Inference**:
  - `fit$hessian` retained even when non-positive-definite; `jaba_weak(fit)` diagnoses flat directions and condition numbers.
  - Natural-scale `fixed = list(...)` parameter fixing and `jaba_profile()` for profile-likelihood confidence intervals.
  - Two-stage Cut inference (`jaba_cut()`) with corrected standard errors.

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

m <- jaba_model({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 2, dim = J)
  theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
  y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
})

# Point estimation + SE (MML by default, or MAP)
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
