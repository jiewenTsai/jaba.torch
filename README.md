# jaba.torch

**A pure R `torch` hierarchical latent-variable modeling engine built on [`jaba.ir`](https://github.com/jiewenTsai/jaba.ir) and [`lumos`](https://github.com/jiewenTsai/lumos).**

`jaba.torch` lets psychometricians, statisticians, and applied researchers write hierarchical, latent-variable, psychometric (IRT, MIRT, DCM/CDM, LCA, GMM, SEM, hierarchical RT), cross-classified random-effects (CCREM), and modular Bayesian models in a single declarative DSL, and estimate them with exact automatic differentiation in R `torch` — **with zero `RTMB`/`TMB` dependency required at runtime**.

## Three-Layer Architecture

```text
Layer 1: jaba.ir     — Embedded DSL, Graph IR, Transforms, Static Sparse AST Lowering
Layer 2: lumos    — Strict float64 R torch Primitives, Guarded Densities & R6 Posteriors
Layer 3: jaba.torch  — Pure R torch Inference Engines, Modular Inference & Diagnostics
```

## Key Capabilities

### 1. Unified Declarative DSL (`jaba()`)
- Write models once using BUGS-like vectorized syntax (`~`, `<-`, `dim = ...`), finite mixtures (`mixture()`), standalone `loglik()`, improper priors (`flat()`, `half_flat()`), censoring/truncation, and inline pipeable inference modifiers:
  - `|> integrate(points = ...)` — adaptive Gauss–Hermite quadrature (1D & multi-D tensor / Stroud-7 with frozen-center outer fixed-point updates)
  - `|> enumerate()` — exact discrete marginalization (LCA, DCM/CDM, mixture models)
  - `|> laplace()` — zero-RTMB Laplace approximation (block-diagonal, bipartite Schur-arrow for CCREM, and general implicit-function-theorem Laplace)
  - `|> vi()` — Gaussian Variational Approximation (`jaba_gva()`) with $O(K^2)$ / single-Cholesky updates and Envelope-Theorem / LRVB sandwich SE
  - `|> cut(mode = "deterministic")` — deterministic modular Cut and Semi-Modular Inference (`jaba_smi()`)
  - `jaba_fit(..., method = "elgm")` — Extended Latent Gaussian Models (outer AGHQ / exact grid marginalization over hyperparameters with 3rd-order TMC latent shift)

### 2. Signature Inference Engines
- **ELGM (`jaba_fit(method = "elgm")`, `torch_draws(source = "sir")`)**: Exact outer posterior integration with SIR importance sampling, ESS, Zhang–Stephens Pareto-$\hat{k}$ diagnostics, Bayes factors (`jaba_bf()`), and PIT calibration (`jaba_pit()`).
- **Cross-Classified & Random-Factor Suite (`jaba_ranef()`, `jaba_icc()`, `jaba_boundary_lrt()`)**: Bipartite Schur-arrow Laplace solver for CCREM / crossed item-person designs with dual-side conditional SDs, empirical Bayes random-effect summaries, ICCs, and boundary likelihood-ratio tests for variance components.
- **Modular Inference (`jaba_torch_cut()`, `jaba_smi()`)**: Deterministic ELGM Cut with single-compile Stage 2, Mancl–DeRouen (`"md"`) small-sample sandwich SE, and zero-refit Semi-Modular Inference across power weights $\eta \in [0, 1]$.

### 3. Fail-Fast Diagnostics & Post-Estimation
- **Pre-fit validation (`jaba_check()`)**: PyMC-style fail-fast checks for graph structure, missing data, initial log-probability finiteness, gradient health, and engine routing before optimization.
- **Convergence & Inference Diagnostics**: 4-part convergence checks, score tests (`jaba_scores()`, `jaba_score_test()`), Wald tests (`jaba_wald()`), delta-method transforms (`jaba_delta()`), pointwise log-likelihoods (`jaba_log_lik()`), CPO (`jaba_cpo()`), PIT (`jaba_pit()`), and factor rotation (`jaba_rotate()`).
- **Cross-Backend Verification**: the RTMB engine (`jaba_ml()`, `jaba_elgm()`, `jaba_mcmc()` with tmbstan NUTS) is in the `jaba` package. The tests compare against RTMB values frozen in `tests/testthat/fixtures/rtmb_ref.rds`; the full-Bayes gold standard (jaba.ir → jaba → tmbstan) is kept in the jaba-golden repository.

## Installation

`jaba.ir` and `lumos` are declared in `Remotes` (and published on R-universe), so installing `jaba.torch` pulls all three layers automatically:

```r
# From R-universe (recommended)
install.packages("jaba.torch", repos = c("https://jiewentsai.r-universe.dev", "https://cloud.r-project.org"))

# Or from GitHub
# install.packages("remotes")
remotes::install_github("jiewenTsai/jaba.torch")
```

Requires R (>= 4.4.0) and `torch` (with LibTorch installed via `torch::install_torch()`).

## Quick Examples

### 1. 2PL IRT with Adaptive Gauss–Hermite Quadrature

```r
library(jaba.torch)

m_2pl <- jaba({
  a ~ lognormal(0, 0.5, dim = I)
  b ~ normal(0, 2, dim = I)
  theta ~ normal(0, 1, dim = P) |> integrate(points = 11)
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
})

jaba_check(m_2pl, dat)
fit_2pl <- jaba_fit(m_2pl, dat)
summary(fit_2pl)
```

### 2. Cross-Classified Random-Effects Model (CCREM) via Bipartite Schur Laplace

```r
m_ccrem <- jaba({
  mu ~ normal(0, 5)
  sigma_p ~ pc_sd(1, 0.01)
  sigma_i ~ pc_sd(1, 0.01)
  u_p ~ normal(0, sigma_p, dim = P) |> laplace()
  u_i ~ normal(0, sigma_i, dim = I) |> laplace()
  y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
})

fit_ccrem <- jaba_fit(m_ccrem, dat)
jaba_ranef(fit_ccrem)
jaba_icc(fit_ccrem)
```

### 3. Joint Multi-Outcome Finite Mixture with `mixture()`

```r
m_mix <- jaba({
  b ~ normal(0, 3, dim = J)
  lam ~ normal(3, 2, dim = J)
  sig ~ pc_sd(1, 0.01)
  mu_d ~ normal(2, 2)
  sig_d ~ pc_sd(1, 0.01)
  pi_eng ~ beta(2, 2)
  guess ~ beta(1, 1)
  th ~ normal(0, 1, dim = N) |> integrate(points = 9)
  mixture(
    pi_eng,
    {
      y ~ bernoulli(logit = th[p] - b[i])
      logrt ~ normal(lam[i], sig)
    },
    {
      y ~ bernoulli(p = guess)
      logrt ~ normal(mu_d, sig_d)
    }
  )
})

fit_mix <- jaba_fit(m_mix, dat)
summary(fit_mix)
```

### 4. Modular Cut & Zero-Refit Semi-Modular Inference (`jaba_smi()`)

```r
m_mod <- jaba({
  # Stage 1: measurement module with deterministic ELGM cut
  b ~ normal(0, 3, dim = J) |> cut(mode = "deterministic")
  ...
  # Stage 2: structural module
  ...
})

fit_cut <- jaba_fit(m_mod, dat, method = "elgm")
smi_res <- jaba_smi(fit_cut, eta = c(0, 0.25, 0.5, 0.75, 1))
```

### 5. Factor-CCREM with Correlated Growth Factors (type c)

Persons carry two correlated factors (level and slope) integrated by quadrature;
occasion effects are crossed and handled by Laplace. Fit this one with `method = "map"`
(or full Bayes through jaba / tmbstan) rather than `method = "ml"`: in simulation, ML
pulled log `sd_t` down by about 0.27 with 82% interval coverage, and about 6% of
replications drove the factor correlation to ±1 while still reporting convergence code 0.
Under ML such fits are now flagged as near the boundary of the parameter space.
MAP gives good point estimates here, but its Hessian SEs for `gam` and `b` are about 25% too small next to a
full NUTS reference (0.30 vs 0.40 for `gam`): the occasion effects' trend is confounded with `gam`, and that
variance follows the right-skewed posterior of `sd_t`, which a mode-based SE cannot see. ELGM with 11 outer
parameters does not fix it either. For intervals on these parameters, use full Bayes.

```r
m_c <- jaba({
  S ~ lkj_corr(eta = 2, dim = K)
  sd_eta ~ lognormal(0, 0.5, dim = K)     # factor scales act as discriminations
  gam ~ normal(0, 3)
  b ~ normal(0, 3, dim = J)
  sd_t ~ pc_sd(1, 0.01)
  tau ~ normal(0, sd_t, dim = Tt) |> laplace()
  eta ~ multi_normal(zero, cov = S, dim = N) |> integrate(points = 10)
  y ~ bernoulli(logit = sd_eta[1] * eta[person, 1] + sd_eta[2] * eta[person, 2] * tt[occ] +
                gam * tt[occ] + tau[occ] - b[item])
})

fit_c <- jaba_fit(m_c, dat, method = "map")
fit_c$summary_orig   # includes the correlation as row "S[2,1]"
fit_c$report$S       # the correlation matrix
```

For discrimination or loading scales, `lognormal(0, 0.5)` (median 1, 95% between
about 0.38 and 2.7) is a better default than `pc_sd(2, 0.01)`, which shrinks scales
toward 0 harder than item discriminations usually warrant.

## Notes on Numerics & Hardware

- All core computations run in strict `float64` on CPU (or CUDA where `float64` is supported). Note that Apple Silicon MPS does not support `float64`.
- `as_objective()` exposes the raw pure-torch objective/gradient/Hessian interface for custom optimizers or external packages.

## License

GPL (>= 3)
