# Extraction Spec: Standalone Layer 2 Package (R `torch` Scientific & Posterior Wrapper)

**Status**: Ready for extraction (zero `jaba` coupling verified by `tests/testthat/test-layer2-isolation.R`).  
**Target**: Standalone GitHub repository (e.g. `jiewenTsai/<layer2_pkg>`), zero `jaba` dependency.

---

## 1. File Manifest
- `R/torch_internal.R` — libtorch capability probe, `td_as_f64()`, `td_scalar()`, `td_as_i64()`, strict float64/int64 tensor helpers.
- `R/torch_densities.R` — float64 log-density primitives (`td_norm`, `td_bern_logit`, `td_bern_cloglog`, `td_bin_logit`, `td_ordlogit`, `td_norm_trunc`, `td_norm_cens`) with saturated edge guards and 6-pt Gauss-Legendre truncation fallback.
- `R/torch_post.R` — 5 standalone R6 posterior classes (`jaba_laplace_normal` with 1-step differentiable Newton `rsample()` and free 3rd-order TMC shift `tmc = TRUE`, `jaba_signed_mixture`, `jaba_latent_marginal`, `jaba_outer_marginal`, `jaba_posterior`) + S3 wrappers (`jaba_dpost`, `jaba_ppost`, `jaba_qpost`, `jaba_rpost`).
- Adapter kept in `jaba.torch`: `R/jaba_post_adapter.R` (`jaba_post()`, `elgm_nodes_and_weights()`, `jaba_post_from_cut()`, `jaba_post_from_smi()`, `as.matrix.jaba_posterior()`, `as_draws_df_post()`, `as_mcmc_post()`).

## 2. `DESCRIPTION` Dependencies
- `Imports`: `torch (>= 0.16.0)`, `R6`, `stats`, `utils`
- `Suggests`: `testthat (>= 3.0.0)`
- `Depends`: `R (>= 4.4.0)` (for base `%||%`)

## 3. Extraction Checklist
1. Create GitHub repo `jiewenTsai/<layer2_pkg>` and initialize R package skeleton (`DESCRIPTION`, `NAMESPACE`, `LICENSE.md`, `R/`, `tests/testthat/`).
2. Copy `R/torch_internal.R`, `R/torch_densities.R`, `R/torch_post.R` and `tests/testthat/test-torch-internal.R`, `test-torch-densities.R`, `test-torch-post.R`, `test-layer2-isolation.R`.
3. Run `R CMD check` in the new repo (must pass with 0 errors, 0 warnings, 0 notes).
4. In `jaba.torch`, add `<layer2_pkg>` to `DESCRIPTION` `Imports`, remove the 3 copied `R/` files, and keep `R/jaba_post_adapter.R`.
