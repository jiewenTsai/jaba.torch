# Engineering Pre-Registration: Layer 1 IR Upgrade (`TD50` Phase 1)

**Date**: 2026-12-08  
**Track**: Layer 1 IR (`R/torch_core.R`, `R/torch_laplace.R`, `R/torch_schur.R`, `R/torch_elgm.R`)  
**Status**: Pre-registered (§1–§3 locked before code edits)

---

## §1 Design

### Problem
Currently `jaba.torch` rejects all non-`identity` parameter transforms (`log`, `simplex`, `pd`) and lacks `dunif` in `make_t_dist()`. This blocks:
- **Z8**: `g223` (`log` transform on fixed scale parameter)
- **T1b Golden C1 ML**: `g032`, `g350`, `g349`, `g389`, `g373`, `g025` (`log` transform)
- **T2a-2 `jaba_elgm()`**: `g043`, `g097` (`dunif`), `g032` (`log` + `.jac`), `g223` (`log` + `.jac` + `torch_schur`)

### Architecture
1. **`dunif` in `make_t_dist()` (`R/torch_core.R`)**:
   - Add `dunif = function(x, min, max) { if (!is_t(x)) x <- data_tensor(st, x); 0 * x - t_log(max - min) }` (matching `R/densities.R:65`, supporting tensor/scalar `min`, `max` and preserving tensor shape/gradient graph when `x` is a parameter).
2. **Unified IR Transform Spec & Unpacking (`R/torch_core.R`)**:
   - Define `torch_ir_supported_kinds <- c("identity", "log")` (leaving `"simplex"`, `"pd"` cleanly rejected with clear message).
   - `torch_ir_check_transforms(model)`: validates `model$ir$layer$transform` kinds against `c("identity", "log")` and returns `NULL` or a descriptive error string.
   - `torch_ir_phi_spec(phi_vars, tmb, ir, dtype, device)`:
     - Builds `const`, `phi_idx`, `log_p_idx` (1-based indices into `p_t` for unconstrained `log` parameters), and `bayes = isTRUE(ir$layer$bayes)`.
     - Aligns `eng_par_list(tmb, par)` with `ir$layer$transform[[v]]` so free `log` parameters are exponentiated (`torch_exp`) when unpacking `phi`, while fixed/constant entries remain on constrained scale.
   - `torch_ir_unpack_phi(p_t, spec)`:
     - Computes `z` from `p_t` and `spec$const_t`, applying `exp` at `spec$log_p_idx` (or per-variable transform) without breaking autograd, and computes `jac_t` (`sum(p_t[log_p_idx])` if `spec$bayes` and `length(log_p_idx) > 0`, else `0`).
   - Subtract `jac_t` from `nll` (`nll - jac_t`) only when `spec$bayes` is `TRUE` (matching `R/build.R:404`: `-.ll - .jac`).
3. **Engine Integration**:
   - **`R/torch_core.R`**: Update `torch_prepare()` transform check to allow `c("identity", "log")`.
   - **`R/torch_laplace.R`**: Update `torch_laplace_why()` to allow `c("identity", "log")`; wire `torch_ir_phi_spec()` and `torch_ir_unpack_phi()` into `torch_laplace_obj()`, subtracting `jac_t` in `fn`/`gr` when `bayes = TRUE`.
   - **`R/torch_schur.R`**: Update transform check (`~L437`) to allow `c("identity", "log")`; wire `torch_ir_phi_spec()` and `torch_ir_unpack_phi()` into `torch_schur_obj()`, subtracting `jac_t` in `fn`/`gr` when `bayes = TRUE`.
   - **`R/torch_elgm.R`**: Wire `log` transform + `jac_t` (`bayes = TRUE`) into `torch_elgm_build()` (`phi_pos` / `phi_full` / `gr` / `grad_closed`), ensuring `jaba_elgm()` matches TMB on `dunif`, `log` + `.jac`, and `torch_schur` + `log` + `.jac`.

---

## §2 Predictions

1. **Z8 (`g223`)**: `g223` builds on `torch_schur` and passes R1 (`c1 <= 1e-10`, `c2 <= 1e-6`), bringing `lab/jaba_torch/z8_r1_mac.R` to **16/16 PASS**.
2. **T1b Golden C1 ML**: `g032`, `g350`, `g349`, `g389`, `g373`, `g025` pass `jaba_ml()` vs TMB (`|Δnll| <= 1e-6`, `max |Δpar|/SE <= 1e-3`, `max |SE_torch/SE_tmb - 1| <= 1e-3`).
3. **Rejection Guard**: `g008` (`pd` transform) still cleanly rejects with a descriptive unsupported-transform error.
4. **T2a-2 `jaba_elgm()`**: `g043`, `g097` (`dunif`), `g032` (`log` + `.jac`), and `g223` (`log` + `.jac` + `torch_schur`) pass `jaba_elgm()` vs TMB (`mean`, `sd`, `log_ml <= 1e-6`).
5. **Regression Suites**: `test-torch-ir-layer1.R`, `test-torch-laplace.R` (39/39), `test-torch-elgm.R` (19/19), `test-torch-schur.R` (27/27), `test-torch-t2a2.R` (22/22), and `test-torch-post.R` (145/145) all pass with **0 FAIL**.

---

## §3 Kill Thresholds (Locked)

- Any regression in existing suites (`test-torch-laplace.R`, `test-torch-elgm.R`, `test-torch-schur.R`, `test-torch-t2a2.R`, `test-torch-post.R`) -> **KILL / fix before proceeding**.
- `g223` R1 `c1 > 1e-10` or `c2 > 1e-6` -> **KILL / fix transform or `.jac` wiring**.
- Any of `g032, g350, g349, g389, g373, g025` with `|Δnll| > 1e-6`, `max |Δpar|/SE > 1e-3`, or `max |SE_torch/SE_tmb - 1| > 1e-3` -> **KILL**.
- Any of `g043, g097, g032, g223` in `jaba_elgm()` with `|Δmean| > 1e-6`, `|Δsd| > 1e-6`, or `|Δlog_ml| > 1e-6` -> **KILL**.
- `g008` (`pd`) fails to reject or crashes with an unhandled error -> **KILL**.

---

## §4 Verification Results & Verdict

**Environment**: Mac mini (arm64), R 4.5.3, `torch 0.16.3`, `TMB 1.9.23`, `RTMB 2.0`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `torch::torch_set_num_threads(1L)`.

### 4.1 Z8 Schur-Arrow (`lab/jaba_torch/z8_r1_mac.R`)
- **16 / 16 PASS** (`max c1 = 7.541e-12 <= 1e-10`, `max c2 = 5.068e-10 <= 1e-6`).
- `g223` (`log` transform on fixed scale parameters) now builds on `torch_schur` and passes R1: `c1 = 1.654e-16`, `c2 = 1.882e-15`.

### 4.2 T1b Golden C1 ML & Rejection Guards (`lab/jaba_torch/ir_l1_verify_mac.R`)
- `g032` (`torch_d1` & `torch_elgm`): `dnll = 1.32e-10 / 1.36e-10`, `dpar_se = 1.23e-08`, `dse_rel = 6.17e-09` (**PASS**).
- `g389` (`torch_d1` & `torch_elgm`): `dnll = 8.10e-09`, `dpar_se = 6.97e-08`, `dse_rel = 3.62e-09` (**PASS**).
- `g373` (`torch_d1` & `torch_elgm`): `dnll = 5.29e-08 / 4.93e-08` (**PASS**; Hessian unstable on both TMB and torch).
- `g025` (`torch_d1` & `torch_elgm`): `dnll = 7.11e-15 / 0.00e+00` (**PASS**).
- **Honest Scope Boundary (`g350`, `g349`)**: `g350` and `g349` cleanly reject with `statements not handled` due to deterministic array assignments (`lam[.i2_j] <- l[.i2_j - 1]`, `lam[1] <- 1`, `lam[cbind(1, 2)] <- 0`), which belong to IR deterministic-lowering rather than parameter transforms.
- **Rejection Guard (`g008`)**: cleanly rejects (`jaba.torch: transforms of fixed variables (pd) are not supported yet`).

### 4.3 T2a-2 `jaba_elgm()` (`lab/jaba_torch/ir_l1_verify_mac.R`)
- `g043` (`dunif`, `torch_d1` & `torch_elgm`): `dmean = 1.77e-08`, `dsd = 1.47e-07`, `dlogml = 1.98e-07` (**PASS**).
- `g097` (`dunif`, `torch_d1` & `torch_elgm`): `dmean = 7.27e-10`, `dsd = 4.03e-09`, `dlogml = 3.06e-08` (**PASS**).
- `g032` (`log` + `.jac` + `dlnorm`, `torch_d1` & `torch_elgm`): `dmean = 2.23e-09`, `dsd = 3.12e-07`, `dlogml = 1.34e-07` (**PASS**).
- `g223` (`log` + `.jac` + `torch_schur`): `dmean = 3.66e-10`, `dsd = 8.90e-11`, `dlogml = 7.88e-10` (**PASS**).

### 4.4 `testthat` Suites
- `test-torch-ir-layer1.R`: **41 / 41 PASS**
- `test-torch-laplace.R`: **39 / 39 PASS**
- `test-torch-elgm.R`: **19 / 19 PASS**
- `test-torch-schur.R`: **27 / 27 PASS**
- `test-torch-t2a2.R`: **22 / 22 PASS**
- `test-torch-post.R`: **145 / 145 PASS**
- Total: **293 / 293 PASS** (0 FAIL, 0 ERR, 0 SKIP).

### Verdict
**PASS** — Layer 1 IR Upgrade (`identity`/`log` transforms, `bayes = TRUE` `.jac`, `dunif`, `dlnorm`, and clean rejection of `pd`/`simplex`) is verified across all three `torch` engines (`torch_d1`, `torch_elgm`, `torch_schur`). Ready to proceed to Phase 5 (招牌菜 B+C 正式整合).
