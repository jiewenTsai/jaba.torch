# Protocol: Deterministic Cut vs SMI Path vs Joint ELGM under Structural Conflict (version 1, 2026-12-08)

## A. Aims
1. **Proof-of-concept ($\delta = 0$)**: Verify that `cut(mode = "deterministic")`, `jaba_smi()` ($\eta \in \{0.25, 0.5, 0.75, 1\}$), and joint `jaba_elgm()` all recover the true structural slope $\beta = 0.6$ (`|bias| < 0.05`).
2. **Stress test ($\delta \in \{0.8, 1.6\}$)**: Evaluate how feedback contamination from a misspecified structural auxiliary equation biases joint `jaba_elgm()` and degrades 95% coverage, while deterministic `cut` ($\eta = 0$) remains robust and `jaba_smi()` ($\eta \in [0, 1]$) traces a smooth bias–variance trade-off.

## D. Data-generating mechanisms
- Measurement-structural normal model ($n = 60$ persons, $J = 2$ items, 2 observations per person = 120 measurement rows):
  - $x_i \sim \mathcal{N}(0, 1)$ (standardized to mean 0, SD 1), $\theta_i \mid x_i \sim \mathcal{N}(\beta x_i, 1)$ with true $\beta = 0.6$.
  - Item difficulties $b_{\text{true}} = (-0.5, 0.5)$.
  - Item assignment coupled to $x$: for each observation of person $i$, $P(\text{item} = 1 \mid x_i > 0) = 0.85$ and $P(\text{item} = 1 \mid x_i \le 0) = 0.15$.
  - Measurement observations: $y_r \sim \mathcal{N}(\theta_{p_r} + b_{i_r}, 1)$ for $r = 1,\dots,120$.
  - Conflicting structural auxiliary observations (Stage 2 / joint only): $w_i \sim \mathcal{N}(\theta_i + b_{\text{true}, 1} + \delta, 0.4^2)$ for $i = 1,\dots,n$, modeled in `jaba_model` as `w ~ normal(theta + b[1], 0.4)`.
  - `b ~ normal(0, 10, dim = J) |> cut(from = y, mode = "deterministic")` ensures Stage 1 (`m1`) uses **only `y`**, while Stage 2 (`m2`) and `m_joint` use **`y` + `w`**.
- Factors:
  - Conflict level $\delta \in \{0, 0.8, 1.6\}$ (3 conditions).
  - Replications: `n_sim = 4` (pilot), `n_sim = 15` (full).

## E. Estimands / targets
- Primary estimand: structural slope $\beta$ (true value $\beta_0 = 0.6$).

## M. Methods
1. `cut_det`: `jaba(m_cut, dat, method = "bayes", k = 3L, grid = "product", control = list(laplace_engine = "torch"))` ($\eta = 0$).
2. `smi_025`, `smi_050`, `smi_075`, `smi_100`: `jaba_smi(fit_cut, eta = c(0, 0.25, 0.5, 0.75, 1))`.
3. `joint_elgm`: `jaba(m_joint, dat, method = "bayes", k = 3L, grid = "sparse", control = list(laplace_engine = "torch"))`.
- Non-convergence: recorded as `NA` and reported in `CHECKS.md`.

## P. Performance measures (Morris et al., 2019, Table 6)
- Bias ($\hat{\bar{\beta}} - \beta_0$) + MCSE (`sd / sqrt(n_ok)`)
- Empirical SE (`sd`) + MCSE (`EmpSE / sqrt(2 * (n_ok - 1))`)
- RMSE (`sqrt(mean((est - 0.6)^2))`) + MCSE (`sd((est - 0.6)^2) / (2 * RMSE * sqrt(n_ok))`)
- 95% Coverage (`mean(q025 <= 0.6 & 0.6 <= q975)`) + MCSE (`sqrt(C * (1 - C) / n_ok)`)

## Expected Results & Risks
- At $\delta = 0$: all methods unbiased (`|bias| < 0.05`).
- At $\delta = 1.6$: `joint_elgm` shows large downward bias and coverage drop (because `w` pulls `b[1]` up, distorting `theta` for $x > 0$ downward), while `cut_det` maintains near-zero bias and ~95% coverage; `smi_*` transitions monotonically between `cut_det` and `joint_elgm`.
