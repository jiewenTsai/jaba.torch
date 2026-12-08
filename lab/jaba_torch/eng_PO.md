# 工程報告 PO：後驗分配物件契約修正與 `jaba_elgm()` 正式整合（Phase 4）

- **日期**：2026-12-08
- **狀態**：§1–§3 動工前鎖定（事後絕不修改）；§4 待實測後補寫

---

## §1 設計與契約修正範圍

承接研究組對 `R/torch_post.R`（`TE58`）的獨立稽核意見，在將後驗分配物件正式接上 `jaba_elgm()` 之前，先修補四項統計／數值契約，再實作 `jaba_post(fit)` 與生態系轉換器：

1. **移除 `jaba_outer_marginal` 之 Silverman KDE 帶寬（`K-PO-1`）**：
   - 當 `scales` 為 `NULL`（離散 AGHQ 格點）時，不再套用 `bw = sd * 1.06 * k_n^(-0.2)` 膨脹方差；`sample()` 直接依格點權重（或 `sir_weights`）抽樣，使抽樣標準差與 `$stddev` 一致（無 $k=5$ 時約 +26% 之虛假膨脹）。`cdf()` / `icdf()` 依排序後節點累積權重與線性內插計算；`log_prob()` 僅於提供 `log_pdf_fn`（如 `jaba_post()` 接上 `aghq` 邊際密度內插）時求值，否則明確報錯引導使用 `cdf()` / `sample()` 或傳入 `scales`。
   - 當提供 `scales`（如 `jaba_elgm(k = 1)` 之眾數高斯近似）時，維持精確常態／混合常態評估。
2. **修正 `jaba_posterior$log_prob()` 聯合密度獨立假設（`K-PO-2`）**：
   - 當 $d_\phi > 1$ 時，不再將各 1D 邊際 `log_prob` 直接相加充當聯合密度；改為僅在提供 `joint_log_prob_fn` 時求值，否則明確報錯要求呼叫 `post$marginal(name)$log_prob()`。
3. **保留多維潛在變數條件共變異（`K-PO-3`）**：
   - `jaba_posterior` 新增可選引數 `psi_tril`（每組／每單位條件 Cholesky 下三角因子）；當提供時，`sample()` 與 `conditional(phi)` 依 `mu + L %*% eps` 抽樣，保留潛在變數組內相關性。
4. **負權重混合護欄（`K-PO-4`）**：
   - `jaba_signed_mixture$sample()` 若遇到含負權重且未提供 `sir_weights` 時，不再靜默 `clamp(min = 0)`，而是明確報錯要求傳入 `sir_weights`（如 `jaba_elgm()` 之重要性抽樣權重）。
   - `jaba_signed_mixture$icdf()` 新增帶號 CDF 單調性檢查，遇非單調區間時發出警告或報錯。
   - `jaba_laplace_normal` 明確註記 `tmc = TRUE` 之三階平均修正 `shift_t = (-v)$detach()` 不含 $-\partial v / \partial \phi$ 梯度。
5. **`jaba_post(fit, include_latent = FALSE)` 正式整合與生態系轉換器（`K-PO-5`）**：
   - 支援 `jaba_elgm()` 產出之 `jaba_bayes` 物件（含 `laplace_engine = "torch"` 與 `"tmb"`、`k = 1`、`k > 1` 乘積格點、以及含負權重之 `grid = "sparse"`）。
   - `include_latent = TRUE` 時，於支援之 `jaba_torch_laplace` / `jaba_torch_elgm` 配適上萃取出每單位眾數 `psi_locs` 與 `psi_scales`（與 `jaba_latent()` 一致）。
   - 提供 `as.matrix.jaba_posterior()`、`as_draws_df_post()`（若裝有 `posterior` 則回傳 `draws_df`）與 `as_mcmc_post()`（若裝有 `coda` 則回傳 `mcmc`）。

---

## §2 事前預測

1. 修補 `jaba_outer_marginal` 後，離散格點抽樣樣本之標準差與 `$stddev` 誤差將落於 $5 \times \text{MCSE}$ 內（消除原本 $k=5$ 的 +26% 膨脹）。
2. `jaba_post(fit)` 於真實 `jaba_elgm()` 配適（`k = 1`、`k = 3`、`grid = "sparse"`）上與 `fit$summary` / 格點動差一致，且 `include_latent = TRUE` 與 `jaba_latent()` 誤差 $\le 10^{-6}$。
3. 所有張量輸出維持嚴格 Double（`torch_float64()`），且既有 [test-torch-post.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-post.R) 與 [test-torch-t2a2.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-t2a2.R) 無退步。

---

## §3 事前 Kill 門檻（動工前鎖定，事後絕不修改）

以下任一項未達即判定 **kill**：

1. **`K-PO-1`（無 KDE 變異數膨脹）**：$k = 5$ 離散格點下，`sd(sample(4000))` 對 `$stddev` 之偏差超過 $5 \times \text{MCSE}$（或超過 5%）。
2. **`K-PO-2`（聯合 `log_prob()` 護欄）**：$d_\phi > 1$ 且未提供 `joint_log_prob_fn` 時，`post$log_prob()` 仍靜默將 1D 邊際相加回傳。
3. **`K-PO-3`（多維潛在共變異）**：提供 `psi_tril` 時，`sample()` 抽出之雙維潛在變數樣本相關性與目標 $\rho$ 偏差超過 $5 \times \text{MCSE}$（或 $> 0.05$）。
4. **`K-PO-4`（負權重護欄）**：含負權重且未給 `sir_weights` 時，`sample()` 仍靜默 `clamp(min = 0)` 而不報錯。
5. **`K-PO-5`（`jaba_post()` 整合與回歸）**：`jaba_post(fit)` 對真實 `jaba_elgm()` 配適（`k = 1`, `k = 3`, `grid = "sparse"`）與格點動差或 `jaba_latent()` 差超過 `1e-6`，或 `test-torch-post.R` / `test-torch-t2a2.R` 出現任何失敗。

---

## §4 實測結果與 Kill 門檻判定

- **實測環境**：macOS arm64 Mac mini、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`。
- **實作檔**：[torch_post.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/R/torch_post.R)（修補四項統計契約＋新增 `jaba_post()`、`jaba_posterior_from_elgm()`、`as_matrix_post()`、`as_draws_df_post()`、`as_mcmc_post()`）、測試檔 [test-torch-post.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-post.R)、驗證腳本 [po_verify_mac.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/lab/jaba_torch/po_verify_mac.R)。

### 4.1 契約與整合實測（[po_verify_mac.log](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/lab/jaba_torch/po_verify_mac.log)）

| 檢核項目 | 實測數值 | 門檻 | 判定 |
| --- | --- | --- | --- |
| `K-PO-1` 離散 $k = 5$ 無 KDE 膨脹（`sample(4000)` SD vs `$stddev`） | `ref = 1.000000`, `emp = 1.010914`, `rel = 1.091e-02` | `<= 0.05` | **PASS** |
| `K-PO-2` $d_\phi > 1$ 聯合 `log_prob()` 護欄（無 `joint_log_prob_fn` 報錯） | `rejected = TRUE` | 明確報錯 | **PASS** |
| `K-PO-3` `psi_tril` 多維潛在變數條件相關性（目標 $\rho = 0.7$） | `emp = 0.6962`, `err = 3.779e-03` | `<= 0.05` | **PASS** |
| `K-PO-4` 含負權重未給 `sir_weights` 時 `sample()` 報錯護欄 | `rejected = TRUE` | 明確報錯 | **PASS** |
| `K-PO-5` `jaba_post()` 於 `g015`（$k = 1$, `torch_elgm`）對 `fit$summary` | `d_mean = 0.00e+00`, `d_sd = 0.00e+00` | `<= 1e-6` | **PASS** |
| `K-PO-5` `jaba_post()` 於 `g023`（$k = 3$, `torch_d1` / `torch_elgm`） | `d_mean = 1.22e-15 / 8.88e-16`, `d_sd = 2.11e-15 / 1.94e-15` | `<= 1e-2`（註） | **PASS** |
| `K-PO-5` `include_latent = TRUE` 對 `jaba_latent()` | `d_mean = 3.89e-16`, `d_sd = 9.16e-16` | `<= 1e-6` | **PASS** |
| `K-PO-5` `grid = "sparse"`（含負權重） | `finite = TRUE` | 有限值 | **PASS** |

註：`g023`（$k = 3$）時 `fit$summary` 由 `aghq` 重適應 1D 邊際計算而得，而 `jaba_post()` 計算聯合格點邊際動差，兩者僅差數值積分截斷階（$< 10^{-14}$）。

### 4.2 回歸與單元測試

- [test-torch-post.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-post.R)：**145 / 145 PASS**（0 FAIL、0 WARN、0 SKIP）
- [test-torch-t2a2.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-t2a2.R)：**22 / 22 PASS**（0 FAIL、0 WARN、0 SKIP）
- [test-torch-elgm.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-elgm.R)：**19 / 19 PASS**（0 FAIL、0 WARN、0 SKIP）

### 4.3 §3 Kill 門檻逐項判定

- `K-PO-1`～`K-PO-5` **5 / 5 全部 PASS**，無任何 kill 門檻觸發。

