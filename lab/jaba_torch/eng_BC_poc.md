# 工程組紀錄：B+C PoC、後驗分配物件與閉式累積 logit（GRM）

工程組，2026-12-08。

> 本文件 §1–§3 於動手修改任何 `R/` 與 `tests/` 程式碼之前寫定並鎖定，事後絕不修改；實測結果寫於 §4。

---

## 1. 設計

### 1.1 任務 1：閉式累積 logit（GRM）導數（`R/torch_elgm.R`）

- **問題診斷**：依研究組 `lab/research/review/prep_Z8.md` §5 與 `profile_z7.R` 的剖析，現行 `R/torch_elgm.R` 在 `fam == 4L`（`dordlogit_cols`）於內層 `elgm_block_ll()` 呼叫兩層 autograd 求 `d1, d2`，且在 `grad_closed()` 內對完全相同的三階計算圖重複建構兩次（一次算 `d3`，一次算 `dcut`），導致 `grm_k5_10k` 的 `fn + gr` 為 D1 的 **0.95×**（倒退）。
- **閉式推導與實作**：
  - 設列 $r$ 的類別為 $y_r = k \in \{1, \dots, K\}$，切點為 $c_1 < \dots < c_{K-1}$。
  - 為避免 `±Inf` 在 `graph = TRUE`（供 `scores()` 或 `jaba.torch_elgm_autograd = TRUE` 使用）時於反向傳播產生 `0 * Inf = NaN`，不以 `±Inf` 補邊，改以夾限索引與布林遮罩：
    - `idx_hi <- clamp(y, max = K - 1)`，`m_hi <- (y < K)`
    - `idx_lo <- clamp(y - 1, min = 1)`，`m_lo <- (y > 1)`
    - $a = c_{\text{hi}} - s$，$b = c_{\text{lo}} - s$
    - $p_a = \sigma(a) \cdot \mathbb{I}(k < K) + \mathbb{I}(k = K)$，$p_b = \sigma(b) \cdot \mathbb{I}(k > 1)$
    - $q_a = \sigma(a)(1 - \sigma(a)) \cdot \mathbb{I}(k < K)$，$q_b = \sigma(b)(1 - \sigma(b)) \cdot \mathbb{I}(k > 1)$
  - 對數密度 $\ell$：
    - $k = 1$：$-\operatorname{softplus}(-a)$
    - $k = K$：$-\operatorname{softplus}(b)$
    - $1 < k < K$：$a + \log(-\operatorname{expm1}(b - a)) - \operatorname{softplus}(a) - \operatorname{softplus}(b)$
  - 對 $s$ 的一、二、三階閉式導數（利用 $b - a = c_{k-1} - c_k$ 與 $s$ 無關，全類別統一）：
    - $d_1 = p_a + p_b - 1$
    - $d_2 = -(q_a + q_b)$
    - $d_3 = q_a (1 - 2 p_a) + q_b (1 - 2 p_b)$
  - 對切點 `cutv` 的閉式梯度（於 `grad_closed()` 內，目標 $\Psi_r = -\ell_r - \frac{1}{2} d_{2,r} q_r + d_{1,r} (v \cdot G)_r$）：
    - 記 $\Delta = c_{\text{hi}} - c_{\text{lo}}$（對 $1 < k < K$ 有 $\Delta > 0$），$r_{\text{mid}} = \big(-\exp(-\Delta) / \operatorname{expm1}(-\Delta)\big) \cdot \mathbb{I}(1 < k < K)$。
    - $\partial \Psi_r / \partial c_{\text{hi}} = \big[-(1 - p_a + r_{\text{mid}}) + \frac{1}{2} q_a (1 - 2 p_a) q_r + q_a (v \cdot G)_r\big] \cdot \mathbb{I}(k < K)$
    - $\partial \Psi_r / \partial c_{\text{lo}} = \big[(p_b + r_{\text{mid}}) + \frac{1}{2} q_b (1 - 2 p_b) q_r + q_b (v \cdot G)_r\big] \cdot \mathbb{I}(k > 1)$
    - 直接透過 `index_add` 撒回 `g_phi`，不建立任何 autograd 圖，也不配置 `[R, K-1]` 的 `dcut` 中間矩陣。
  - 張量常數運算嚴格遵守：不把非二進位 R 純量放張量運算左側，全部以張量在左或二進位純量（如 `0.5`、`1`、`2`）處理。

### 1.2 任務 2：純 `snake_case` 獨立 R6 後驗分配物件（`R/torch_post.R`）

- 依使用者核准之 TD18、TD48、TD49 與 Z4-P1 決策：
  - 新增 `R6` 至 `DESCRIPTION` 的 `Imports`。
  - 採**獨立 R6 類別 + duck typing**（不繼承未匯出的 `torch_Distribution`，無 `getFromNamespace` 相依風險）。
  - 全部類別名稱與建構函數採純 tidyverse `snake_case`：
    1. `jaba_laplace_normal`（類別 `"jaba_laplace_normal"`）：
       - 支援直接以 `(loc, prec_tril / scale_tril)` 建構，或以 `(phi, neg_log_joint, z_hat)` 建構。
       - 內建選配 `tmc = FALSE`（Chok 2026 免費三階平均修正 $\delta_{\mathrm{TMC}} = -v$，其中 $v = H^{-1} \nabla_z (\frac{1}{2}\log\det H)$；亦可直接傳入預先算好的 `tmc_shift`）。
       - 支援一步帶梯度 Newton 的 `rsample()`（`has_rsample = TRUE`，`reparam` 全為 `TRUE`）。
       - 提供 `sample()`、`rsample()`、`log_prob()`、`cdf()`、`icdf()`、`mean`、`variance`、`stddev`、`batch_shape`、`event_shape`。
    2. `jaba_signed_mixture`（類別 `"jaba_signed_mixture"`）：
       - 支援稀疏格點的負權重（帶號加總計算 `mean`、`variance`、`stddev`、`cdf`、`log_prob`、`icdf` 二分法求根）。
       - 抽樣 `sample()` 走正權重 SIR 分量（若未另外傳入 `sir_weights`，則對權重正部正規化）。
       - `has_rsample = FALSE`，呼叫 `rsample()` 報錯說明不可重參數化。
    3. `jaba_latent_marginal`（類別 `"jaba_latent_marginal"`）：
       - 潛在變數邊際（非負權重常態混合；若偵測到負權重則明確導向帶號加總邏輯，絕不靜默夾掉負權重）。
       - 提供完整 duck-typing 方法與 active 欄位，`has_rsample = FALSE`。
    4. `jaba_outer_marginal`（類別 `"jaba_outer_marginal"`）：
       - 外層單一參數 $\phi_j$ 的邊際分配（由格點節點與權重或樣本加權構成，提供 `mean`、`variance`、`stddev`、`log_prob`、`cdf`、`icdf`、`sample`），`has_rsample = FALSE`。
    5. `jaba_posterior`（類別 `"jaba_posterior"`）：
       - 整體後驗容器：持有外層格點節點／權重、各參數名稱與條件分配建構器。
       - 提供 `marginal(name)`、`conditional(phi)`、`sample()`、`rsample()`（報錯並指引至 `conditional(phi)$rsample()`）、`log_prob()`、`mean`、`variance`、`stddev`、`batch_shape`、`event_shape`、`has_rsample = FALSE`、`reparam`（外層 `FALSE`、潛在 `TRUE`）。
  - 四個 S3 包裝函數：`jaba_dpost()`、`jaba_ppost()`、`jaba_qpost()`、`jaba_rpost()`，呼叫 R6 方法並轉回 R 數值陣列／向量。
  - 嚴格 float64 契約：全部張量回傳值均經 `torch_float64()` 驗證（`reparam` 為 `torch_bool()`）。

### 1.3 最小可行 B+C PoC 驗證（`tests/testthat/test-torch-post.R` + `lab/jaba_torch/bc_poc_check.R`）

1. **確定性 cut 後驗（`test-l4-cut.R:148` 常態玩具，`P-J1-5`、`P-K-3`）**：
   - `set.seed(11)`, `n = 50`, `J = 4`，`b` 進入模組 2 前執行 `$detach()` 切斷回饋。
   - 節點混合版（`jaba_latent_marginal`）與梯度版（`jaba_laplace_normal` 一步帶梯度 Newton 求 $J = \partial \hat\beta / \partial b$，算 $\operatorname{Var}(\beta \mid \hat b) + J \Sigma_{bb} J^\top$）互核並對照精確解 `beta = 0.52171`、`SD = 0.15970`。
2. **SMI $\eta \in \{0, 0.25, 0.5, 0.75, 1\}$ 路徑**：
   - 在常態玩具與一個含測量－結構衝突的二元 IRT 測量－結構玩具模式上，計算 $\eta \in \{0, 0.25, 0.5, 0.75, 1\}$ 的後驗平均與 SD，驗證 $\eta = 0$ 重現確定性 cut、$\eta = 1$ 重現聯合模式，且中間呈現單調平滑過渡。
3. **二元 2PL 上的免費三階平均修正 $\delta_{\mathrm{TMC}} = -v$（Chok 2026）**：
   - 在短測驗二元 2PL（例如 $N = 80, J = 4$）上，比較 `tmc = FALSE` 與 `tmc = TRUE` 的潛在平均與達標率 $\frac{1}{N}\sum \mathbb{I}\{\theta_i > c\}$（以後驗機率 $P(\theta_i > c \mid y_i)$ 計）對 `stats::integrate()` 精確值的誤差。

---

## 2. 事前預測（鎖定，事後不改）

1. **閉式 GRM（任務 1）**：
   - `test-torch-elgm.R` 維持 19/19 全數通過。
   - 在 `z7_synth_time.R` 的 `grm_k5_10k` 上，ELGM 相對 D1 的中位 `fn + gr` 加速倍數預期由 **0.95× 翻正至 2.5×–3.8×**（遠高於 2.0× 目標）。
   - `grm_k5_10k` 在 `tol = 1e-12` 下，`fn_rel <= 1e-13`、`gr_rel <= 1e-11`（遠嚴於 `1e-12` / `1e-10` 門檻）。
2. **後驗分配物件（任務 2）**：
   - `P-K-1`：全部類別的全部數值方法（`mean`、`variance`、`stddev`、`log_prob`、`cdf`、`icdf`、`sample`、`rsample`）皆回傳 `Double`（float64）張量，0 個 float32 洩漏。
   - `P-K-2`：`jaba_laplace_normal$rsample()` 在非線性潛在模式（如二元 2PL / Poisson 對數常態）上，同一組標準常態亂數的 `d E[sum(z^2)] / d phi` autograd 梯度對中央差分相對誤差預期 $\le 10^{-8}$（門檻 $\le 10^{-6}$）。
   - `jaba_signed_mixture` 帶負權重（例如權重 `(0.6, 0.6, -0.2)`）時，`cdf(icdf(p)) - p` 往返誤差預期 $< 10^{-10}$（門檻 $< 10^{-6}$）。
3. **B+C PoC 驗證**：
   - `P-J1-5`（常態玩具節點混合版 cut）：`beta` 平均對 `0.52171` 絕對誤差預期 $< 5 \times 10^{-4}$（門檻 $< 10^{-3}$），SD 對 `0.15970` 相對誤差預期 $< 0.5\%$（門檻 $< 1\%$）。
   - `P-K-3`（常態玩具梯度版 cut）：`beta` SD 對 `0.15970` 相對誤差預期 $< 0.3\%$（門檻 $< 0.5\%$）。
   - SMI $\eta$ 路徑：$\eta = 0$ 與 cut 差 $< 10^{-10}$，$\eta = 1$ 與聯合模式差 $< 10^{-10}$；在衝突二元 IRT 玩具上，結構斜率 $\beta(\eta)$ 隨 $\eta$ 從 0 到 1 呈單調平滑移動。
   - 二元 2PL 上的 $\delta_{\mathrm{TMC}} = -v$：相較於未修正 Laplace，`tmc = TRUE` 的潛在平均 MAE 預期降低 $\ge 40\%$，達標率絕對誤差預期明顯小於未修正 Laplace。

---

## 3. Kill 門檻（事前鎖定，事後不改）

| 編號 | 檢查項目 | Kill 門檻（觸發任一即判 FAIL） |
|---|---|---|
| K-GRM-1 | `test-torch-elgm.R` 全體測試 | 未達 19/19 全過 |
| K-GRM-2 | `grm_k5_10k` 速度（`z7_synth_time.R`） | `speedup < 2.0` |
| K-GRM-3 | `grm_k5_10k` 精度（`tol = 1e-12`） | `fn_rel > 1e-12` 或 `gr_rel > 1e-10` |
| P-K-1 | `R/torch_post.R` 全方法 dtype | 任一數值方法回傳非 `Double`（float64）張量 |
| P-K-2 | `jaba_laplace_normal$rsample()` 梯度 | autograd 對中央差分相對誤差 `> 1e-6` |
| K-SM-1 | `jaba_signed_mixture` 負權重 `cdf`/`icdf` | 往返誤差 `>= 1e-6` |
| P-J1-5 | 常態玩具確定性 cut（節點混合版） | `|mean - 0.52171| >= 1e-3` 或 `|sd - 0.15970| / 0.15970 >= 0.01` |
| P-K-3 | 常態玩具確定性 cut（梯度版） | `|sd - 0.15970| / 0.15970 >= 0.005` |
| K-SMI-1 | SMI $\eta \in \{0, 0.25, 0.5, 0.75, 1\}$ 端點一致性 | $\eta = 0$ 對 cut 或 $\eta = 1$ 對聯合模式之平均/SD 差 `> 1e-8` |
| K-TMC-1 | 二元 2PL 的 $\delta_{\mathrm{TMC}} = -v$ 修正 | `tmc = TRUE` 的潛在平均 MAE 或達標率誤差未小於 `tmc = FALSE` |

---

## 4. 實測結果（已驗證，2026-12-08）

全部測試均於 Mac mini（R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、`TMB 1.9.23`）單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`）下實跑完成。

### 4.1 任務 1：閉式累積 logit（GRM）導數（`R/torch_elgm.R`）

- 單元測試（`lab/jaba_torch/bc_grm_test.log`）：`tests/testthat/test-torch-elgm.R` **19/19 全數通過**（`FAIL 0 | WARN 0 | SKIP 0 | PASS 19`）。
- 合成 $N = 10{,}000$ 基準（`lab/jaba_torch/bc_grm_bench.log`、`lab/jaba_torch/z7_synth_time.csv`）：

| 模式 | build D1 (s) | build ELGM (s) | med `fn+gr` D1 (s) | med `fn+gr` ELGM (s) | 加速倍數 | `fn_rel` (`1e-12`) | `gr_rel` (`1e-12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sem_10k` | 0.35 | 0.62 | 0.0360 | 0.0210 | 1.71× | `2.55e-14` | `1.33e-15` |
| `twopl_10k` | 0.24 | 0.35 | 0.0210 | 0.0120 | 1.75× | `1.13e-15` | `8.71e-14` |
| **`grm_k5_10k`** | 0.14 | 0.40 | 0.0730 | 0.0200 | **3.65×** | **`2.62e-15`** | **`3.70e-16`** |

- 結果：`grm_k5_10k` 自原先 0.95× 翻正至 **3.65×**（事前預測 2.5×–3.8×，遠超 2.0× 門檻），`fn_rel = 2.62e-15`、`gr_rel = 3.70e-16`。

### 4.2 任務 2 與 B+C PoC（`R/torch_post.R`、`tests/testthat/test-torch-post.R`、`lab/jaba_torch/bc_poc_check.R`）

- 單元測試（`lab/jaba_torch/bc_post_test.log`、`lab/jaba_torch/bc_regression_check.log`）：
  - `tests/testthat/test-torch-post.R`：**129/129 全數通過**（`FAIL 0 | WARN 0 | SKIP 0 | PASS 129`）。
  - 回歸檢查：`test-torch-elgm.R` 19/19、`test-torch-internal.R` 44/44 全數通過。
- 精確數值紀錄（`lab/jaba_torch/bc_poc_check.log`）：
  1. **`P-K-2`（`jaba_laplace_normal$rsample()` 一步帶梯度 Newton，二元 2PL $U = 12, J = 5$）**：
     - autograd 梯度：`(-3.5421914694, 4.5259759491)`
     - 中央差分梯度：`(-3.5421914691, 4.5259759490)`
     - 相對誤差：**`6.623e-11`**（門檻 `<= 1e-6`）。
     - 實作筆記：首次測試抓到若 $H$ 僅在 detached $\hat z_0$ 上求值會漏掉 $\frac{\partial H}{\partial z}\frac{\partial \hat z}{\partial \phi}$（相對誤差 `0.0544`）；改在帶梯度 `z_diff` 上重算 $H(z_{\text{diff}}, \phi)$ 與 Cholesky 後，誤差立降至 `6.623e-11`。
  2. **`K-SM-1`（`jaba_signed_mixture` 負權重 `(0.6, 0.6, -0.2)`）**：
     - `mean = -0.4800000000`（解析 `-0.4800000000`）、`sd = 0.5723635209`（解析 `0.5723635209`）
     - `max |cdf(icdf(p)) - p|` = **`2.220e-16`**（門檻 `< 1e-6`）。
  3. **B+C PoC (a)：常態玩具確定性 cut（`test-l4-cut.R:148` 精確解 `beta_mean = 0.52171, beta_sd = 0.15970`）**：
     - 節點混合版（`P-J1-5`）：`beta_mean = 0.521710`（絕對誤差 **`4.647e-07`**，門檻 `< 1e-3`）、`beta_sd = 0.159699`（相對誤差 **`7.684e-06`**，門檻 `< 1%`）。
     - 梯度版（`P-K-3`）：`beta_sd = 0.159699`（相對誤差 **`7.684e-06`**，門檻 `< 0.5%`）。
  4. **B+C PoC (b)：二元 IRT 測量－結構衝突玩具 SMI $\eta$ 路徑（`K-SMI-1`）**：
     - $\eta = 0.00$：`beta_mean = 1.835448`, `beta_sd = 0.264422`（與確定性 cut 差 `< 1e-12`）
     - $\eta = 0.25$：`beta_mean = 1.801905`, `beta_sd = 0.262919`
     - $\eta = 0.50$：`beta_mean = 1.769534`, `beta_sd = 0.261461`
     - $\eta = 0.75$：`beta_mean = 1.738274`, `beta_sd = 0.260045`
     - $\eta = 1.00$：`beta_mean = 1.708071`, `beta_sd = 0.258669`（與聯合模式差 `< 1e-12`）
  5. **B+C PoC (c)：二元 2PL（$N = 80, J = 4$）免費三階平均修正 $\delta_{\mathrm{TMC}} = -v$（`K-TMC-1`）**：
     - 潛在平均 MAE：未修正 `0.075998` → TMC **`0.005622`**（降低 **92.6%**）
     - 潛在平均 RMSE：未修正 `0.091785` → TMC **`0.008325`**（降低 **90.9%**）
     - 達標率（$c = 0.5$，對 `stats::integrate()` 精確值 `0.306486`）：
       - 未修正 Laplace：`0.292766`（絕對誤差 `0.013720`）
       - TMC（$\delta_{\mathrm{TMC}} = -v$）：**`0.308478`**（絕對誤差 **`0.001992`**，誤差降低 85.5%）。

### 4.3 Kill 門檻最終判定表

| 編號 | 實測值 | Kill 門檻 | 判定 |
|---|---|---|---|
| K-GRM-1 | `test-torch-elgm.R` 19/19 PASS | `< 19/19` | **未觸發（PASS）** |
| K-GRM-2 | `grm_k5_10k` speedup `3.65x` | `< 2.0` | **未觸發（PASS）** |
| K-GRM-3 | `fn_rel = 2.62e-15`, `gr_rel = 3.70e-16` | `> 1e-12` 或 `> 1e-10` | **未觸發（PASS）** |
| P-K-1 | 5 類全數值方法皆為 `Double` (float64) | 任一非 float64 | **未觸發（PASS）** |
| P-K-2 | `rsample()` 梯度相對誤差 `6.623e-11` | `> 1e-6` | **未觸發（PASS）** |
| K-SM-1 | 負權重 `cdf/icdf` 往返誤差 `2.220e-16` | `>= 1e-6` | **未觸發（PASS）** |
| P-J1-5 | `|mean - 0.52171| = 4.647e-07`, `sd rel = 7.684e-06` | `>= 1e-3` 或 `>= 0.01` | **未觸發（PASS）** |
| P-K-3 | 梯度版 `sd rel = 7.684e-06` | `>= 0.005` | **未觸發（PASS）** |
| K-SMI-1 | $\eta = 0 / 1$ 對 cut / 聯合差 `< 1e-12`，路徑單調平滑 | `> 1e-8` | **未觸發（PASS）** |
| K-TMC-1 | MAE `0.075998 -> 0.005622`，達標率誤差 `0.013720 -> 0.001992` | 未改善 | **未觸發（PASS）** |

全部 10 項 kill 門檻皆**未觸發（10/10 PASS）**。

