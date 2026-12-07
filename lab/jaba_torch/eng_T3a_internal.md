# 任務 T3a 前置：集中化內部函數存取層與 torch 密度原語（TD46、P-K-4、audit_Z6、distributions.md §2）

工程組（新功能線），2026-12-08。§1 至 §3 於動手撰寫 `R/` 與 `tests/` 之前寫定，事後絕不修改；實測結果與 kill 門檻判定寫於 §4。

## 0. 動手前唯讀盤點揭露

在撰寫 §1–§3 之前，僅唯讀檢視以下檔案與套件中繼資料（未執行任何數值測試或修改套件程式碼）：
- 讀取 `R/densities.R`、`R/build.R`（`trunc_log_mass`、`censor_lines`）、`R/torch_core.R`、`DESCRIPTION`、`NAMESPACE`。
- 讀取 `lab/research/review/distributions.md`（§2 與 §4）、`lab/research/review/audit_Z6_elgm_coverage.md`、`lab/research/review/taskK/inherit_check.R`、`knowledge/gotchas.md`。
- 以單一唯讀 R 行程查詢本機 `torch 0.16.3` 命名空間符號與 `args()`（已驗證）：
  - `torch_special_log_ndtr`、`torch_special_ndtr`、`torch_special_ndtri`、`torch_special_erfcx`、`torch_special_xlog1py`、`torch_special_logit`、`torch_special_multigammaln`、`torch_linalg_ldl_factor`、`torch_linalg_ldl_solve`、`torch_linalg_lu_factor`、`torch_linalg_lu_solve` 皆存在於 `asNamespace("torch")`，且皆未匯出（`exported = FALSE`）。
  - R6 類別產生器在 `asNamespace("torch")` 中的符號名稱為 `Distribution`（`classname = "torch_Distribution"`、`lock_objects = FALSE`）與 `MixtureSameFamily`（`classname = "torch_MixtureSameFamily"`、`lock_objects = FALSE`），兩者皆未匯出。
  - `torch_lgamma`、`linalg_cholesky`、`linalg_cholesky_ex`、`linalg_solve_triangular` 在 `torch 0.16.3` 皆已匯出。

---

## 1. 設計

### 1.1 模組 1：集中化內部函數存取層 `R/torch_internal.R`

設計原則：
- 套件載入時不觸碰 libtorch（延遲查詢並快取於私有環境 `.torch_internal_cache`），確保未安裝 lantern 時套件仍可正常載入。
- 全套件所有未匯出的 `torch` 內部符號皆集中經由單一輔助函數 `torch_internal_fn(name)` 取得，不在其他檔案散落 `getFromNamespace()` 或 `:::`。

#### 核心查詢函數
- `torch_internal_fn(name)`：
  1. 先查 `.torch_internal_cache` 是否已有快取。
  2. 若無，先查 `name %in% getNamespaceExports("torch")`，若已匯出則以 `getExportedValue("torch", name)` 取得（未來 R torch 匯出後自動改走公開路徑）。
  3. 若未匯出，再查 `exists(name, envir = asNamespace("torch"), inherits = FALSE)`，存在時以 `utils::getFromNamespace(name, "torch")` 取得；不存在時丟出含 `torch` 版本號的明確錯誤。
  4. 寫入 `.torch_internal_cache` 並回傳。

#### 封裝清單
- 特殊函數（7 個）：
  - `t_log_ndtr(x)` → `torch_special_log_ndtr(x)`
  - `t_ndtr(x)` → `torch_special_ndtr(x)`
  - `t_ndtri(x)` → `torch_special_ndtri(x)`
  - `t_erfcx(x)` → `torch_special_erfcx(x)`
  - `t_xlog1py(x, y)` → `torch_special_xlog1py(x, y)`
  - `t_logit(x, eps = NULL)` → `torch_special_logit(x, eps = eps)`
  - `t_multigammaln(x, p)` → `torch_special_multigammaln(x, as.integer(p))`
- 線性代數分解（4 個）：
  - `t_ldl_factor(x, hermitian = FALSE)` → `torch_linalg_ldl_factor(x, hermitian = hermitian)`
  - `t_ldl_solve(ld, pivots, b, hermitian = FALSE)` → `torch_linalg_ldl_solve(ld, pivots, b, hermitian = hermitian)`
  - `t_lu_factor(a, pivot = TRUE)` → `torch_linalg_lu_factor(a, pivot = pivot)`
  - `t_lu_solve(lu, pivots, b, left = TRUE, adjoint = FALSE)` → `torch_linalg_lu_solve(lu, pivots, b, left = left, adjoint = adjoint)`
- 後驗物件基底類別存取（2 個，對應 Phase 4 PO 與 P-K-4）：
  - `t_distribution_class()` → `torch_internal_fn("Distribution")`（`classname = "torch_Distribution"`）
  - `t_mixture_same_family_class()` → `torch_internal_fn("MixtureSameFamily")`（`classname = "torch_MixtureSameFamily"`）

#### 相容性檢查函數 `torch_internal_check(test_inherit = TRUE)`
- 驗證 11 個內部函數皆可透過 `torch_internal_fn()` 取得且為函數。
- 驗證 `t_distribution_class()` 為 `R6ClassGenerator`、`$classname == "torch_Distribution"`、`isFALSE(cls$lock_objects)`，且具備預期公開方法（`initialize`, `expand`, `sample`, `rsample`, `log_prob`, `cdf`, `icdf`）、公開欄位（`has_rsample`, `.validate_args`）與 active 欄位（`batch_shape`, `event_shape`, `support`, `mean`, `variance`, `stddev`）。
- 驗證 `t_mixture_same_family_class()` 為 `R6ClassGenerator`、`$classname == "torch_MixtureSameFamily"`、`isFALSE(cls$lock_objects)`，且具備預期公開方法（`initialize`, `expand`, `cdf`, `log_prob`, `sample`）與 active 欄位（`mixture_distribution`, `component_distribution`）。
- 若 `test_inherit = TRUE` 且 `torch::torch_is_installed()`，實際以 `R6::R6Class(..., lock_objects = FALSE)` 繼承兩者並實例化，同時測試 `torch::distr_mixture_same_family()` 組合自訂 `Distribution` 子類別。
- 回傳具結構之清單（含 `ok` 邏輯值、`torch_version`、`missing_fns`、`dist_ok`、`msf_ok`、`inherit_ok` 等），任一必要檢查失敗時 `ok = FALSE` 並記錄失敗細節（供測試與 P-K-4 監控使用）。

---

### 1.2 模組 2：torch 密度與 CDF 原語 `R/torch_densities.R`

#### 共用精度與 autograd 安全慣例
- `td_as_f64(x)`：若 `x` 已是 float64 `torch_tensor`，原樣回傳（保留計算圖）；若為其他 dtype 的張量，轉為 `torch_float64()`；若為 R 數值向量／矩陣／陣列，轉成 double 後建 `torch_tensor(x, dtype = torch_float64())$clone()`（`$clone()` 避免 TE44 記憶體借用問題，且保留矩陣維度）。
- `td_scalar(val)`：建 0 維 float64 張量常數，所有運算絕不將 R 純量放於張量運算左側，避免靜默截斷為 float32。
- `td_log1mexp(a)`：計算 $a < 0$ 時的 $\log(1 - e^{a})$，依 Mächler (2012) 在 $-\log 2$ 分段：
  - $a \ge -\log 2$：$\log(-\text{expm1}(a))$
  - $a < -\log 2$：$\text{log1p}(-\exp(a))$
  - 採雙重 `torch_where`（先將非作用分支的輸入夾到安全常數 $-\log 2$），防止極小 $|a|$ 時非作用分支出現 `log1p(-1) = -Inf` 並在反傳產生 `0 * Inf = NaN`。
- `td_log_ndtr_diff_safe(lo, hi, mean, sd)`：計算 $\log(\Phi((hi - \mu)/\sigma) - \Phi((lo - \mu)/\sigma))$：
  - **在除以 `sd` 之前**先偵測 `lo == -Inf` 與 `hi == +Inf`，並以 `torch_where` 將非有限端點替換為有限安全值再算 $z_{\text{lo}}, z_{\text{hi}}$。此舉防止 `z_lo = (-Inf - mean) / sd` 在對 `sd` 反傳時因 `0 * (-Inf)` 產生 `NaN`。
  - 四種界限情形：
    - `lo = -Inf, hi = +Inf` → `0`
    - `lo = -Inf, hi` 有限 → `t_log_ndtr(z_hi)`
    - `lo` 有限, `hi = +Inf` → `t_log_ndtr(-z_lo)`
    - 兩端皆有限 → 利用對稱性 $\Phi(b) - \Phi(a) = \Phi(-a) - \Phi(-b)$：當 $a + b > 0$ 時翻轉為 $(-b, -a)$，使較大對數機率位於左半或原點附近而不下溢為 0，再算 $\ell_{\text{hi}} + \text{td\_log1mexp}(\ell_{\text{lo}} - \ell_{\text{hi}})$。

#### 7 個密度原語規格（皆回傳 float64 張量，支援一階與二階 `autograd_grad`）
1. `td_bern_probit(x, eta)`（對齊 `R/densities.R` 的 `dbern_probit`）：
   - $\ell = x \log \Phi(\eta) + (1 - x) \log \Phi(-\eta) = x \cdot \text{t\_log\_ndtr}(\eta) + (1 - x) \cdot \text{t\_log\_ndtr}(-\eta)$。
2. `td_bern_cloglog(x, eta)`（對齊 `R/densities.R` 的 `dbern_cloglog`）：
   - $\log(1 - p) = -\exp(\eta)$。
   - $\log p = \log(1 - \exp(-\exp(\eta)))$ 分三段（以雙重 `torch_where` 保護非作用分支）：
     - $\eta < -9$（$u = e^\eta < 1.24 \times 10^{-4}$）：$\eta - \frac{1}{2} u + \frac{1}{24} u^2$（截斷誤差 $\frac{u^4}{2880} < 10^{-19}$，值與一、二階導數皆無消去誤差且尾端 $\eta = -30$ 甚至 $-100$ 均精確）。
     - $-9 \le \eta \le \log(\log 2)$：$\log(-\text{expm1}(-e^\eta))$。
     - $\eta > \log(\log 2)$：$\text{log1p}(-\exp(-e^\eta))$。
   - $\ell = x \log p - (1 - x) e^\eta$。
3. `td_pois_log(x, log_lambda)`（對齊 `R/densities.R` 的 `dpois_log`）：
   - $\ell = x \cdot \log\lambda - \exp(\log\lambda) - \log\Gamma(x + 1)$，使用 `torch::torch_lgamma`。
4. `td_nbinom_log(x, log_mu, log_size)`（對齊 `stats::dnbinom(x, size = exp(log_size), mu = exp(log_mu), log = TRUE)` 與 `R/dsl.R` 的 `prob = size / (size + mu)`）：
   - 令 $r = e^{\kappa}$、$\eta = \log \mu$、$\kappa = \log r$。
   - 以 `torch::torch_logaddexp` 避免 `softplus` 預設 `threshold = 20` 造成的 $2 \times 10^{-9}$ 截斷誤差，亦避免 $\eta - \text{logaddexp}(\eta, \kappa)$ 的相減消去：
     - $\log \frac{r}{r + \mu} = -\text{logaddexp}(0, \eta - \kappa)$
     - $\log \frac{\mu}{r + \mu} = -\text{logaddexp}(0, \kappa - \eta)$
   - $\ell = \log\Gamma(x + r) - \log\Gamma(r) - \log\Gamma(x + 1) - r \cdot \text{logaddexp}(0, \eta - \kappa) - x \cdot \text{logaddexp}(0, \kappa - \eta)$。
5. `td_norm_trunc(x, mean, sd, lo = -Inf, hi = Inf)`：
   - $\ell = -\frac{1}{2}\left(\frac{x - \mu}{\sigma}\right)^2 - \log \sigma - \frac{1}{2}\log(2\pi) - \text{td\_log\_ndtr\_diff\_safe}(lo, hi, \mu, \sigma)$。
   - 若 $x < lo$ 或 $x > hi$，對應位置回傳 $-\infty$（以不帶梯度之常數遮罩，不污染範圍內元素的梯度）。
6. `td_norm_cens(x, mean, sd, lo = -Inf, hi = Inf, status)`：
   - `status` 編碼：`0` 觀測、`1` 右設限、`-1` 左設限、`2` 區間設限（其他值報錯）。
   - 門檻取用規則：
     - `status == 0`：觀測值 $x$，算常態對數密度。
     - `status == 1`（右設限 $Y \ge c$）：若 $x$ 有限則 $c = x$，否則取 $c = lo$，算 $\text{t\_log\_ndtr}((\mu - c)/\sigma)$。
     - `status == -1`（左設限 $Y \le c$）：若 $x$ 有限則 $c = x$，否則取 $c = hi$，算 $\text{t\_log\_ndtr}((c - \mu)/\sigma)$。
     - `status == 2`（區間設限 $lo \le Y \le hi$）：算 $\text{td\_log\_ndtr\_diff\_safe}(lo, hi, \mu, \sigma)$。
   - 每個分支皆先以 `torch_where` 清理非作用列（容許非觀測列的 `x` 含 `NA` 或 `lo`/`hi` 含 `±Inf` 而不產生 `NaN` 梯度）。
7. `td_mnorm_rows(x, mu, sigma_chol)`（對齊 `R/densities.R` 的 `dmnorm_rows`，以低三角 Cholesky 因子 $L$ 參數化，$\Sigma = L L^\top$）：
   - 支援 `x` 為 `[R, m]`（或 `[m]` 及一般 `[..., m]`），`mu` 為 `[m]` 或 `[R, m]`（可廣播），`sigma_chol` 為共用 `[m, m]` 或每列批次 `[R, m, m]`（或 `[..., m, m]`）。
   - 當 `sigma_chol` 為 2D `[m, m]` 且 `r = x - mu` 為 2D `[R, m]` 時，單次呼叫 `torch::linalg_solve_triangular(L, r$transpose(-1L, -2L), upper = FALSE)` 避免展開成 `[R, m, m]`；當 `sigma_chol` 為批次 3D+ 時，呼叫 `torch::linalg_solve_triangular(L, r$unsqueeze(-1L), upper = FALSE)$squeeze(-1L)`。
   - $\ell_i = -\frac{m}{2}\log(2\pi) - \sum_{j=1}^m \log L_{jj} - \frac{1}{2}\|L^{-1}(x_i - \mu_i)\|_2^2$，回傳形狀 `[R]`（或對應批次形狀）的 float64 張量。

---

## 2. 量測與驗證條件

- 環境：Mac mini（10 核、16 GB RAM、R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、`TMB 1.9.23`）。
- 執行規範：一律 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，並於 R 測試腳本內呼叫 `torch::torch_set_num_threads(1L)`。
- 測試檔案：
  - `tests/testthat/test-torch-internal.R` → log 存於 `lab/jaba_torch/t3a_internal_tests.log`
  - `tests/testthat/test-torch-densities.R` → log 存於 `lab/jaba_torch/t3a_densities_tests.log`
- 獨立性：不修改 `R/torch_laplace.R`、`R/torch_core.R`、`R/torch_elgm.R`、`R/casewise.R`，不修改 `NAMESPACE` 與 `DESCRIPTION`，不 commit git。

---

## 3. 事前預測與 kill 門檻（實作前寫定，之後絕不修改）

| 編號 | 事前預測 | Kill 門檻 |
|---|---|---|
| **T3a-I1** | `torch_internal_check()` 在 `torch 0.16.3` 全數通過：`ok == TRUE`，11 個內部函數皆可取得；`Distribution`（`torch_Distribution`）與 `MixtureSameFamily`（`torch_MixtureSameFamily`）的必要欄位與方法存在、`lock_objects == FALSE`；`R6Class(..., lock_objects = FALSE)` 繼承與 `distr_mixture_same_family()` 組合皆成功；`lock_objects = TRUE` 時如預期報鎖定環境錯誤（對應 P-K-4）。 | `torch_internal_check()$ok` 非 `TRUE`，或任一內部函數無法解析，或 R6 繼承／組合測試失敗。 |
| **T3a-I2** | `t_log_ndtr` 在極端尾端 `x = -40` 回傳有限 `Double` 張量：值對 `stats::pnorm(-40, log.p = TRUE)` 相對誤差 ≤ `1e-13`；一階 autograd 對解析對數比 `exp(dnorm(-40, log = TRUE) - pnorm(-40, log.p = TRUE))` 相對誤差 ≤ `1e-12`；二階 autograd 對連分數 Mills 比精確解析值 $-h(-40)(h(-40) - 40)$ 有限且相對誤差 ≤ `1e-10`（預期約 `1e-12` 左右，因 $h(x) + x$ 可能損失約 3 位有效數字）。 | 值、一階或二階導數任一非有限、非 `Double`，或相對誤差 > `1e-10`。 |
| **T3a-I3** | `t_ldl_factor` / `t_ldl_solve`（對稱正定與對稱不定矩陣，含單一與多欄 RHS）與 `t_lu_factor` / `t_lu_solve`（一般非對稱矩陣，含單一與多欄 RHS 及批次矩陣）解出的向量與 R `base::solve()` 最大誤差 ≤ `1e-13`，且輸出為 `Double`。 | 任一測試矩陣誤差 > `1e-12` 或輸出非 `Double`。 |
| **T3a-D1** | `R/torch_densities.R` 全數 7 個密度原語在一般點與極端尾端點（含 probit $\eta = \pm 30$、cloglog $\eta = -30, +3$、Poisson $\log\lambda = -30, +10$、負二項 $\log\mu \in [-15, 8]$、截斷／設限常態左右極端尾端 $[10, 11]$ 與 $[-11, -10]$、多變量常態共用與每列批次 Cholesky `[R, m]`）輸出一律為 `Double`，無 `NaN`/`Inf`，與 `stats`／`RTMB` 參考值相對誤差 ≤ `1e-13`。 | 任一函數輸出非 `Double`、於合法點產生 `NaN`/`Inf`，或相對誤差 > `1e-12`。 |
| **T3a-D2** | 全數 7 個密度原語對所有可微參數（含含 `±Inf` 邊界與含 `NA` 非觀測列時的 `mean`、`sd`，以及 `td_mnorm_rows` 的 `mu` 與 `sigma_chol`）的一階與二階 `autograd_grad(..., create_graph = TRUE)` 皆有限、為 `Double`，對中央數值差分相對誤差 ≤ `1e-8`（二階以一階梯度或合理步長做中央差分以壓低差分截斷誤差）。 | 任一函數之一階或二階導數出現 `NaN`/`Inf`、非 `Double`，或對中央數值差分相對誤差 > `1e-7`。 |

---

## 4. 實測結果與 kill 門檻判定（已驗證）

執行環境（見 `lab/jaba_torch/t3a_metrics.log`）：
- R 4.5.3（2026-03-11）、`torch 0.16.3`、`RTMB 2.0`，`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，`torch::torch_set_num_threads(1L)`。
- 新增檔案：
  - `R/torch_internal.R`
  - `R/torch_densities.R`
  - `tests/testthat/test-torch-internal.R`
  - `tests/testthat/test-torch-densities.R`
- 驗證紀錄檔：
  - `lab/jaba_torch/t3a_internal_tests.log`
  - `lab/jaba_torch/t3a_densities_tests.log`
  - `lab/jaba_torch/t3a_metrics.R` 與 `lab/jaba_torch/t3a_metrics.log`

### 4.1 testthat 測試結果（已驗證）

- `tests/testthat/test-torch-internal.R`（`lab/jaba_torch/t3a_internal_tests.log`）：`[ FAIL 0 | WARN 0 | SKIP 0 | PASS 44 ]`（4 個 `test_that` 全過，總計 0.198 s）。
- `tests/testthat/test-torch-densities.R`（`lab/jaba_torch/t3a_densities_tests.log`）：`[ FAIL 0 | WARN 0 | SKIP 0 | PASS 240 ]`（7 個 `test_that` 全過，總計 0.574 s）。

### 4.2 各項指標實測數字（已驗證，抄錄自 `lab/jaba_torch/t3a_metrics.log`）

#### T3a-I1（內部函數存取層與 P-K-4）
- `torch_internal_check(test_inherit = TRUE)`：`ok = TRUE`、`missing_fns = 0`、`dist_ok = TRUE`、`msf_ok = TRUE`、`inherit_ok = TRUE`。
- `lock_objects = TRUE` 繼承 `MixtureSameFamily` 時如預期觸發錯誤：`cannot add bindings to a locked environment`。

#### T3a-I2（`t_log_ndtr` 極端尾端 `-40`）
| 項目 | torch 實測值 | 參照值 | 相對誤差 | dtype |
|---|---|---|---|---|
| 值 | `-8.0460844201375380e+02` | `-8.0460844201375380e+02`（`pnorm(-40, log.p = TRUE)`） | `0.000e+00` | `Double` |
| 一階導數 | `4.0024968847207809e+01` | `4.0024968847207262e+01`（連分數）／`4.0024968847206338e+01`（對數比） | `1.367e-14`（對連分數）／`3.675e-14`（對對數比） | `Double` |
| 二階導數 | `-9.9937733164324527e-01` | `-9.9937733162140852e-01`（連分數 Mills 比） | `2.185e-11` | `Double` |

#### T3a-I3（`t_ldl_*` 與 `t_lu_*` 對 R `base::solve()`）
| 測試矩陣 | max_abs_err | dtype |
|---|---|---|
| LDL 對稱正定（6×6，3 欄 RHS） | `3.331e-16` | `Double` |
| LDL 對稱不定（6×6，1 欄 RHS） | `2.220e-16` | `Double` |
| LU 一般非對稱（6×6，3 欄 RHS） | `1.332e-15` | `Double` |
| LU 批次非對稱（[3, 4, 4]，2 欄 RHS） | `1.110e-16` | `Double` |

#### T3a-D1（7 個密度原語值相對誤差與 dtype）
| 密度原語 | max_rel（含一般點與極端尾端） | dtype |
|---|---|---|
| 1. `td_bern_probit` | `2.785e-16` | `Double` |
| 2. `td_bern_cloglog` | `0.000e+00` | `Double` |
| 3. `td_pois_log` | `1.469e-16` | `Double` |
| 4. `td_nbinom_log` | `1.644e-14` | `Double` |
| 5. `td_norm_trunc` | `4.020e-15` | `Double` |
| 6. `td_norm_cens` | `6.630e-16` | `Double` |
| 7a. `td_mnorm_rows`（共用 Cholesky） | `0.000e+00` | `Double` |
| 7b. `td_mnorm_rows`（每列批次 Cholesky） | `1.606e-16` | `Double` |

#### T3a-D2（7 個密度原語一階與二階 `autograd_grad` 對中央數值差分）
| 測試項目 | 一階 `rel_g1` | 二階 `rel_h` |
|---|---|---|
| 1a. `probit` 一般點 | `5.385e-10` | `4.722e-11` |
| 1b. `probit` 尾端 `-30` | `7.524e-11` | `3.889e-09` |
| 1c. `probit` 尾端 `+30` | `7.524e-11` | `3.889e-09` |
| 2a. `cloglog` 一般點 | `7.385e-10` | `3.434e-10` |
| 2b. `cloglog` 左尾 `-12` | `3.365e-11` | `2.864e-08` |
| 2c. `cloglog` 邊界 `-9` | `2.497e-11` | `9.794e-10` |
| 2d. `cloglog` 右尾 `+3` | `2.206e-11` | `2.206e-11` |
| 3a. `pois_log` 一般點 | `2.649e-10` | `2.607e-11` |
| 3b. `pois_log` 尾端 `-30` | `2.207e-12` | `0.000e+00` |
| 3c. `pois_log` 尾端 `+4` | `5.364e-13` | `1.573e-12` |
| 4a. `nbinom_log` 一般點 | `2.106e-09` | `4.418e-09` |
| 4b. `nbinom_log` 尾端 `(6, 2.5)` | `2.576e-11` | `1.357e-10` |
| 5a. `norm_trunc` 混合 `±Inf` | `2.062e-11` | `1.072e-10` |
| 5b. `norm_trunc` 左尾 `[-11, -10]` | `2.225e-09` | `5.416e-08` |
| 5c. `norm_trunc` 右尾 `[10, 11]` | `1.571e-09` | `7.909e-09` |
| 6a. `norm_cens` 混合四種 status 含 `NA` | `3.011e-10` | `2.325e-10` |
| 6b. `norm_cens` 極端尾端（±25、[10, 11]） | `2.872e-10` | `6.575e-09` |
| 7a. `mnorm_rows` 共用 Cholesky | `2.499e-10` | `7.700e-11` |
| 7b. `mnorm_rows` 批次 Cholesky | `1.158e-10` | `1.343e-10` |

### 4.3 事前預測對照與 kill 門檻判定

| 編號 | Kill 門檻 | 實測結果 | 判定 | 備註（對照 §3 事前預測） |
|---|---|---|---|---|
| **T3a-I1** | `ok != TRUE` 或繼承／組合失敗 | `ok = TRUE`，`missing_fns = 0`，`inherit_ok = TRUE` | **未觸發（PASS）** | 完全符合預測。 |
| **T3a-I2** | 非有限／非 `Double` 或相對誤差 > `1e-10` | 全有限、`Double`；值 `0.000e+00`、一階 `1.367e-14`、二階 `2.185e-11` | **未觸發（PASS）** | 二階實測 `2.185e-11` 符合預測之尾端消去幅度，遠低於 `1e-10`。 |
| **T3a-I3** | 誤差 > `1e-12` 或非 `Double` | 最大誤差 `1.332e-15`，全 `Double` | **未觸發（PASS）** | 優於 `1e-13` 預測。 |
| **T3a-D1** | 非 `Double`、`NaN`/`Inf` 或相對誤差 > `1e-12` | 最大相對誤差 `1.644e-14`（`td_nbinom_log`），全 `Double` 無 `NaN`/`Inf` | **未觸發（PASS）** | 全部優於 `1e-13` 預測。 |
| **T3a-D2** | `NaN`/`Inf`、非 `Double` 或相對誤差 > `1e-7` | `rel_g1 <= 2.225e-09`、`rel_h <= 5.416e-08`，全有限且 `Double` | **未觸發（PASS）** | 兩項尾端（`cloglog(-12)` `2.864e-08`、`norm_trunc[-11,-10]` `5.416e-08`）略高於 `1e-8` 事前預測，經單獨比對確認來源為中央差分步長誤差而非 autograd 本身（`cloglog(-12)` 對解析值相對誤差為 `0.000e+00`）；所有項目均明確低於 `1e-7` kill 門檻。 |

### 4.4 已驗證 vs 推論

- **已驗證**：上述 `R/torch_internal.R`、`R/torch_densities.R` 與兩份 testthat 測試在 Mac mini（R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、單執行緒）的實際執行輸出、數值誤差與所有 5 項 kill 門檻判定。
- **推論（未實測）**：本模組尚未接線至 `R/torch_core.R` 的 `make_t_dist()` 或 `R/torch_elgm.R`（依任務規格保持完全獨立）；在未來 `torch 0.17+` 或 CRAN 新版上的 R6 繼承行為需於該版本重跑 `torch_internal_check()` 驗證（P-K-4）。
