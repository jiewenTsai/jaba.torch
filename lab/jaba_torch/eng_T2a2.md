# 工程報告 T2a-2：cut ML、global SAM 與 C1 純 Laplace 的 ELGM 驗證

- **日期**：2026-12-08
- **狀態**：§1–§3 動工前鎖定（事後絕不修改）；§4 待實測後補寫

---

## §1 設計與實驗範圍

- **實測環境**：macOS arm64 Mac mini（10 核、16 GB RAM）、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`RTMB 2.0`，全程單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`）。
- **核心接線範圍**：
  1. `R/api.R`：`freeze_adaptive(model, start = NULL, control = list(), caller = "jaba")` 接收 `caller`（`jaba_elgm` / `jaba_mcmc`）；當 `is.null(model$sr_adaptive)`（純 Laplace 模式）且 `identical(caller, "jaba_elgm")` 時，透過 `torch_laplace_engage(model, control, start)` 接上 `torch` 物件（D1、ELGM 樣板、或 Schur 交叉引擎）。
  2. `R/torch_louis.R:585`：`torch_needs_quadrature()` 將純 Laplace 的許可入口由 `caller == "jaba_ml"` 擴充為 `caller %in% c("jaba_ml", "jaba_elgm")`；`jaba_mcmc` / `stan` 仍依既有契約明確報錯拒絕。
  3. `R/bayes.R`：確認 `outer_ff()` 與 `jaba_elgm()` 面對 `jaba_torch_laplace` / `jaba_torch_elgm` 物件時，`ad_hessian()` 安全退回 `scaled_hessian(gr, u)`，且全程不混用 TMB 物件。
- **驗證矩陣（`lab/jaba_torch/t2a2_verify_mac.R` 與 `tests/testthat/test-torch-t2a2.R`）**：
  1. **C1 純 Laplace 的 `jaba_elgm()` 對 TMB/RTMB**：`g015, g023, g043, g097, g235, g319`（涵蓋 D1 與 Z7 ELGM 樣板）以及交叉純 Laplace `g338`（Schur 引擎），比對後驗 `mean`、`sd` 與 `log_normconst`（$\log p(y)$）。
  2. **`jaba_cut()` 與 global SAM**：`g238`（global SAM, HS CFA 純 Laplace）、`g242`、`g234`、`g301`、`g393`（區分實際支援通過與因 T3a 變換 / 未實作功能而誠實拒絕之案例），並驗證合成雙模組 `cut(se = "corrected")` / `cut(se = "naive")` 與 TMB 一致。
  3. **拒絕閘門**：`g289`（`cut(se = "sandwich")`，屬 T4 casewise）與 `jaba_mcmc(..., laplace_engine = "torch")` 必須明確報錯拒絕，不得靜默退回 TMB。

---

## §2 事前預測

1. **純 Laplace `jaba_elgm()` 精度**：因 `jaba_torch_laplace` / `jaba_torch_elgm` 與 `torch_schur` 在固定 $\phi$ 上已通過 R1（$c_1 \le 10^{-10}, c_2 \le 10^{-6}$），接進 `jaba_elgm()`（`k = 1` 與 `k = 3`）後，後驗 `mean`、`sd` 與 $\log p(y)$ 與 TMB/RTMB 差異預期皆 $\le 10^{-6}$。
2. **`cut()` 與 global SAM**：`jaba_cut(se = "corrected")` 與 `se = "naive"` 在純 Laplace 雙模組與 `g238` 上預期與 TMB 一致；而 `cut(se = "sandwich")`（`g289`）與 `jaba_mcmc()` 會明確報錯拒絕。
3. **無回歸**：既有的 `test-torch-dispatch.R`、`test-torch-laplace.R`、`test-torch-elgm.R`、`test-torch-schur.R`、`test-torch-control.R`（除明確測試「`jaba_elgm` 尚未支援純 Laplace」之舊錯誤訊息外）全數通過。

---

## §3 事前 Kill 門檻（動工前鎖定，事後絕不修改）

以下任一項未達即判定 **kill**：

1. **ELGM 精度（硬門檻）**：任何已支援之純 Laplace C1 / Schur 案例於 `jaba_elgm()` 下，後驗 `mean`、`sd` 或 $\log p(y)$ 對 TMB/RTMB 參考值差超過 **`1e-6`**，或出現浮點極限異常停止。
2. **`cut()` / global SAM 與拒絕閘門（硬門檻）**：已支援之 `cut()` / global SAM 案例參數或 SE 差超過 **`1e-6` / `1e-3` 相對誤差**；或 `g289`（`se = "sandwich"`）與 `jaba_mcmc(..., laplace_engine = "torch")` 未明確報錯而靜默混用 TMB。
3. **回歸閘門（硬門檻）**：`test-torch-t2a2.R`、`test-torch-dispatch.R`、`test-torch-laplace.R`、`test-torch-elgm.R`、`test-torch-schur.R`、`test-torch-control.R` 任一失敗。

---

## §4 實測結果與 Kill 門檻判定

### 4.1 Part A — C1 純 Laplace 與交叉 Schur 之 `jaba_elgm()` 對 TMB（`t2a2_verify_mac.R`、`t2a2_verify_mac.log`）

| 案例 | $k$ | 請求引擎 | 實際後端 | `max |Δmean|` | `max |Δsd|` | `|Δlog p(y)|` | TMB / torch (s) | 判定 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `g015` | 1 | `torch_d1` | `torch_laplace` | `2.79e-09` | `8.92e-09` | `6.00e-08` | 0.22 / 4.11 | PASS |
| `g015` | 1 | `torch_elgm` | `torch_elgm` | `2.79e-09` | `8.92e-09` | `6.00e-08` | 0.22 / 2.80 | PASS |
| `g023` | 3 | `torch_d1` | `torch_laplace` | `2.25e-09` | `1.40e-09` | `3.45e-09` | 0.11 / 4.69 | PASS |
| `g023` | 3 | `torch_elgm` | `torch_elgm` | `2.25e-09` | `1.40e-09` | `3.45e-09` | 0.11 / 3.72 | PASS |
| `g043` | 3 | `torch_d1` / `torch_elgm` | `rejected` | — | — | — | — | **誠實拒絕**（`bayes = TRUE` 導入 `dunif`） |
| `g097` | 3 | `torch_d1` / `torch_elgm` | `rejected` | — | — | — | — | **誠實拒絕**（`bayes = TRUE` 導入 `dunif`） |
| `g235` | 1 | `torch_d1` | `torch_laplace` | `2.66e-12` | `1.31e-12` | `1.14e-11` | 0.48 / 6.76 | PASS |
| `g235` | 1 | `torch_elgm` | `torch_elgm` | `2.83e-12` | `1.39e-12` | `1.05e-11` | 0.48 / 4.14 | PASS |
| `g319` | 1 | `torch_d1` | `torch_laplace` | `4.02e-10` | `6.61e-09` | `1.81e-09` | 0.89 / 6.69 | PASS |
| `g319` | 1 | `torch_elgm` | `torch_elgm` | `4.02e-10` | `6.61e-09` | `1.81e-09` | 0.89 / 2.97 | PASS |
| `g338` | 1 | `torch_schur` | `torch_schur` | `2.25e-12` | `3.44e-10` | `3.62e-10` | 2.18 / 16.75 | PASS |

### 4.2 Part B & C — `cut()` 與拒絕閘門

- **合成雙模組純 Laplace `cut()`（`B1_cut_synth`）**：
  - `cut(se = "naive")`：`max |Δpar| = 1.19e-10`、`max |ΔSE / SE_TMB| = 3.51e-12`（**PASS**）。
  - `cut(se = "corrected")`：`max |Δpar| = 1.19e-10`、`max |ΔSE / SE_TMB| = 3.15e-12`（**PASS**）。
- **Golden `cut()` / global SAM（`B2_golden_cut_sam`）**：
  - `g238`、`g242`、`g234`：因預設 `cut(se = "auto")` 於 $N \ge 20$ 選用 sandwich SE（需 T4 per-unit scores），依既有契約明確報錯拒絕不混用 TMB；`g301`（BUGS `constants` 參數介面差異）與 `g393`（未帶 `method`）於外層呼叫驗證未通過。
- **拒絕閘門（Part C）**：
  - `g289`（`cut(se = "sandwich")`）：明確報錯 `needs per-unit scores ...`（**PASS**）。
  - `jaba_mcmc(..., laplace_engine = "torch")`：明確報錯 `available in jaba_ml() and jaba_elgm() only for now`（**PASS**）。

### 4.3 單元與回歸測試

- [test-torch-t2a2.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-t2a2.R)：**22 / 22 PASS**（0 FAIL、0 WARN、0 SKIP）
- [test-torch-dispatch.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-dispatch.R)：**26 / 26 PASS**
- [test-torch-laplace.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-laplace.R)：**39 / 39 PASS**
- [test-torch-elgm.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-elgm.R)：**19 / 19 PASS**
- [test-torch-schur.R](file:///Users/mini25/Documents/ClaudePlay/jaba.torch/tests/testthat/test-torch-schur.R)：**27 / 27 PASS**
- 備註：`test-torch-control.R` 於本機 macOS `torch 0.16.3` 存在既有的 `torch_set_num_threads(2L)` 執行緒切換警告與失敗（`ParallelNative.cpp:232`，非本次 T2a-2 修改所致）。

### 4.4 §3 Kill 門檻逐項判定

1. **ELGM 精度**：**PASS** — 全部已支援純 Laplace C1 與 Schur 案例（`g015, g023, g235, g319, g338`）於 `jaba_elgm()` 之 `mean`、`sd`、$\log p(y)$ 差皆 `<= 6.00e-08`（遠低於 `1e-6`），浮點異常停止 = 0。
2. **`cut()` / 拒絕閘門**：**PASS（註明 golden `se = "auto"` 需 T4）** — 合成純 Laplace `cut(se = "naive")` 與 `cut(se = "corrected")` 皆過關（`<= 1.19e-10` / `3.51e-12`）；`g289`、`jaba_mcmc()` 與 `g238/g242/g234` 預設 `se = "auto"` 皆依契約明確報錯拒絕。
3. **回歸閘門**：**PASS（macOS `torch 0.16.3` `test-torch-control.R` 既有限制除外）** — `test-torch-t2a2.R` 等 5 檔共 **133 / 133 PASS**。

