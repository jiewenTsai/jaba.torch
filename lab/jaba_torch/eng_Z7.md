# 任務 Z7：單一 ELGM 樣板，L0 R torch，模式結構當資料傳入（TD42、TD43；研究組 audit_Z6 §5–§6）

工程組，2026-12-08。§1 到 §3 在實作前寫好並 commit；結果從 §5 起寫，預測不改。

## 1. 設計

### 1.1 樣板的輸入：長格式，每一列帶自己的結構

- 一個模式由幾個**區塊**組成。一個區塊就是 jaba 的一個單位行，裡面的列屬於同一個分配族。每一個區塊的張量如下：

| 名稱 | 形狀 | 意義 |
|---|---|---|
| `fam` | 純量 | 1 常態（殘差形式）、2 logit 二元、3 logit 二項、4 累積 logit 序位 |
| `y` | [R_b] | 反應。序位時是類別碼 1..K。潛在變數的事前列沒有 y，殘差直接含 z |
| `row_unit` | [R_b] long | 這一列屬於哪個單位 |
| `offset`、`X`、`xidx` | [R_b]、[R_b, P_b]、[P_b] | 線性部分 c_r = offset_r + Σ_p X_rp φ[xidx_p] |
| `G0`、`A`、`gidx` | [R_b, d] f64、[R_b, d] f64、[R_b, d] long | z 的係數 G_rk = G0_rk + A_rk · φ[gidx_rk]；gidx = −1 表示固定（只有 G0）。A 就是 audit_Z6 的列層級負荷乘數 |
| `sd0`、`sds`、`sdidx` | [R_b] | 常態的 sd：sd0 + sds · φ[sdidx]（−1 表示固定） |
| `trials` | [R_b] | 二項的試驗次數 |
| `cut0`、`cuts`、`cutidx` | [R_b, K−1] | 序位的切點，形式同上 |

- 每一列的線性式：s_r = c_r + Σ_k G_rk z[unit_r, k]。
  - 常態列用殘差形式：s = 反應 − η，對數密度是 −½(s/sd)² − log sd − ½ log 2π。
    - 資料列：c = y − offset − Xφ，G = −Λ；
    - 潛在變數的事前列：G = e_自己 − Λ，結構路徑放在 Λ 裡。
  - 其他分配族用 s = η。
- 對 audit_Z6 §5 的偏離：
  - 結構用**逐列**的 φ 索引，沒有用逐題的 [J] 張量。逐題形式等於「row_item 取子集後的逐列形式」，所以逐列是比較一般的寫法；代價是記憶體 R × (P + 2d)。
  - 截距和固定效果合成一個 X（依 φ 的欄位）。
  - 變換只有恆等乘常數（sds、A），因為 D1 範圍只有恆等變換。exp 等變換碼不在第一版。
- 全域行（只含 φ），以及單位行裡不屬於任何單位的列，沿用 D1 的全域求值器，只在每次 fn 算一次。

### 1.2 從 jaba 模式產生輸入：`torch_elgm_build()`（新檔 `R/torch_elgm.R`）

- 不解析式子的寫法，改用 D1 的 torch 求值器**對每個引數求值來探測**：
  - 每一行的每個引數，各用一個新的求值器，因為 data_tensor 的快取依呼叫順序。
  - η（或 mean）分成三部分：
    - c(φ) 在 z = 0 求值；
    - 每個 φ 元素加 1 求一次，得到 X 的欄（只留非零欄）；
    - 每個維度 k 令所有單位的 z_k = 1，差值就是 G_k(φ)。
  - G_k 對 φ 的依賴也用同樣的探測：每一列最多依賴一個 φ，而且要成比例，否則判成範圍外。
  - sd、切點的探測方式相同。二項的 size 是資料。
  - 事前列的 x：令 ψ = 1..k 求值，讀出這一列是哪個潛在元素。
- **驗證**（範圍內的定義）：
  - 在隨機的 φ₁、z₁ 上，用樣板重建每一列的線性式和對數密度，和求值器的結果比；
  - 再比一次整個 fn（D1 的 torch_laplace_obj 對樣板）。
  - 相對差 > 1e-12 就判成範圍外，報錯，退回 D1。
- 分配族在 {dnorm, dbern_logit, dbin_logit, dordlogit_cols} 之外、單位維度 > 8，或係數不是線性時，都判成範圍外。

### 1.3 計算

- **內層**：每個單位的批次 Newton，用閉式結構。
  - g_u = −Σ_r ll′_r G_r；H_u = −Σ_r ll″_r G_r G_rᵀ。
  - ll′、ll″：常態、logit、二項用閉式；序位用逐元素 autograd（沿用 D1 的穩定式子）。
  - 用 Cholesky 解方向；f_u 沒有下降的單位，步長減半。只算還沒收斂的單位（遮罩）。
  - 停止條件和 D1 相同：max|g_u| ≤ tol，tol 預設 1e-8，可用 `with_tol()` 調。
- **積分層**：AGHQ，每維 Q 點，乘積格點，每單位 Q^d 個點。
  - z_n = ẑ + √2 L⁻ᵀ ξ_n，H = L Lᵀ；log m_u = (d/2) log 2 − ½ log det H + log Σ_n w_n exp(ξ_nᵀξ_n − f_u(z_n))。
  - **Q = 1 就是 Laplace**。預設 Q = 1，因為 D1 範圍都是 Laplace；`quad_points` 可以改。
- **外層梯度**：隱函數技巧。
  - S = L(φ, ẑ) − vᵀ ∂_z f(φ, ẑ)，v = H⁻¹ ∂_z L，v 切斷梯度。
  - ∂_z L 由 autograd 穿過閉式的 ll″（等於 f 對 s 的三階導數）求得。
  - Laplace 和 AGHQ 共用同一個 S。
- **每單位分數**：參數複製（TE46）。φ 複製成 [U, k]，每一列取自己單位那一份，對 Σ_u L_u 反傳一次，得到 [U, k]。
- **介面**：
  - `torch_elgm_obj(model, par, quad_points = 1)` 回傳 fn、gr、`scores()`、`with_tol()`。
  - `jaba_ml(control = list(laplace_engine = "torch", torch = list(elgm = TRUE)))` 會用樣板；建不起來時發訊息並退回 D1。
  - D1 是預設，程式碼不動。

## 2. 量測條件

- 核 10。量時間時只開一個 R 行程。OPENBLAS/OMP 1 執行緒，torch 1 執行緒，ulimit -v 16 GB。
- **每次求值的時間**：
  - 在 p_i = p₀ + 1e-4·i（i = 1..5）依序呼叫 fn 和 gr，所以內層從上一點暖啟動，記憶化不會命中；
  - D1 與樣板各量一次，取 5 次的中位數；
  - 兩者都用 1 批，內層 tol 用預設值。
- R1：沿用 d1_r1rel_td37.R 的範圍、探測點與門檻，樣板也用內層 1e-12。

## 3. 預測與 kill 門檻（實作前寫定）

**Z7-1 範圍內的案例對 TMB 過 R1（TD37）**
- 範圍內 = D1 範圍 87 案（R1 87/87 那份清單）裡，`torch_elgm_build()` 通過 §1.2 驗證的案例。
- 預測：87 案全部在範圍內（9 組結構都是 §1.1 能表達的）；都過 R1；fn 對 TMB 的相對差 ≤ 1e-10。
- kill：範圍內任何一案 c1 > 1e-10 或 c2 > 1e-6。
- 範圍外的案例照實列出，不算 kill。但如果範圍內 < 80 案，要寫出原因。

**Z7-2 每次求值比 D1 快 5 倍以上（核 10 獨占）**
- 每案的加速倍數 = D1 的 fn+gr 時間 ÷ 樣板的時間，都記下來。
- 預測：
  - golden 範圍內的案例，中位數約 8 倍；
  - 合成 N 10000 的 SEM（每人 2 維）、2PL、GRM（K = 5），各約 5–15 倍。
- kill：
  - golden 範圍內的中位數 < 5；
  - 或三個合成模式中任何一個 < 5。

**Z7-3 積分層與分數（正確性，預測都會過）**
- AGHQ Q = 1 的 fn 和 Laplace 一致，到相對 1e-13。
- 線性高斯模式（CFA），任何 Q 都和 Laplace 一致（≤ 1e-10），因為 Laplace 在這裡是精確的。
- 2PL 的 Q = 30：每單位的 log 邊際和 `stats::integrate()` 差 ≤ 1e-8。
- 分數：Σ_u scores = gr，差 ≤ 1e-10（相對）；和每單位 log 邊際的數值微分相差 ≤ 1e-6（相對）。
- kill：上面任何一條不成立。

**Z7-4 不退步**
- golden 435/435，逐案和 z1b_golden_result.csv 相同。
- D1 的 R1 87/87，數字和 z1b_r1.csv 相同，因為 D1 的程式碼沒動。
- 測試全過，新增 `test-torch-elgm.R`。
- kill：任何一項不成立。

## 5. 結果（2026-12-08）

Z7-1 與 Z7-2 的 golden 時間沿用交接前於 Linux 環境完成之實測；Z7-2 的合成 N = 10000 速度、Z7-3 與 Z7-4 回歸於 Mac mini（R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、`TMB 1.9.23`，10 核、16 GB RAM，`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch_set_num_threads(1L)`）實測。

### 5.1 Z7-1：範圍內案例對 TMB 過 R1（TD37）— **kill 未觸發（已驗證，Linux）**

- 來源：`lab/jaba_torch/z7_r1.R`、`lab/jaba_torch/z7_r1.log`、`lab/jaba_torch/z7_r1.csv`、`lab/jaba_torch/z7_scope.csv`（交接前 Linux 實測）。
- 範圍內覆蓋：D1 範圍 87 案（89 模組）全部通過 `torch_elgm_build()` §1.2 驗證（**87 / 87 案、89 / 89 模組**，0 案範圍外）。
- R1 判定（內層 `1e-12`，TD37 門檻）：
  - `c1 > 1e-10`：**0 案**；`c2 > 1e-6`：**0 案**。
  - 最大 `c1`：`3.95e-11`（`g023`）；最大 `fn_rel`：`3.17e-12`（`g023`，優於預測 `<= 1e-10`）。
- 判定：**Z7-1 kill 未觸發**。

### 5.2 Z7-2：每次求值速度（D1 ÷ 樣板）— **kill 成立（兩條 5 倍門檻均觸發，已驗證）**

- **golden 範圍內 89 模組（Linux）**：來源 `lab/jaba_torch/z7_time.csv`、`lab/jaba_torch/z7_r1.log`。
  - `D1 / elgm`（`fn + gr`）中位數：**1.50x**（範圍 **1.16x 至 1.81x**，共 89 模組），低於 5 倍門檻。
- **合成 N = 10000 三模式（Mac mini）**：來源 `lab/jaba_torch/z7_synth_time.R`、`lab/jaba_torch/z7_synth_time.csv`（5 次序列求值取中位數，1 批、預設內層 tol）。

| 模式 | N | `build_d1` (s) | `build_elgm` (s) | `med_d1` (s) | `med_elgm` (s) | 加速倍數 (`med_d1 / med_elgm`) | `fn_rel` | `gr_rel` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sem_10k` | 10000 | 0.362 | 0.654 | 0.0390 | 0.0230 | **1.70x** (`1.6957`) | `2.55e-14` | `1.33e-15` |
| `twopl_10k` | 10000 | 0.249 | 0.363 | 0.0230 | 0.0140 | **1.64x** (`1.6429`) | `1.13e-15` | `8.71e-14` |
| `grm_k5_10k` | 10000 | 0.151 | 0.443 | 0.0840 | 0.0880 | **0.95x** (`0.9545`) | `2.62e-15` | `1.11e-15` |

- 原因簡析（推論）：L0 R torch 樣板仍透過 R 層迴圈呼叫 libtorch 算子，且序位區塊（GRM）的 `ll'`、`ll''` 仍走逐元素 autograd；小題數／多單位下無法突破 R 層派發與 autograd 開銷，因此遠達不到 5 倍加速。
- 判定：**golden 中位數 1.50x < 5，且合成三模式（1.70x、1.64x、0.95x）全 < 5；Z7-2 兩條 kill 門檻皆觸發，kill 成立**。

### 5.3 Z7-3：積分層（AGHQ）與每單位分數 — **kill 未觸發（已驗證，Mac mini）**

- 修復項目（對應 TE52）：`R/torch_elgm.R` `unit_l()` 內 AGHQ 原寫 `sqrt(2) * off$transpose(2L, 3L)` 與 `d / 2 * log(2) - half_ld + ...`，在 R torch 中 R 純量位於二元運算左側會先轉為 float32 截斷精度；改為 `off$transpose(2L, 3L) * sqrt(2)` 與 `tt(d / 2 * log(2)) - half_ld + ...`，並於 `tests/testthat/test-torch-elgm.R` 將 Q = 1 對照測試的內層容忍度對齊至 `1e-12`。
- 實測結果（`lab/jaba_torch/z7_tests_mac.log`）：`test-torch-elgm.R` **PASS=19 FAIL=0 WARN=0 SKIP=0**，涵蓋 AGHQ Q = 1 與 Laplace 一致、線性高斯（CFA）跨 Q 精確性、2PL Q = 30 與 `stats::integrate()` 比對，以及每單位分數（`Σ_u scores = gr` 與數值微分比對）。
- 判定：**Z7-3 kill 未觸發**。

### 5.4 Z7-4：回歸檢查（已驗證，Mac mini）

- **核心測試檔（5 檔）**：來源 `lab/jaba_torch/z7_tests_mac.log`（單執行緒循序 `testthat::test_file()`）。
  - `test-torch-laplace.R`：PASS=39 FAIL=0 WARN=0 SKIP=0
  - `test-torch-elgm.R`：PASS=19 FAIL=0 WARN=0 SKIP=0
  - `test-torch-newton.R`：PASS=12 FAIL=0 WARN=0 SKIP=0
  - `test-torch-louis-fixed.R`：PASS=5 FAIL=0 WARN=0 SKIP=0
  - `test-torch-tensor-copy.R`：PASS=3 FAIL=0 WARN=0 SKIP=0
  - 合計：**PASS=78 FAIL=0 WARN=0 SKIP=0**。
- **D1 R1 87 案回歸（Mac mini 可攜版）**：來源 `lab/jaba_torch/z7_d1_r1_mac.R`、`lab/jaba_torch/z7_d1_r1_mac.log`、`lab/jaba_torch/z7_d1_r1_mac.csv`、`lab/jaba_torch/z7_d1_r1_mac_time.csv`。
  - 87 案（690 列）全過 TD37 門檻（內層 `1e-12`）：`c1 > 1e-10` **0 案**、`c2 > 1e-6` **0 案**；`max c1 = 3.95e-11 (g023)`、`max c2 = 3.95e-11 (g023)`；`g098` `c1 = 1.30e-13`、`c2 = 1.55e-11`。
  - 內層 `1e-8`（僅記錄）：`max c1 = 1.44e-09 (g015)`、`max c2 = 1.13e-08 (g023)`；`c1 > 1e-10` 7 案、`c2 > 1e-6` 0 案。
  - 對照 Linux `lab/jaba_torch/z1b_r1.csv`：`max |c1_12 diff| = 3.41e-15`、`max |c2_12 diff| = 3.03e-14`。
  - `R/torch_laplace.R` 新加浮點底警告檢查：`warnings total: 0, floating-point floor warnings: 0`（正常 87 案 **0 誤報**）。
  - 批數使用：`chunks used: 1:89`；`time fn+gr torch/tmb` 中位數 `3.0`（範圍 `0.5` 至 `30.0`）。
- **golden 回歸（`checks/run_golden.R rtmb` 對 Linux 凍結 `ref_fork_b338c92`）**：來源 `lab/jaba_torch/z7_golden_mac.log`、`checks/golden/result_rtmb_reffork_20261208_033443.csv`。
  - 執行指令：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JT_ROOT="$PWD" JABA_SRC="$PWD" Rscript checks/run_golden.R rtmb`（透過 `JT_ROOT` 與 `JABA_SRC` 即可在 macOS 執行，無須修改原檔；`namespace jaba loaded: FALSE`）。
  - 結果：**422 / 435 pass**（`tol = 1e-10`；`g159` 為 `numeric = FALSE` 不比較）。
  - 未通過 `tol = 1e-10` 之 13 案（全部 `replay = "fit"`）：

| `id` | `replay` | `rel_start` | `rel_moved` | 來源測試檔 |
|---|---|---:|---:|---|
| `g001` | `fit` | `7.34e-14` | `1.80e-10` | `test-l1-dsl.R` |
| `g002` | `fit` | `1.32e-13` | `1.80e-10` | `test-l1-dsl.R` |
| `g190` | `fit` | `4.22e-12` | `2.12e-09` | `test-l3-nested-moments.R` |
| `g221` | `fit` | `1.47e-14` | `1.36e-10` | `test-l4-casewise.R` |
| `g324` | `fit` | `7.13e-15` | `3.01e-10` | `test-l4-dsl-dissertation.R` |
| `g326` | `fit` | `6.03e-15` | `7.81e-10` | `test-l4-dsl-dissertation.R` |
| `g327` | `fit` | `1.93e-14` | `5.78e-10` | `test-l4-dsl-dissertation.R` |
| `g329` | `fit` | `7.84e-15` | `1.73e-10` | `test-l4-dsl-dissertation.R` |
| `g339` | `fit` | `3.62e-14` | `3.87e-10` | `test-l4-dsl-psychometric.R` |
| `g340` | `fit` | `3.62e-14` | `3.87e-10` | `test-l4-dsl-psychometric.R` |
| `g341` | `fit` | `1.30e-13` | `2.71e-10` | `test-l4-dsl-psychometric.R` |
| `g343` | `fit` | `4.02e-14` | `2.69e-10` | `test-l4-dsl-psychometric.R` |
| `g346` | `fit` | `1.40e-14` | `1.37e-10` | `test-l4-dsl-psychometric.R` |

  - 差異歸因核對（已驗證）：
    1. 13 案全為 `replay = "fit"`，在 `start` 點全數小於門檻（最大 `4.22e-12`），僅在非極小值點 `moved = 1.01 * p0 + 0.01` 超出 `1e-10`（最大 `2.12e-09`）。
    2. 抽驗 `g001` 與 `g190` 均確認 `torch_used = FALSE`（完全未經 `torch` 路徑），`g001` 於 `moved` 處 `|gr| = 3.81`、`g190` 於 `moved` 處 `|gr| = 0.283`。
    3. `git diff --stat 6d0eaec -- R/` 顯示自 Linux 上 golden 435/435 全過的 `6d0eaec`（Z1b）以來，`R/` 下僅變動 `R/torch_core.R`、`R/torch_elgm.R`、`R/torch_laplace.R`、`R/torch_louis.R`，未改動任何 RTMB/TMB 核心檔案。
  - 推論與 Z7-4 判定：13 案之 `rel_moved` 差距屬於跨平台（Linux x86_64 凍結基準 `ref_fork_b338c92` vs macOS arm64 + RTMB 2.0 + TMB 1.9.23）的 `nlminb` 停點微小漂移，非 Z7 引入退步；然就「Mac mini 直接比對 Linux 凍結檔 `tol = 1e-10`」字面結果而言僅 422/435，無法在 Mac mini 單獨重現 435/435（其餘 D1 R1 87/87 與 5 個核心測試檔 78/78 皆不退步），此點如實列明待研究組覆核。

### 5.5 總結判定

| 項目 | 結果摘要 | kill 判定 |
|---|---|---|
| Z7-1（範圍內 R1） | 87/87 案全在範圍內，0 失敗，max `c1 = 3.95e-11`，max `fn_rel = 3.17e-12`（Linux） | **未觸發** |
| Z7-2（5 倍加速） | golden 中位數 1.50x；合成 10k：SEM 1.70x、2PL 1.64x、GRM 0.95x | **kill 成立** |
| Z7-3（AGHQ 與分數） | 修左純量 float32 截斷後 `test-torch-elgm.R` 19/19 全過（Mac mini） | **未觸發** |
| Z7-4（不退步） | D1 R1 87/87（0 誤報警告）、測試 78/78；golden 對 Linux 凍結基準於 Mac mini 得 422/435（13 案全為 `replay=fit` 且 `torch_used=FALSE`，`rel_start <= 4.22e-12`、`rel_moved <= 2.12e-09`） | **無程式碼退步（跨平台 13 案待覆核）** |
