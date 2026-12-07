# 任務 Z1b：內層 active set、依模式估計批數、g040 規則改成和尺度有關（研究組 audit_Z1.md）

工程組，2026-12-08。§1 到 §3 在實作之前寫好並 commit；結果從 §5 起寫，預測不改。

## 0. 先更正 eng_Z1 §5

- **時間**：eng_Z1 §5 的 ML 與 fn+gr 時間是和其他工作（g040、golden、R1、測試）同時量的，彼此不能比較。研究組在核獨占下重量的結果才是基準：
  - N 10000：1 批 65.6 s，8 批 80.0 s；
  - N 50000：1 批 269.4 s，8 批 168.8 s。
- **記憶體**：8 KB/列是整個行程的峰值差，不是 torch 計算圖的大小。

## 1. 設計

### 1.1 內層只算還沒收斂的單位（`R/torch_laplace.R` 的 `inner_chunk()`）

- 現況：每一輪 Newton 都對整批重算 `chunk_fgh`（f、g、Hessian 區塊），回溯時的 `chunk_f` 也是整批。只要有一個單位還沒收斂，整批就得再跑一輪。
- 改法：
  - 每一輪判定 active 之後，如果 active 單位 ≤ 目前工作批的一半，而且工作批的單位數 > 32，就只對 active 單位建一個子批，之後幾輪都在子批上算。
    - 子批的建法和 `torch_chunks()` 的一批相同：抽出成 `torch_chunk_build(prep, lay, shared, units)`，維度分組也一起抽出。
    - 子批可以再縮小，每次至少減半，所以建子批的總成本有上界。
  - 已收斂的單位，b 不再動，φ 也沒變，所以它們的 f_u 和 Hessian 就是最後一次算到的值。logdet 在單位判成收斂的那一輪，用那一輪的 Hessian 算好存起來。
    - 有 logdet 算不出來，也就是 Cholesky 失敗時，照舊在最後回報「the inner Hessian is not positive definite」。
  - 每個單位的式子只含自己的資料列，列的順序也不變。推論：f_u、梯度和 Hessian 與整批計算到捨入誤差相同，大多會逐位相同。
- R 端：`apply(..., 1, max)` 與 `apply(is.finite(.), 1, all)` 改成逐欄 `pmax` 和 `rowSums`；Hessian 取子集改用 `index_select`。
- 不改：浮點底的判停規則（連兩輪才停）、tol、外層的計算圖（gr 仍然對整批建圖一次）。

### 1.2 依模式估計批數（`R/torch_core.R` 的 `torch_auto_chunks()`）

- 每一行的估計 = 列數 × 寬 W × 節點數 n_t × c。
  - W：類別型密度（`.d_*_cols`）取類別數，即 `...` 的引數個數 + 1，tppcm 取引數個數，可能估高；其他密度 W = 1。
  - n_t：純 Laplace 是 1；稠密 torch_louis 是 q（現在只支援一維單位；多維時要用 q^d，T1b 再改）。
  - c = 1200 B，依研究組的實測校準：SEM 1153、2PL 965、GRM（K = 5）6786 / 5 = 1357，單位是每列每寬。
- 稠密 torch_louis 另外加上 Louis 項：8 × (4k² + 3·k·n_t)，k 是 Laplace 元素數。
- 預算：`options(jaba.torch_chunk_bytes)` 有寫就照用。沒寫時取以下兩者的較小值，再乘 0.25，下限 2.5e8：
  - `/proc/meminfo` 的 MemAvailable；
  - `/proc/self/limits` 的 Max address space（ulimit -v）減掉目前的 VmSize。
- 讀不到 `/proc` 時（非 Linux）用 4e9。
- 註解改寫：c 是 torch 物件建好並做 fn + gr 時的峰值增量（研究組 z1_mem_rows.R 的量法），不是整個行程的峰值。

### 1.3 g040 規則和尺度有關（`R/casewise.R`）

- 舊規則：|nll_2q − nll| > 1。
- 新規則：|nll_2q − nll| > max(1, 1e-3 × n_unit)，n_unit 是求積單位數。也就是說，平均每個單位的求積誤差要超過 1e-3 才算失效。
  - 理由：適應性求積在 q 點時，正常的每單位誤差遠小於 1e-3。golden 一維的檢查裡，除了 g040 與 g168，|Δ| 都 ≤ 0.121。
  - N 5 萬、每單位 2e-5 的累加誤差約是 1，門檻是 50，不會誤殺。
  - g040 的 Δ 是 162.5，遠超過門檻。
- `torch_quad_recheck()` 的 2q 對 4q 差也用同一個門檻。
- 訊息：由這條規則觸發時，改印「the −logLik differs by 162.5 between 10 and 20 points (more than max(1, 1e-3 × units)); refitting with 20」，不再印「would move 0.0057 SEs」。
- FORK.md 寫明兩點：
  - recheck 對所有 torch 的 2q 重配都會跑，所以 torch 比 TMB 嚴格；
  - 2q 求不出值時 torch 報錯。
- 用 commit 後的程式碼重跑 g040 的 log。

### 1.4 g023 標成邊界案例

- 在 eng_D1 R1（TD37）那段，以及 z1b 的 R1 紀錄裡標明：c1 研究組量到 9.2e-11、工程組量到 4.0e-11，離門檻 1e-10 不到兩倍。

## 2. 量測條件

- 核 10 獨占：量時間時只開一個 R 行程，開跑前用 ps 確認核 10 上沒有別的 R 行程。
- 每次量測設定：OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1、ulimit -v 16 GB、torch 1 執行緒。
- 計時腳本：`lab/jaba_torch/z1b_mltime.R`，從研究組 z1_mltime.R 複製，只改輸出。
- 每個組合重複 2 次，取較小值。
- 改動前的基準（舊程式碼，commit 179d956）也在核 10 自己量一次：N 10000 與 N 50000，都是 1 批。

## 3. 預測與 kill 門檻（實作前寫定）

**Z1b-1 active set（時間照門檻判）**
- kill（任一成立就 kill）：
  - N 50000，自動批數（1 批）的 ML 時間 > 同一份新程式碼 8 批的 ML 時間；
  - N 10000，自動批數的 ML 時間 > 改動前 1 批時間的 1.10 倍（不能退步，留 10% 量測誤差）。
- 預測：
  - N 50000 自動批數約 110–150 s，比研究組的 8 批 169 s 快；
  - N 10000 約 40–55 s；
  - 8 批也會變快，但幅度比較小。
- 正確性：
  - 兩種批數的 nll 和改動前相差 ≤ 1e-8（相對），都要過閘門；kill：> 1e-8 或不過閘門。
  - golden 435/435，436 案的相對差和 y_golden_result.csv 逐案相同；kill：任何一案不同。
  - R1（TD37，內層 1e-12）：87/87。預測 g023 的 c1 仍然 ≤ 1e-10，但它是邊界案例。kill：任何一案 > 門檻。
  - 測試檔逐檔全過；kill：任何一個失敗。

**Z1b-2 批數估計**
- 量法：研究組 z1_mem_rows.R 的方法（TMB 建好後 gc，clear_refs，建 torch 物件，做 2 次 fn+gr，讀峰值增量）。在 SEM、2PL、GRM（K = 5），N 10000 上各量一次，和 `torch_auto_chunks()` 給的估計比。
- 預測：估計 / 實測的比值，SEM 1.04、2PL 1.24、GRM 0.88。
- kill：任何一個模式的比值不在 0.7 到 1.3 之間。
- 預算：在 ulimit -v 16 GB 下印出預算。預測 1 到 3 GB，視 VmSize 而定。N 50000 的 SEM 仍是 1 批。

**Z1b-3 g040**
- 預測：
  - g040 在 torch 上仍然報錯，訊息是新的那句（differs by …）；
  - g039 照常回數字，不觸發重配；
  - golden 不受影響（TMB 路徑沒動）。
- kill：
  - g040 回了數字，而且和 TMB 的 nll 差 > 1e-6；
  - g039 報錯。
- 報錯的原因（閘門或 4q）照實記錄。研究組的停點和工程組不同，可能是重配的停點不穩。這一項不 kill，但要寫明。

## 4. 實作（commit 1951ecf）

- **緊急項：tt() 一律複製**（協調者轉研究組 taskZ5 的發現）。
  - `R/torch_core.R` 的 `tt()`、`tl()` 加 `$clone()`。呼叫點都經過這兩個函數，所以只改這一處。
  - 新測試 `tests/testthat/test-torch-tensor-copy.R`：1×20、20×1、1×3 的暫存矩陣經過 tt()，在 GC 壓力下各跑 1500 次。
- `R/torch_laplace.R`：
  - `inner_chunk()` 改成 active set：活動單位 ≤ 工作批的一半，而且工作批 > 32 個單位時，用 `torch_chunk_build()` 另建子批；已收斂單位的 logdet 在它收斂的那一輪就存起來；
  - 加上 `row_max()`；`newton_dir_batch()` 改用 `index_select`，去掉 `apply`；
  - `stats$n_sub` 記建子批的次數。
- `R/torch_core.R`：
  - 抽出 `torch_chunk_build()`；
  - 新增 `torch_line_width()`、`torch_mem_budget()`、`torch_mem_estimate()`；`torch_auto_chunks()` 加上 k_dense。
- `R/torch_louis.R`：傳 k_dense = k。
- `R/casewise.R`：
  - 新增 `torch_quad_tol()`，門檻是 max(1, 1e-3 × 單位數)；
  - 由 nll 差觸發時印另一句訊息；
  - recheck 用同一個門檻，報錯的訊息也改寫。
- 文件：FORK.md（torch 比 TMB 嚴格的三點、批數會隨機器改變）；eng_D1 把 g023 標成邊界案例。

## 5. 結果（已驗證；log 都在 lab/jaba_torch/）

### 5.0 tt() 的 bug：影響和判斷

- 重現（z1b_tensor_nocopy.log），每種形狀跑 1500 次：

  | 形狀 | 舊的 tt() 壞掉次數 | 加 clone 後 |
  |---|---|---|
  | 1×20 | 7 | 0 |
  | 20×1 | 13 | 0 |
  | 1×3 | 0 | 0 |

  - 新測試在修好的 tt() 上通過（z1b_tensor_copy.log）。
- **哪些地方會碰到**（讀碼判斷）：會出事的只有傳一維是 1、而且不太小的矩陣。
  - 不會碰到的：
    - 資料：`data_tensor()` 先 `as.numeric()`；`[.jconst` 也走 data_tensor。
    - b、ψ、φ 都是向量。
    - torch_louis 的 `t(u_mat)` 是 [n_t, 單位數]，`log_c[u, , drop = FALSE]` 是 [單位數, n_t]，`solve(h, l_psi)` 回傳向量。正常使用時沒有一維是 1。所以稠密求積路徑（g039、g040、golden 的 louis 案例）推論不受影響。
  - **會碰到的只有 D1 的 `newton_dir_batch()`**：阻尼 `tt(tau * sc[todo, , drop = FALSE])` 和梯度 `tt(g_mat[todo, , drop = FALSE])`。
    - 單位是一維時（2PL、隨機截距），每一次都是 n×1；
    - 只剩一個單位要算時是 1×d。
    - 所以 Z1b 以前的 D1 結果都走過這條路。
- **為什麼 golden 與 R1 一直全過**（推論，理由如下）：
  - 壞掉的張量只會影響 Newton 方向的提議。
  - 下面這些都在別的張量或 R 向量上做：
    - 是否接受：下降方向檢查用 R 的 g_mat；回溯看真的 f_u；
    - 是否停：gmax 來自 tt(b) 的 autograd；
    - 回傳的 f、logdet、外層梯度：來自 tt(b) 與 autograd 的 Hessian。
  - 所以壞掉的方向只會被拒絕，或讓內層多跑幾輪，或在極端時讓內層失敗（fn 回 NaN）。它不會讓收斂點或回傳的數字錯掉。
  - golden 只比 TMB 的目標函數，不走 D1 的內層。R1 的 87 案在固定點比較收斂後的梯度，和這一點一致。
  - 我們沒有辦法回頭證明以前每一次都沒有壞掉。例如 eng_D1 以前看到的內層輪數、浮點底停止次數，可能有一部分是這個 bug 造成的。這些數字不拿來當證據。
  - 修好後 golden、R1、測試全部重跑（§5.1）。

### 5.1 不變的門檻：都過了

- **golden**（z1b_golden.log、z1b_golden_result.csv）：435 / 435。436 案的 rel_start、rel_moved、pass 和 y_golden_result.csv 逐案相同。
- **R1 TD37**（z1b_r1.log、z1b_r1.csv）：87 案、690 列，內層 1e-12 時兩條都 0 案不過；最大值是 g023 的 3.95e-11（**邊界案例**，研究組量到 9.2e-11）。所有案例都用 1 批。
- **測試**（z1b_tests.log）：13 個檔逐檔全過，含新加的 tensor-copy；test-torch-ml 跳過 1 項，和以前一樣。

### 5.2 Z1b-1 active set：kill 沒有觸發

- 量測條件：核 10 獨占，每個組合跑 2 次，取較小值。
- ML 時間（z1b_mltime_base.log、z1b_mltime_new.log）：

  | N | 改動前 1 批（179d956） | 新的自動批數（1 批） | 新的 8 批 |
  |---|---|---|---|
  | 10000 | 67.9 s | **35.1 s** | 64.6 s |
  | 50000 | 270.4 s | **94.8 s** | 125.3 s |

- kill 的兩條：
  - N 50000：94.8 ≤ 125.3，過；
  - N 10000：35.1 ≤ 67.9 × 1.1，過。
- 預測的 N 50000 是 110–150 s，實際更快；N 10000 預測 40–55 s，實際也更快。
- nll 和改動前相同：N 10000 逐位相同，N 50000 相對差 ≤ 6e-16。8 次都過閘門。
- Newton 輪數和改動前相同（1374 左右）。省下的是每一輪要算的量：fn 的時間 N 50000 從 215 s 降到 51 s。
- z1b_mltime_preclone.log 是加 clone 之前的同一組量測（N 50000 自動 97.5 s，8 批 154.3 s）。它被中斷了，只作參考。

### 5.3 Z1b-2 批數估計：事前的估計觸發 kill；改過的公式要另外驗證

- **事前的估計**（每列 1200 × W；z1b_mem_rows.log），估計除以實測：
  - SEM **1.34**，超出 1.3。原因是我漏算了 Laplace 變數的先驗行（2 萬列）。預測 1.04，錯了。
  - 2PL 1.17，過。
  - GRM K=5 0.72，過，但接近下限。
  - 另外量的 GRM K=7 是 **0.55**，也超出。
  - 原因：類別型每列的增量約和 K² 成正比，不是和 K 成正比。實測 K = 3、5、7 時每列約 3.2、8.4、15.4 KB。
- **事後修正**（commit 1951ecf，每列 max(1000, 330 W²)；z1b_mem_rows_k.log）：
  - SEM 1.15、2PL 1.00、GRM K=3 0.90、K=5 1.00、K=7 1.06；
  - K=4 是配係數時沒用到的資料，結果 1.27，在 ±30% 內，但接近上限。
  - 這個公式是用同一批資料配出來的。只有 K=4 一點算是樣本外，證據有限。
- 預算（ulimit -v 16 GB 下）約 3.5–3.7 GB，是 MemAvailable 與 address space 剩餘量較小者的 1/4。SEM N 50000 是 1 批。

### 5.4 Z1b-3 g040：kill 沒有觸發（z1b_g040.log，commit 後的程式碼）

- g040：torch 報錯。
  - 新訊息：「the −logLik differs by 162.5 between 10 and 20 … more than max(1, 1e-3 x 60 units) = 1」。
  - 這次的報錯原因是 4q 檢查：20 點重配到 nll −158.52，40 點是 202.83。
- **20 點重配的停點不穩**：
  - eng_Z1 那次停在 −197.03，閘門過了，4q 擋下；
  - 研究組那次是閘門擋下，ν = NA；
  - 這次停在 −158.52，4q 擋下。
  - 三次都報錯。推論：20 點的目標函數在 tau、sw → 0 附近有許多假眾數，停在哪裡取決於起點與求值順序。
- g039：照常回數字，nll 和 TMB 差 −9.2e-4，和 Z1 相同，不觸發重配。
- 限制：g040 只有 60 個單位，所以門檻是 1。尺度那一項（1e-3 × 單位數）在大 N 上沒有真實案例驗證過。
