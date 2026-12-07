# 任務 Z1：g040 的求積退化解、批數自動化（T1b 之前；研究組 prep_T1b.md，使用者 TD38）

工程組，2026-12-08。§1 到 §3 在實作之前寫好並 commit；結果從 §5 起寫，預測不改。

## 1. g040：TMB 那邊是哪段程式在判斷（讀碼，已驗證）

- 位置：`R/casewise.R` 的 `adaptive_ml()`，求積點數檢查（`check_q`）那一段，約 1300 到 1350 行。
- 條件：
  - 每單位一維、而且 (2q)^d × 單位數 ≤ 4e6 時，在估計值上建 2q 點的物件；
  - 用 `shift_se()`（2q 物件的梯度配上 q 點的外層 Hessian 算 Newton decrement）判斷估計值會移動幾個聯合 SE；
  - `big <- if (is.finite(se_2q)) se_2q > 0.1 else |nll_2q − nll| > 0.01`；
  - big 時印「would move … refitting with 2q」，用 2q 點重配（`adaptive_ml(model_2q, check_q = FALSE)`），回傳重配的結果。
  - 二維以上只比 q/2，差大時只提醒，不重配。
- **g040 在 TMB 上為什麼會觸發（研究組 t1b_g040.log）**
  - TMB 停在 sw ≈ 0 的點，外層 Hessian 不正定，shift_se 是 NA。
  - 所以改用 −logLik 的差判斷：196.87 對 203.09，差 6.2 > 0.01，觸發重配。
- **torch 為什麼沒有觸發**
  - 兩個引擎走的是同一段程式。
  - torch 停在另一個點：nll 40.56，tau 0.0028、sw 1e-4。那一點的 Hessian 正定，shift_se = 5.7e-3 ≤ 0.1，所以判成不用重配。
  - 但 2q 點的 −logLik 是 203.09，差 162.5。
  - 推論：q 點的求積在變異數接近 0 時失效。估計值落在求積誤差造成的假眾數上；那裡的梯度差小，但目標函數本身差很多。shift_se 假設兩個點數的目標函數「差幾乎是常數」，這個假設在這裡不成立。

## 2. 設計

**2.1 g040（只改 torch 路徑；TMB 的判斷不動，golden 不受影響）**
- 在上述的一維分支裡，Laplace 層是 torch 時，判斷加一條：除了 shift_se > 0.1，**|nll_2q − nll| > 1** 也觸發 2q 重配。
  - 門檻 1：一個 log-lik 單位的求積誤差已經大到不能當成常數差。
  - 這條不影響 TMB。
- torch 的 2q 重配完成後，在重配的估計值上再比一次 q 和 2q 的 −logLik：
  - 差 > 1，或重配結果不過眾數閘門時，**報錯、不回數字**，訊息寫明是求積失效（變異數接近 0），並建議用 laplace_engine = "tmb"。
  - 重配失敗（出錯）時一樣報錯。TMB 那邊是退回 q 點的結果，torch 不這樣做。
- 二維以上照舊，只提醒。這一點記成限制。
- 為什麼不讓 torch 直接比照 TMB「Hessian 不正定才看 −logLik」：
  - torch 落在 Hessian 正定的假眾數上，照搬 TMB 的條件抓不到；
  - 改 TMB 的條件又會改到 golden 和 jaba 的行為。

**2.2 批數自動化**
- `torch_control()`：沒寫 chunks 時記成 NULL，表示自動；使用者明寫的值照用。
- 自動批數在建物件時決定（`torch_chunks()` 收到 NULL）：
  - 估計一次完整求值的計算圖大小：est = Σ 行的列數 × n_t × 每列每節點的位元組數 w。
    - n_t：求積節點數（torch_louis）；純 Laplace 是 1。
    - w 由 §3 R-mem 的量測校準，寫成常數，並在註解寫明出處。
  - n_chunk = max(1, ceiling(est / B))。B 是每批的預算，`options(jaba.torch_chunk_bytes)`，預設值在量完記憶體後定。
  - 原則：合成 SEM 在 N 50000 時，torch 的峰值記憶體 ≤ TMB 的 1.5 倍。
- print 照舊顯示實際的批數。
- `?jaba_ml` 的 control 說明改成「預設依記憶體估計自動決定」。

## 3. 預測與 kill 門檻（實作前寫定）

**Z1-a g040**
- 預測：torch 在 g040 報錯，訊息說求積失效。
  - 推論的理由：TMB 自己的 20 點結果也不是好的眾數（conv 1，max|g| 4.2e3），torch 的 2q 重配很可能也過不了閘門。
- 可接受的另一種結果：torch 回數字，而且 nll 和 TMB 差 ≤ 1e-6。
- kill：torch 回了數字，而 nll 和 TMB 差 > 1e-6。

**Z1-b 沒有誤傷**
- 預測：golden 的 torch 求積案例裡，除了 g040，沒有其他案例因為新條件而報錯或重配。
- 驗法：研究組 inv.csv 裡的稠密 torch 案例（g039），以及 test-torch-* 全部測試。
- kill：任何原本兩邊一致（nll 差 ≤ 1e-6）的案例變成報錯。

**Z1-c 自動批數之後的正確性**
- golden ref=fork：435 / 435 通過，436 案的相對差和 y_golden_result.csv 逐案相同（TMB 不受影響）。kill：任何一案不同。
- R1（TD37 門檻，內層 1e-12）：87 案全部通過。kill：任何一案不過。
- TPPCM 固定中心的 fn（eng_D1 §3 第 191 行原本要求逐位相同）：
  - 批數改了，加總順序就變了，預測不再逐位相同，相對差 ≤ 1e-12；
  - kill：> 1e-10。
- 12 個測試檔逐檔全過。kill：任何一個失敗。

**Z1-d 記憶體（照門檻判；合成 SEM，R6 的模式）**
- 量測：
  - TMB：N 10000（R6 已有 0.87 GB）與 50000；
  - torch chunks = 1：N 10000 與 50000；
  - 自動批數：N 10000 與 50000。
- 預測：chunks = 1 時 N 10000 ≤ 1.5 倍；N 50000 可能超過 1.5 倍（一次建整個計算圖）。自動批數在兩個 N 都 ≤ 1.5 倍。
- kill：自動批數在任一個 N 超過 TMB 的 1.5 倍。

**Z1-e 時間（TD38：只記錄，不判）**
- golden 87 案在自動批數下的 fn + gr 比值中位數。預測接近研究組的 chunks = 1，即 15 左右。
- 合成 SEM N 50000 的比值也一起記下。

## 4. 實作（commit 見 git log）

- `R/casewise.R`：
  - `adaptive_ml()` 的一維 check_q 分支在 torch 時多兩條規則：|nll_2q − nll| > 1 也重配；2q 無法求值時報錯。
  - 重配出錯時報錯，不退回 q 點。
  - 新增 `torch_quad_recheck()`：重配後若過不了眾數閘門，或 2q 與 4q 的 −logLik 差 > 1，就報錯。
  - TMB 的判斷沒有改。
- `R/torch_core.R`：
  - 新增 `torch_auto_chunks()`，每列每節點 8 KB，預算預設 4e9，可用 `options(jaba.torch_chunk_bytes)` 改；
  - `torch_chunks(..., n_t)` 收到 NULL 時自動決定批數。
- `R/torch_louis.R`：`torch_control()` 沒寫 chunks 時是 NULL；稠密路徑傳 n_t = q。
- `R/torch_laplace.R`：預設 n_chunk = NULL。
- `R/jaba.R`：更新文件。
- `tests/testthat/test-torch-dispatch.R`：加自動批數的測試。
- 實驗腳本：
  - `lab/jaba_torch/z1_g040.R`：研究組 t1b_g040.R 的重播，可帶案號；
  - `d1_r6.R`：多一個批數引數；
  - `z1_r1_fngr.R`：R1 加上 fn+gr 計時。

## 5. 結果（已驗證，數字見各 log）

**Z1-a g040**（z1_g040.log）：預測對了，torch 報錯。
- TMB 在 20 點的結果：nll 203.5114，閘門 FALSE。
- torch 的經過：
  1. 在 10 點時 nll 40.56，2q 的 nll 203.09，新規則觸發重配；
  2. 20 點重配到 nll −197.03，4q 是 203.08；
  3. recheck 報錯，不回數字。
- 這是第二個假眾數：20 點時 sw 是 0，tau 1e-5。
- kill 沒有觸發。

**Z1-b g039**（z1_g039.log）：沒有誤傷。
- torch 回了數字，沒有觸發重配。
- nll 和 TMB 差 −9.2e-4。這個差是求積本身造成的，不是這次修改造成的；推論，沒有拿改動前的數字對照。

**Z1-c 正確性**
- golden（z1_golden.log；result_rtmb_reffork_20261208_002904.csv）：
  - 435 / 435 通過；
  - 436 案的 rel_start、rel_moved 和 y_golden_result.csv 逐案相同；只有時間欄不同。
- R1 TD37（z1_r1_fngr.log/.csv）：
  - 87 案、690 列；
  - 內層 1e-12 時兩條都 0 案不過，最大值都是 3.95e-11（g023）；
  - 內層 1e-8 的數字和 Y2 相同。
  - 自動批數在所有案例都是 1 批。
- 12 個測試檔都通過。test-torch-ml 跳過 1 項，這和以前一樣。
- 修正：TPPCM 固定中心那條不用另外驗。test-torch-louis-fixed 已經明寫 chunks 4 與 1，兩者比較照舊通過。

**Z1-d 記憶體**（z1_mem.log；合成 SEM 每人 2 維，6 題；核 10）

| N | TMB | torch 1 批 | torch 自動 | torch 8 批 |
|---|---|---|---|---|
| 10000 | 0.87 GB（R6 舊量測） | 1.027（1.18 倍） | 1.039（1.19 倍，1 批） | — |
| 50000 | 2.163 | 2.204（1.02 倍） | 2.300（1.06 倍，1 批） | 2.138 |

- 所有情況都 ≤ 1.5 倍，kill 沒有觸發。
- 預測錯的地方：我原本以為 N 50000 一批時會超過 1.5 倍。實際上峰值發生在建 TMB 物件時，不在 torch 的計算圖。
- N 10000 的 TMB 數字沿用 R6，沒有重量。
- 自動批數要到 Σ 列數 × 節點數超過大約 50 萬時才會分批。

**Z1-e 時間**（只記錄）
- golden 87 案在 φ₀ 的 fn+gr 比值，torch 比 TMB：
  - 中位數 6.0，範圍 0.6 到 60；
  - 預測是 15 左右，量起來更快；
  - 量法和研究組不同（每案取 5 次的中位數），不能直接比。
- 合成 SEM N 50000，fn+gr：
  - 自動批數 0.53 s，TMB 0.51 s；
  - 8 批 1.55 s。
- ML 時間仍然是 TMB 的 6 倍（395 s 對 67 s），見 d1_r6。

**限制**
- 兩維以上的求積只比較 q/2 並提醒，不會重配也不會報錯，和 TMB 一樣。
- 8 KB/列·節點只在一種 SEM 上校準。
