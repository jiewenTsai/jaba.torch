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
