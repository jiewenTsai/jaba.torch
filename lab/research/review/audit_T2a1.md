# 任務 N：審查工程組的搬家與 T2a-1（研究組，2026-12-07，TE13）

範圍：
- 工程組報告 `lab/jaba_torch/eng_T2a1.md`。
- commit 4c43c80 到 764ebe4。
- 程式 `R/torch_core.R`、`R/torch_louis.R`，以及它們在 `R/louis.R`、`R/bayes.R`、`R/api.R`、`R/latent.R` 的掛鉤。

做法：
- 實驗腳本、log、rds 都在 `lab/research/review/taskN/`。
- 只用核 6、7；沒有改 R/ 和 lab/jaba_torch/。

標記：
- 「已驗證」：實際跑過，或讀到原始碼、log。
- 「推論」：沒有跑、也沒有讀到原文的判斷。

## 0. 結論

1. **E1 屬於 (a)：外層停點不同，不是阻尼讓內層系統性偏移（已驗證）。**
   - 互換測試：同一個點在兩版的 fn 差 ≤ 6e-11（固定格點）、< 1e-11（重新放點）。
   - 分叉版 louis 那次是外層沒收斂好：convergence = 1，max|gr| 9.7e-4，decrement 1.2e-4，fn 比 a5f2cd6 的眾數差 7e-9。
   - **E1 應對 a5f2cd6 判，分叉版那份不能當參考。** 照這樣判，E1 通過（≤ 3.4e-8）。
   - 不必通知 jaba 有系統偏移。但 nu_tol 1e-3 太鬆、當不了比較基準，這一點要告訴 jaba（§1.5）。
2. **fork 卡死獨立重現成立（已驗證）。**
   - 父行程反傳過、子行程再反傳：執行緒數 1、4，以及 interop 1，都卡死。
   - 其他三種組合都正常。
   - TE07 確實被推翻。保護的位置正確。
3. **E4：1e-8 可以接受，但原因不是工程組猜的「反傳執行緒池累加順序」（已驗證＋推論）。**
   - 單一執行緒、同一個點時，fn 逐位相同；gr 跨行程差 ~1e-13。
   - 同一行程裡，同一點的 fn 會因暖啟動不同而差 9e-10。
   - 4e-11 是微小的 gr 差改變了外層路徑，再經內層暖啟動放大出來的。
   - 門檻要附條件：外層要收斂好；不然差可以到 1e-6（就是 E1 的情形）。
4. **E6：每個節點 3 次求解是 jaba 本來的設計（moment_centre iters = 2），torch 沒有多做（已驗證，讀碼）。**
   - 招牌菜 B 的成本要乘以 3。
5. **搬家抽查：原本寫「沒有發現違規」，後來更正為有一處違規（weights 會默默用 TMB，見 §7）。**
   - auto 不會選 torch；做不到的情形都報錯。
   - 有三個小問題，見 §5：
     - 沒有 Laplace 層時回 NULL，是唯一的「照原路走」；
     - threads 會改動全域設定，之後不還原；
     - laplace_is 要等找完眾數才報錯。
6. **E5 的分類正確。**
   - g189 是對角的 Laplace 層（25 校各一個 u），這是效能上的拒絕，不是能力上的。研究組原本預測 cdf，錯了。
   - g289 是純 Laplace 模式（D1）。
   - **這表示 cut／SAM 類的 SEM 模式現在完全進不了 torch，招牌菜 B 在 SEM 上要等 D1。**

---

## 1. E1 的歸因：(a) 外層路徑不同，還是 (b) 阻尼讓內層停點系統性偏移

（實驗進行中。）

## 2. fork 卡死的重現

**判定：重現成立（已驗證）。** 腳本是 `taskN/fork_repro.R` 和 `fork_run.sh`，log 是 `fork_repro.log`。

做法：
- 只用 R torch，不載 jaba。父行程依設定先做「什麼都不做」、forward（60 × 60 矩陣乘、requires_grad）或 backward。
- 再用 `parallel::mcparallel` 開一個子行程。子行程設 1 個執行緒，做 forward 或 `autograd_grad`。
- 整支放在 `timeout 40` 裡，taskset 6,7。exit 124 代表卡死。

| 父行程 | 子行程 | 父行程執行緒 | 結果 |
|---|---|---|---|
| 無 | grad | 1 | 正常 |
| fwd | grad | 1 | 正常 |
| grad | fwd | 1 | 正常 |
| grad | grad | 1 | **卡死（124）** |
| grad | grad | 4 | **卡死（124）** |
| grad | grad | 1，interop 1 | **卡死（124）** |

- 結論和工程組的 fork_autograd.log 相同：**觸發條件是父行程跑過反傳**，和 intra-op、interop 執行緒數都無關。TE07 當時只測了父行程 forward，所以沒抓到。
- 機制（推論）：
  - R torch 的 libtorch_cpu.so 裡有 PyTorch 的 fork 保護字串「Unable to handle autograd's threading in combination with fork-based multiprocessing」，以及 `track_bad_autograd_forks`（已驗證，strings）。
  - 也就是 autograd 引擎第一次反傳時會開自己的工作執行緒；fork 之後子行程裡只剩一個執行緒，鎖由不存在的執行緒持有。
  - PyTorch 在 Python 端會檢查並報錯，R torch 沒有接這個檢查，所以變成卡死。
- 保護的範圍（已驗證，讀碼）：
  - 會 fork 的地方：bayes.R:390、589，latent.R:122，louis.R:986。
  - 前三處都經過 `torch_cores()`。louis.R:986 是 laplace_is，torch 在 louis.R:967 就報錯，到不了這裡。
  - **沒有漏網。** 使用者自己在 torch 之後 mclapply 不在 jaba 的管轄範圍；可以在 `?jaba_elgm` 的 cores 說明加一句。

## 3. E4：torch 同設定重跑差 4e-11

**判定：1e-8 可以接受，但要附條件；原因和工程組猜的不同。**

腳本是 `taskN/e4_repro.R`，結果在 `e4_t1a/t1b/t4a/t4b.{log,rds}`。

做法：
- 用 TPPCM 200 × 6，chunks 2，建 torch 物件。
- 在同一串 6 個外層點上依序算 fn、gr。點 1 和點 5 相同（p），點 2 和點 6 相同（p + 0.02）。
- 執行緒 1 跑兩個行程，執行緒 4 跑兩個行程。

結果（已驗證）：
- **原語是決定性的。** 20 萬個數的 `sum`、400 × 500 的 `matmul` 各重複 200 次，執行緒 1 和 4 都只有一種結果。
- **fn 跨行程逐位相同**（1 對 1、4 對 4）。執行緒 1 對 4 的差 ≤ 2.3e-13。
- **gr 跨行程不逐位相同**，差 4e-14 到 1.6e-13，執行緒 1 也一樣。來源沒有查到（推論：反傳時的記憶體對齊或累加的配置；不是執行緒數）。
- **同一行程、同一個點，fn 會因暖啟動不同而改變。** 點 1 和點 5 差 9.3e-10，點 2 和點 6 差 3e-13。這是 inner_tol 1e-8 允許的範圍。

機制（推論，和工程組的推論部分相同）：
- gr 有 1e-13 的跨行程差，nlminb 的路徑因此在某一步變得不同。
- memo 的鍵要逐位相同才會命中，於是求解次數不同（3016 對 3015）。
- 不同的暖啟動讓 fn 在同一點差到 1e-9。
- 外層最後收斂到同一個眾數附近，log p(y) 只差 4e-11。

**E4 的 c2 對 c1 差 2.8e-9，比 c1b 對 c1 的 4e-11 大 70 倍**（推論）。c2 在 2 個核上跑，torch 預設的執行緒數可能跟著改變，執行緒 1 對 4 的 fn 差 2e-13 就是這種來源。數量級仍在 1e-8 之內。

對門檻的意見：
- 1e-8（絕對，log p(y) 與動差）比本設定實測的最大重跑差 2.8e-9 大 3.5 倍，可以接受。
- 但它只在**外層收斂好的時候**成立。E1 顯示，nlminb 早停（convergence = 1）時重跑差可以到 2e-6。
- 建議寫成：「兩次都通過 §1.4 的眾數品質閘門時，差 ≤ 1e-8」。不通過就不判可重現性，先判收斂。
- 工程組說「torch 引擎不保證逐位可重現，差在 1e-9 量級」。這句要改：fn 在單點是逐位可重現的；不可重現的是 gr（1e-13）以及它經過外層路徑放大的結果。
- RTMB 版 louis 在這點上有沒有同樣的放大，沒有測（它的 memo 和暖啟動相同，推論會有，只是 gr 若逐位相同就不會觸發）。

## 4. E6：約 2/3 的內層求解來自換中心——jaba 本來的設計還是 torch 多做

**判定：jaba 本來的設計，torch 沒有多做（已驗證，讀碼）。**

- jaba 的 `louis_recentred()`（R/louis.R:930 起，a5f2cd6 相同）在每個格點節點呼叫 `with_moments(x, f)`。
  - 它先跑 `moment_centre(p, iters = 2L)`（louis.R:804–820）。每一輪 `inner(p)` 解一次 ψ̂，再 `set_centre()`。
  - `set_centre()` 把 `memo$key <- NULL`（louis.R:779），所以下一輪和最後的 `f()` 都要重解。
  - 每個節點 3 次內層求解：舊中心一次、第一次換中心後一次、第二次換中心後算 fn 一次。
- torch 版的 `moment_centre()`、`with_moments()`、`set_centre()`（torch_louis.R:404–455）是同一個算法，同樣清 memo。
- 工程組說「要讓換中心之後的求解從上一個 ψ̂ 起步」，**兩版其實都已經這樣做**：
  - `set_centre()` 不清 `memo$psi`，下一次求解的第一個起點就是上一個 ψ̂（torch_louis.R:304；louis.R 的 `starts` 也先用 `predict_psi()` 再用 `memo$psi`）。
  - 所以重解平均只有 2.67 步。省不掉的是「每次求解至少一次 Hessian 與 Cholesky」，不是步數。
- 兩版的差別：
  - torch 版沒有 `predict_psi()`（隱函數外推的起點，louis.R:477–489）。新節點的第一次求解直接從上一個節點的 ψ̂ 出發。
  - 換中心的那兩次求解 dx = 0，外推沒有作用。所以這個差別只影響每個節點的第一次求解（推論）。
- **對招牌菜 B 的成本估計**（推論）：
  - B 的單位成本要用「每個（ψ₁ 抽樣 × 格點節點）3 次內層求解」估，不是 1 次。positioning.md §2.2 的估計要乘以 3。
  - 可以省的方向（給工程組評估，未驗證）：
    - (i) 第二次換中心若中心移動 < ε 就跳過（iters 自適應）。
    - (ii) B 的 ψ₁ 抽樣之間共用中心。

## 5. 搬家抽查

全部是讀碼（已驗證）。

| 項目 | 位置 | 結果 |
|---|---|---|
| auto 不選 torch | louis.R:893–899 | `engine == "torch"` 才進 `torch_dispatch`；auto 走原本的 louis/TMB 判斷。通過 |
| 明確指定時不退回 TMB | torch_louis.R:525–545 | `fail()` 用 `stop`；建物件的錯誤也包成 `fail`。通過 |
| 沒有適應性求積的模式 | torch_louis.R:550–557，api.R:62，jaba.R:731 | 報錯。通過 |
| laplace_is | louis.R:965–969 | 報錯。通過，但見下面第 3 點 |
| tmbstan | api.R:435–441 | 報錯。通過 |
| casewise | casewise.R:1404 | 報錯。通過 |
| fork 保護 | torch_core.R:26–33，bayes.R:388、587，latent.R:120 | 通過（§2） |
| `control$torch` 驗證 | torch_louis.R:506–520 | 只接受 chunks、threads 兩個名字，正整數；未命名的 list 報錯。通過 |
| 選項往下傳 | louis.R:35，casewise.R:1160 | 和 laplace_engine 同一規則（有給才換，沒給沿用模式上的）。通過 |
| fit 標記 | casewise.R:1359–1363 | 用物件的 backend 判斷，不是用 control。通過 |

三個小問題：
1. **沒有 Laplace 層時 `torch_dispatch` 回 NULL，照原路走**（torch_louis.R:527）。
   - 這是唯一一個指定 torch 卻沒有用 torch 的路徑。jaba 的 "louis" 在這裡報錯。
   - 工程組在註解裡說明了理由（沒有 Laplace 引擎可選，結果逐位相同），fit 的 `laplace_engine` 也回 NULL，不會謊報。
   - 可以接受，但要寫進說明文件，因為它和「指定就不退回」的字面規則不同。
2. **`threads` 會改全域設定，而且不還原**（torch_core.R:22–24）。
   - `torch_set_num_threads()` 之後，同一個 R 行程裡其他 torch 計算也受影響。
   - §3 顯示執行緒數會改變 fn 的最後幾位，所以同一行程先後跑兩個設定不同的模式，結果會依順序而定。
   - 建議用 `on.exit` 還原；或者在說明文件寫明「設定在整個行程有效」。
3. **laplace_is 在找完眾數之後才報錯**（E3：78.5 秒後）。
   - 可以在 `jaba_elgm` 一開始就檢查 `laplace_engine == "torch" && laplace_is > 0`，省掉找眾數的時間。這是使用體驗問題，不影響正確性。

## 6. E5 的 g189、g289 報錯分類

**判定：兩個分類都正確（已驗證，讀碼與 layerC rds 的錯誤訊息）。**

**g189**（test-l3-nested-moments.R 的三層模式）
- 模式：25 校的 u ~ laplace()，50 人的 theta ~ quadrature()，6 題 bernoulli-logit。
- 錯誤：「the Laplace layer is block-diagonal」。
- 核對：
  - u_j 只和自己學校學生的 theta 耦合。積掉 theta 之後，`eng_dense_block()`（engine_tmb.R:52–61）算出的耦合矩陣是對角的。
  - 非零比例 25 / 625 = 0.04，遠低於 0.5。
  - idx 長度 25 ≥ 10，所以判成區塊對角而報錯。分類正確。
- 兩點補充：
  - 這是**效能上的拒絕**（工程組 TD05：稠密版慢 6 倍以上），不是 torch 算不出來。說明文件應該這樣寫，免得使用者以為這種模式「torch 不支援」。
  - **研究組原本預測報錯原因是 cdf，這個預測錯了**，誠實承認。
    - registry 的 `torch_scan = "cdf"` 是按測試檔掃描的，同一個檔案裡別的模式用到 cdf，不是 g189 這個模式。g189 的密度只有 `.d_dbern_logit .d_dnorm`。
    - 區塊檢查在建物件之前就做，就算真有 cdf 也輪不到它報錯。

**g289**（HolzingerSwineford1939 的 cut，sandwich SE）
- 模式：eta1、eta2 是 Laplace 層，沒有 quadrature 層（registry 的 sr 欄是空的）。
- 錯誤來自 `torch_needs_quadrature()`：「needs an adaptive quadrature() layer」。
- 核對：純 Laplace 模式的 Laplace 層在 `jaba()` 建模時就交給 TMB，louis_dispatch 碰不到。分類正確（D1 的限制）。
- 兩點補充：
  - 錯誤訊息的開頭是 `jaba_ml:`，但使用者呼叫的是 `jaba(..., cut)`。建議把 caller 改成實際的入口。
  - **對路線圖的影響比 E5 寫的大。** 所有沒有 quadrature 層的 CFA／SEM（包括 cut 和 SAM 那一類）現在都進不了 torch。
    - 招牌菜 B（cut 的確定性混合）如果要在 SEM 的錯設情境（signature_M.md §3 的 DGP S）上用 torch，要等 D1 的建模掛鉤。
    - M3 協定已經把 S 情境的 torch 部分標成「要等」，這裡再確認一次。

## 7. 更正（2026-12-07，任務 S3 時發現）

**§5 漏掉一條，而且是違規。** 加權 ML 指定 torch 時，會默默用 TMB（已驗證，`taskN/weights_torch.R`、`.log`）。

- 原因：`ml_one()`（R/jaba.R:731–735）先處理 weights 和 blavaan 的兩步，return 之後才輪到 `torch_needs_quadrature()`。
- 實測用 c1 模式（Laplace 層是區塊對角）：
  - 不加權：正確報錯。
  - 加權：回了 nll 874，`laplace_engine` 是 NULL，`torch_state$used` 是 FALSE。
- 這違反「明確指定就不退回 TMB」的規則。§0 第 5 點「沒有發現違規」要改成：**有一處違規**。
- 修法和檢核的建議見 prep_D1.md §4.1 B 點。
