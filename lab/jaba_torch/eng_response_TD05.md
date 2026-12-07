# 工程組對研究組 T1 審查的回應（TD05，2026-12-07）

對象：`lab/research/review/research_T1.md`。每條標「接受」「反駁（附證據）」或「待驗證（附驗法）」。
「已驗證」= 實際跑過、看過 log；「讀碼」= 讀了原始碼，沒跑；「推論」= 兩者都沒有。
jaba 的行號指 `$JABA_SRC`（api-consolidate worktree）在 17:05 的檔案：HEAD 58f9b7d 加上未提交的改動。
這段時間 louis.R 一直在改（17:04 提交了逐元素阻尼，見文末），行號以函數名為準。

先講研究組的事前預測：第 1 名對了，而且 §0.1 的 floor_check 比我早一步找到臨界 σ ≈ 1e-4。這一點值得記下來。
第 2、3 名被 trace 推翻：正常求解平均 3.35 步，新 Hessian 一步就二次收斂。
另外研究組 §1.2 說「離眾數遠時 −B − C 可能不正定，newton_dir 有 ridge 處理，和 jaba 相同」，標成 OK。
這條在 2000 × 20 正是第二個失敗原因：ridge 的尺度用 max|H_ii|，SD 在下界時一般方向的步長被壓到 1e-8 倍（見 eng_report_T1_newton.md §3）。
「和 jaba 相同」不等於 OK。

本輪對原型的修改（jt_louis.R；改之前另存 `jt_louis.t1final.R`，就是 T1 報告的最終版；中間快照 `jt_louis.td05a.R`、`jt_louis.td09.R`）。行號是本輪最後的版本：

| 行 | 內容 | 對應條目 |
|---|---|---|
| 187 起 | newton_dir 的阻尼退路（補記 2） | TD09 |
| 261、319–324 | 浮點極限停止不寫暖啟動（補記 3） | TE06 |
| 85 | `options(jaba.louis_shared = TRUE)` 時 stop（jt_install 會退回 RTMB，或 strict 時報錯） | 2 |
| 236–237 | `options(jt.inner_tol)`，每次求解時讀，只給比較實驗用 | 1、4 |
| 379–381 | `options(jt.v_noJ = TRUE)`：照 jaba 的 v（不含 ∂ψJ），只給比較實驗用 | 1 |
| 492 | `is_corr` 改成會報錯的函數（原本是 NULL） | 2 |
| 511–520 | jt_install 補上 jaba louis_dispatch 的門：auto 時只在 ψ 的 Hessian 稠密、有 lse 磁帶或 bayes 時用 torch，否則交回 jaba（走 TMB） | 3 |

---

## 1. v 含不含 ∂ψJ —— 接受研究組的結論（原型較準），但修正「正好抵銷」的說法；建議 jaba 改

**讀碼**：
- jaba `louis.R:666-671`（gr()）：`v <- 0.5 * tr_full[psi_x]`、`s <- W v`、`g_x <- ev$g + 0.5 * tr_full - J_xψ s`，v 確實不含 ev$g[ψ]。
- 原型 `jt_louis.R` gr() 裡的 l_psi 是對 `J + ½ tr(W H)` 反傳，含 ∂ψJ。
- 兩者差 J_φψ H⁻¹ g。

**事前 kill**：用精確眾數的 gr 當真值（兩種寫法在 g = 0 時相同），把 ψ 擾動到 |g| ≈ 1e-8。
10 次擾動裡，原型寫法離真值的誤差中位數若不小於 jaba 寫法，研究組的主張就不成立。

**已驗證**（`probe_v.R`、`probe_v.log`、`probe_v.rds`；400 × 10，固定中心同 t1_check）：
- 真值：`jt.inner_tol = 1e-12`，ψ* 處 |g| = 2.3e-14（p̂）、4.6e-13（p̂ + 0.05）。兩種寫法在 ψ* 相差 8.7e-14、1.6e-13，確認一致。
- 擾動 ψ̃ = ψ* + H⁻¹e，|e|∞ = 1e-8，各 5 次：

| 點 | 原型寫法 \|gr − 真值\|∞ | jaba 寫法 | fn 誤差 |
|---|---|---|---|
| p̂ | 1.6e-9 到 3.9e-9 | 9.3e-9 到 2.0e-8 | 4e-10 到 8e-10 |
| p̂ + 0.05 | 9.7e-10 到 5.8e-9 | 1.0e-8 到 1.8e-8 | 4e-10 到 1.9e-9 |

- 10 次全部是原型較準，中位數約小 5 倍。研究組的主張成立。
- **但「正好抵銷」不對**：原型還剩 1e-9 到 6e-9 的誤差。
  - 原型只修掉 J 那一項的一階誤差。
  - ½ log det H(ψ̃) 那一項對 δψ 也是一階的：fn 本身就有 4e-10 到 2e-9 的一階誤差，不是研究組說的 g²/H ≈ 1e-16。
  - 它對 φ 的導數沒有修，要修得用 ∂ψ 的三階量。
- 附帶發現：RTMB 參考值 r_ref.csv 離真值 gr 2.6e-10、7.8e-11，fn 1.6e-11、6.4e-12。
  所以 T1 檢查量到的 gr 差 2.8e-10 和 2.6e-9，主要是「torch 內層停在 |g| ~ 1e-9 到 1e-8」造成的，不是 RTMB 的誤差。

**決定**：
- 原型不改，保留含 ∂ψJ 的寫法。
- 建議 jaba 在 `louis.R:666` 改成 `v <- 0.5 * tr_full[psi_x] + ev$g[psi_x]`。成本是零，gr 誤差約降 5 倍。我沒動 jaba。
- 兩邊寫法不同時，固定點比對本來就會差 1e-9 到 2e-8，這和第 4 條的門檻連動。

## 2. louis_shared 與 is_corr —— 接受，已修原型；「默默不做」要修正成「發一個誤導的 warning」

**讀碼**：
- `louis.R:220`：`options(jaba.louis_shared = TRUE)` 且單位一維時，jaba 用共用 2q 點。原型完全不看這個選項。接受。
- `louis.R:956`（louis_recentred()）：`is_corr` 包在 `tryCatch(..., error = function(e) NULL)`。
- `louis.R:992-995`（laplace_is_correction()）：任何一點回 NULL，就 `warning("... the importance-sampling correction of the Laplace layer failed at N of N points; no correction is applied")`，然後不修正。
- 所以不是完全默默。有 warning，但寫的是「IS 修正失敗」，使用者會以為是抽樣問題，不會想到後端不支援。實質後果和研究組說的一樣。

**已修（讀碼確認，沒跑 ELGM）**：
- `jt_louis.R:85`：選項開著就 stop。jt_install 會印 "using RTMB instead"（strict 時直接報錯），不再默默換格點。
- `jt_louis.R:492`：is_corr 改成報錯的函數。但錯誤仍會被 jaba 的 tryCatch 吃掉，訊息到不了使用者。

**要 jaba 做的（我沒動 jaba）**：在 `laplace_is_correction()` 的開頭檢查 `is.function(lo$is_corr)`，或讓後端宣告能力（例如 `lo$caps$laplace_is`），不支援就 stop 並說明原因。
分叉後這件事在 jaba.torch 的 R/ 裡就能做。

## 3. Laplace 層的稠密 k × k 與 C1 —— 反駁前提，接受結論的一部分，另找到一個真漏洞

**反駁「jaba 是區塊對角」（讀碼）**：
- jaba louis 的 Louis Hessian 也是稠密 k × k：
  - `louis.R:433` 是 `h <- -h_bd - crossprod(sqrt(ev$pi_v) * ev$dc) - o_h`；
  - `ev$dc` 是稠密的 (單位 × 節點) × x_L 矩陣（`louis.R:390`、`:398`）；
  - Newton 對整個 k × k 做 chol（newton_step()，`louis.R:457` 起）；
  - fn 取 `determinant(h_psi)`（`:591`），gr 取 `solve(h_psi)`（`:610`）。
- `louis_plan()` 的區塊是**錄磁帶與三階項**用的（`louis_max_block`），不是 H 的結構。
- 而且 jaba 的 auto 只在 ψ 的 Hessian **稠密**時才用 louis：
  - `louis.R:917-919`（louis_dispatch()）：`length(idx) < 20 || !eng_dense_block(...)` 就回 NULL，交給 TMB 的稀疏 Laplace；
  - `engine_tmb.R:52-60`：耦合比例 > 50% 才算稠密。
  - C1（每人一塊）的耦合比例約 1/N，jaba 根本不會用 louis。

**真漏洞（已驗證）**：
- 原型的 `jt_install()` 沒有這道門，C1 也會被搬進稠密的 torch 版。
- 已補上（`jt_louis.R:511-520`）：auto 時照 jaba 的條件，不過就交回 jaba，最後是 TMB。
- `c1_torch_auto_n200.log`：jt_install 開著、auto，結果走 TMB，nll 1163.67676077883，和 TMB 臂逐位相同。

**C1 實測**（`t1b_c1.R`，題組 Rasch：θ 每人一維求積，u[人, 題組] 放 laplace()，k = 2N，10 題，1 執行緒）：

| 臂 | N（k） | ML 時間 | VmHWM | nll | log |
|---|---|---|---|---|---|
| TMB（jaba auto） | 200（400） | 5.5 s | 0.74 GB | 1163.67676077883 | c1_tmb_n200.log |
| jaba louis 強制 | 200 | 拒絕：「the outer parameter b is read by more than one Laplace block」 | — | — | c1_louis_n200.log |
| torch 強制（稠密） | 200（400） | 34.0 s | 1.67 GB | 1163.67675812053 | c1_torch_n200.log |
| torch，auto（新門） | 200 | 6.2 s（走 TMB） | 0.74 GB | 1163.67676077883 | c1_torch_auto_n200.log |
| TMB | 1000（2000） | 18.4 s | 1.33 GB | 5985.584461138 | c1_tmb_n1000.log |
| torch 強制 | 1000（2000） | **12 分 48 秒未完成**，手動終止 | RSS 4.7 到 5.0 GB | — | c1_torch_n1000.log（結尾有註記） |

- jaba 的 RTMB louis 根本不收這個 C1（外層 b 被多個區塊讀到），所以「C1 在 jaba 是區塊對角、在 torch 會爆」的比較不存在。真正的對手是 TMB 的稀疏 Laplace。
- torch 稠密版對 TMB：N 200 慢 6.2 倍、記憶體 2.3 倍；N 1000 時 768 秒還沒跑完，TMB 只要 18.4 秒，慢 40 倍以上，記憶體 3.5 倍以上。研究組的 kill（慢 5 倍以上或記憶體高於對手）**成立**：稠密 torch 不該接 C1。
- 兩者 nll 差 2.7e-6（N 200）：TMB 對 u 做 Laplace、θ 用固定格點的展開，torch 是 louis 的適應求積，近似不同，不是錯。
- **T1b 的起點因此是設計問題，不是效能調校**：
  - C1 要嘛交給 TMB（現在的門已經這樣做）；
  - 要嘛 torch 做「每人一塊」的批次版：ψ 的 H 是區塊對角加上外層的低秩耦合，用批次 Cholesky（`linalg_cholesky` 的批次維度，R torch 是否支援沒驗證）。
  - 注意 louis 的 C 項（Var_π ∇ℓ）只在同一個求積單位內耦合 ψ。C1 時一個單位只讀自己那塊 ψ，C 也是區塊對角，所以批次版在數學上可行（推論）。

## 4. 門檻 —— 部分接受，部分反駁；新提案

**fn 1e-10 太嚴：反駁（對 louis），接受（對 TMB 型的 golden）。**
- louis 固定中心實測 fn 相對差 9.4e-16 到 4.7e-15（T1 報告 §5）。
- 擾動到 |g| = 1e-8 時，fn 的絕對誤差 2e-9，相對 4e-13（probe_v）。都離 1e-10 很遠，1e-10 對 louis 不嚴。
- 研究組舉的 7/427 是 TMB 內層起點不同造成的，是 RTMB 對 RTMB 的 golden，不是 louis。
- 提案：
  - louis 型（torch 對 RTMB louis）：fn 相對 ≤ 1e-10，維持。
  - TMB 型或 golden 移中心後：fn 相對 ≤ 1e-9。
  - 另外照研究組建議，比對點要包含「moment_centre 移中心之後」的點。這條接受。

**gr 1e-8「在測內層容忍度」：接受。**
- probe_v 證明：兩個都正確的實作，在 |g| = 1e-8 時 gr 會差到 2e-8（jaba 寫法對真值）。1e-8 會誤殺。
- 提案拆成兩層，事先寫進 design §6：
  - (a) **實作正確**：torch 用 `jt.inner_tol = 1e-12` 算 gr，對 RTMB 參考值，|Δgr|∞ ≤ 1e-8。
    - RTMB 參考值本身離真值 ≤ 2.6e-10（probe_v），所以這個門檻有 40 倍的餘裕，又不會被內層容忍度吃掉。
    - jaba 的 inner_tol 寫死 1e-8，不能從外面收緊；分叉後在 jaba.torch 的 R/ 裡開一個選項，兩邊就能都收緊。
  - (b) **預設容忍度下的一致性**：兩邊預設 1e-8，|Δgr|∞ ≤ 5e-8。依據是 probe_v 的最壞 2.0e-8，留 2.5 倍。
  - 研究組的三案裡，(a) 對應他們的「兩邊都收緊」；「把 RTMB 的 ψ̂ 傳給 torch」做不到（jaba 沒有開放 ψ̂ 注入）；「相對 max|gr|」不採用，因為 gr 在眾數附近趨近 0，相對門檻反而最嚴。
- 端到端門檻：接受研究組 §2.2 第 1、2 條。
  - |Δnll| < 1e-6、|Δpar| < 1e-3 SE、SE 相對差 < 1e-3、收斂碼相同。
  - 內層：torch 的 NaN 次數 ≤ RTMB 的；單次求解 > 50 步算失敗事件，ML 全程 0 次。
  - T1 現況（已驗證）：2000 × 20 |Δnll| 1.3e-10、|Δpar| 1.5e-7、SE 差 3.2e-8；最終版最長求解 15 步，0 次失敗事件。
  - 舊阻尼版有 1 次 200 步，會被這條抓到。這條有用。
- 速度門檻要寫清楚條件：接受。我補一條：torch 和 RTMB **同時起跑**、各占一核，取 3 次的比值中位數。
  機器負載在 4 到 10 之間時，RTMB 自己就變動 1.8 倍（60 到 108 s），不同時起跑的比值不可信。

## 5. T2 的預測

**fork 會卡住：接受，而且已驗證；但條件比研究組說的窄。**

**事前 kill**：父行程初始化 libtorch 並做過運算後，mclapply(mc.cores = 2) 的 4 個子工作 60 秒內全部完成，推論就不成立。

**已驗證**（`fork_probe.R`；`fork_probe.log`、`fork_probe2.log`；taskset 9-11，ulimit -v 16000000）：

| 父行程 torch 執行緒 | 子行程 | 結果 |
|---|---|---|
| 1 | 沿用 | 0.35 s 完成（2/2 次） |
| 1 | 設成 4 | 0.33 s 完成 |
| 4 | 沿用 | **卡住，60 s 逾時（4/4 次）** |
| 2 | 沿用 | **卡住（1/1）** |
| 4 | 子行程先 `torch_set_num_threads(1)` | 0.80 s 完成 |

- 結論：父行程的 intra-op 執行緒池 > 1 並且用過，fork 後的子行程一做運算就卡住。這是 OpenMP 或執行緒池的鎖在 fork 時被複製的典型症狀（機制是推論）。
- R torch 的預設執行緒數是核數，使用者沒設就是 > 1。所以 `jaba_aghq(cores = 2)`、`laplace_is_correction(cores > 1)`、`cut_bayes` 的 mclapply 在 torch 後端下預設會卡死，不會報錯。
- 另一個發現：子行程的 torch 亂數狀態是複製的，4 個子工作的 randn 結果相同（gsum 一樣）。現在 jaba 的抽樣用 R 的 RNG，沒有影響；以後若在 torch 裡抽樣就要注意。
- 修法（待驗證）：
  - torch 後端在 mclapply 之前把父行程設成 1 執行緒；或在每個工作開頭 `torch_set_num_threads(1)`，表中最後一列顯示這樣可行。
  - 這要動 bayes.R、louis.R 的 mclapply 呼叫點，分叉後在 jaba.torch 的 R/ 裡做。
  - PSOCK 叢集也行，但每個工作者要重建 torch 物件，成本高。

**格點批次的效益依資料大小反轉：待驗證。**
- 我同意方向。理由有兩個：
  - 400 × 10 的時間主要是每運算開銷，prof_parts 量到 grad_psi 0.018 s，而 TPPCM 的運算數固定；
  - 2000 × 20 時，E53 的分批從 1 到 8 批只差 15%，表示已經卡在頻寬。
- 但研究組的「400 × 10 快 3 到 8 倍」我不買帳：每個格點的 Newton 步數不同（0 到 15 步，T1 trace），批次要等最慢的點，遮罩後白算的比例可能吃掉一半。
- 驗法：先不改 bayes.R，做一個離線原型。
  - 取 aghq 在 TPPCM 400 × 10 的 27 個格點（k = 3、d = 3），分兩種跑：逐點跑 fn，以及在 shared$u_t 加批次維度、ψ 堆成 [B, k]、遮罩 Newton。
  - 量總時間與每點步數分布；2000 × 20 也同樣做。
- 事先 kill：
  - 400 × 10 批次對逐點快不到 2 倍，「小資料批次有利」就不成立；
  - 2000 × 20 快超過 2 倍，「大資料反轉」就不成立。
- 比較對象照研究組的建議，取逐點 torch 和 RTMB 4 工作者中較快者。

---

## 還沒做或沒驗的

- 第 2 條的修改只讀碼確認，沒有實際跑 `jaba_elgm(control = list(laplace_is = M))` 看 warning。
- 第 3 條的 C1 只跑了一個模式、一個種子、兩個大小。
- 第 4 條的門檻 (a) 要 jaba 那邊開放內層容忍度才能兩邊都收緊；現在只能收緊 torch。
- 第 5 條的批次實驗沒做（是 T2 的工作）。

## 檔案

- 新腳本：`probe_v.R`、`fork_probe.R`、`t1b_c1.R`
- log 與 rds：
  - `probe_v.log`、`probe_v.rds`；`probe_v_tolbug.log`（第一次跑時 jt.inner_tol 在建物件時讀，沒生效，作廢；保留供核對）
  - `fork_probe.log`、`fork_probe2.log`
  - `c1_tmb_n200.*`、`c1_louis_n200.*`、`c1_torch_n200.*`、`c1_torch_auto_n200.*`、`c1_tmb_n1000.*`、`c1_torch_n1000.*`
- 程式快照：`jt_louis.t1final.R`（本輪修改前）

## 補記：jaba 已採用逐元素阻尼（讀碼，17:05）

jaba 在 17:04 提交 58f9b7d「louis: per-element Marquardt damping in the inner Newton」，採用 T1 報告的建議。
提交訊息說 RTMB 版確實有同樣的問題：TPPCM 2000 × 20、sigma_b = 1e-8，原本 200 步、289 秒後回 NaN，改後 13 步、12 秒，
fn 50124.7424904501，和原型相同。T1 報告「RTMB 版應該也有（推論）」因此有了 jaba 那邊的證實。

未提交的改動又加了一層：逐元素的阻尼 12 次都不夠時（對角小、非對角大、H 不正定），退回共同尺度 max|H_ii| 再試一輪。
原型還沒有這一層，下一次動 jt_louis.R 時照搬，兩邊才一致。

## 補記 2：TD09 阻尼退路（已驗證）

- `jt_louis.R` 的 newton_dir（187 行起）照 jaba 58f9b7d 之後的 newton_step() 加上退路：先用逐元素尺度試 12 次，失敗再用共同尺度 max|H_ii| 試一輪。
  回傳值多一個 `scale`，記錄用的是哪一種。
- 只給比較用的 `options(jt.ridge = )`：
  - `"max"`：舊行為，只用共同尺度；
  - `"diag_only"`：不要退路；
  - `"max_abs"`：研究組 TE06 的變體，阻尼 τI，從 1e-8 起最多 40 次。
- 能觸發退路的測試（`test_ridge_fallback.R` / `.log`）5 條全過。H1 = [[1e6, 1e6], [1e6, 1]]，特徵值 1.6e6、−6.2e5：
  - diag_only 給不出步；
  - 預設版由退路給出步（scale = "max"，τ = 1）；
  - 結果和只用 max 的步相同；
  - SD 在下界型的 H2 用逐元素一次成功，不走退路；
  - 正定時是純 Newton。
- 固定中心重跑（`check_small_c4_td09.log`、`check_big_c8_td09.log`）：
  - fn 和前一版逐位相同（4827.7851256274425、46500.538722218145 等）；
  - 步數、Hessian 數相同（66 / 33、73 / 36）；
  - gr 差 ≤ 3.6e-15，是浮點順序的雜訊。

## 補記 3：回應研究組 TE06（`lab/research/review/audit_T1a.md`）

**Bug：浮點極限停止的 ψ 寫進暖啟動 —— 接受，已修（已驗證）。**
- 修法（`jt_louis.R` 的 inner()）：停止時回傳 `floor = TRUE`；這種解不寫進 memo$psi 與 memo$h_ok。
  `options(jt.memo_floor = TRUE)` 回到舊行為，供 A/B 比較。
- A/B：`dbg_memo.R`。2000 × 20，照 ml_big_torch_diag 的前 24 個外層點依序呼叫 fn，用同一個物件、建物件時的中心（不是 ML 裡的中心，所以步數和 ML 不完全相同）。

| 版本 | 總步數 | Hessian | 浮點極限停止 | 第 18 點（停止之後那一點） | 第 13 點 | log |
|---|---|---|---|---|---|---|
| 舊（寫 memo） | 159 | 109 | 3 | 19 步、16 次 Hessian | 26 步、20 次 | dbg_memo_memo_old.log |
| 修好 | 116 | 68 | 3 | **6 步、3 次** | 8 步、2 次 | dbg_memo_memo_fix.log |

- 研究組在 ML 裡看到的是 5 → 14 步，這裡的重播是 6 → 19 步，方向和量級一致。前 24 點總步數少 27%，Hessian 少 38%。
- fn 值不變：同一點的 fn 逐位相同，浮點極限點 50124.7424904501。
- 修好的版本正在重跑整個 2000 × 20 ML（ml_big_torch_td10，見補記 4）。

**(a) 病因是阻尼下限 1e-8 × max|H_ii|，不是純量對逐元素 —— 接受。**
- 措辭改為「最小阻尼 1e-8 × max|H_ii| 在 SD 到下界時等於 1e8」。
- 但在真實的 2000 × 20 邊界點上，max_abs 和逐元素差不多：`dbg_memo_maxabs_fix.log` 第 17 點 19 步，逐元素 18 步，fn 逐位相同。
  研究組玩具情境 A 的 14 對 25 步，在這個點沒有重現。

**(b) 情境 E 的反例（硬方向凸、軟方向非凸時，逐元素慢最多 3.2 倍）—— 接受為存在性證據，IRT 裡會不會發生待驗證。**
- 研究組沒有說會失敗，只是慢。我同意他們的建議：預設和 jaba 一致（逐元素加 max 退路）。
- 回歸測試要加 E 型案例，記步數與 grad 次數。
- 驗法：2PL 斜率接近 0 的資料（例如 a ~ U(0, 0.2) 的 5 題，混在 a ≈ 1.5 的 15 題裡），用 diag、max、max_abs 三種阻尼跑整個 ML，比總步數與總 grad 次數。
  事先 kill：diag 的總 grad 次數不超過 max 的 1.2 倍，就說 E 型在這類 IRT 不重要。

**(c) 只看 ML 主體，記憶體是 8.05 對 4.92 GB（61%）—— 數字對（已驗證，mon_big.log、mon_big_diag.log）。**
- RTMB：16:24:59 到 8.05 GB，一直維持到 16:42:59，之後升到 11.73 GB。
- torch 舊阻尼版：16:25:29 到 4.92 GB，維持到 16:31:59，之後升到 5.50 GB。
- 最終版（diag）：16:41:36 到 4.75 GB，維持到 16:47:36，之後升到 5.39 GB。主體比值 4.75 / 8.05 = **59%**。
- 「後段的上升是 2q 檢查」是我從時間點推的（兩邊都在 ML 結束前 3 到 6 分鐘上升），沒有在程式裡打點驗證。

**計時（TD10）—— 接受。**
- 研究組指出核 8 和 9 是同一實體核，這點我之前不知道。T1 報告的 2000 × 20 比值要重測。
- 現在 torch 綁核 8、RTMB 綁核 10，同時起跑（17:16:22），9 和 11 我不放行程。
- 但核 11 上有一個不是我的 R 行程（e2e_a1b.R，另一個 Claude 工作，affinity 0–11），我管不到。mon_big_td10.log 每 30 秒記一次 9、11 上跑了什麼。

## 補記 4：2000 × 20 整個 ML 重測（TD10 核分配，已驗證）

條件：torch 綁核 8，RTMB 綁核 10，17:16:22 同時起跑，1 執行緒，8 批。torch 用本輪最後的 jt_louis.R（逐元素阻尼加退路、浮點極限不寫暖啟動）。

| 臂 | ML 時間 | summary | 牆鐘（含建模） | 主體峰值 | 整體 VmHWM | nll | log |
|---|---|---|---|---|---|---|---|
| torch | **322.0 s** | 19.6 s | 5:45.7 | 4.94 GB | 5.25 GB | 46481.1976062253 | ml_big_torch_td10.log |
| RTMB | **1135.5 s** | 39.8 s | 19:41.3 | 8.00 GB | 11.83 GB | 46481.1976062252 | ml_big_rtmb_td10.log |

- torch 與 RTMB：nll 差 1.0e-10，參數差 1.7e-7，SE 差 3.7e-8。
- torch 內層：154 次求解、560 步、389 次 Hessian、5 次浮點極限停止，平均 3.64 步，最長 15 步，0 次 > 50 步（`ana_trace_big_td10.log`）。
  浮點極限之後那一次求解（第 18 次）是 5 步，前一版是 14 步，memo 的修正在 ML 裡也看得到。
- **公平性有問題，要說清楚**：RTMB 在核 10 跑的整段時間，兄弟核 11 被另一個對話的 anvl 工作占著（e2e_a1b.R，工作目錄 ~/.claude/jobs/0338e0c6/tmp/anvl2/a1，pid 3222926，CPU 98.7%，affinity 0–11，17:08 起）；核 9 在 torch 跑的期間沒有 R。
  所以 RTMB 全程被超執行緒拖慢，torch 沒有。
  - 未校正比值 322.0 / 1135.5 = 0.28。
  - 用研究組的 1.80 倍全額校正 RTMB（約 631 s），比值是 0.51。
  - 真值在 0.28 到 0.51 之間。不管哪一端，「torch 比 RTMB 快」都成立。要一個乾淨的數字，得等核 11 空出來再重測。
- 記憶體主體比值 4.94 / 8.00 = 62%，整體比值 5.25 / 11.83 = 44%，和前一輪一致。
- TD11 之後：速度只當 kill 門檻，這次重測就是收尾。之後不再為了比速度另外跑實驗。
