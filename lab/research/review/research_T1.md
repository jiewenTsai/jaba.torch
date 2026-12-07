# 研究組報告：T1 審查（jaba.torch）

研究組，2026-12-07。工程組的 `dbg_inner.R` 結果出來之前寫。

行號指 jaba worktree 目前的檔案（api-consolidate，有未提交的改動，不一定等於 a5f2cd6）。

主張分兩種：**已驗證**（實際跑過，或讀到原文、原始碼）、**推論**（沒跑、沒讀到原文）。

## 0. 事前預測（凍結於 2026-12-07 16:10，寫完不改）

依據：只讀了 `lab/jaba_torch/jt_louis.R`、`jt_core.R`、`dbg_inner.R`、`t1_ml.R`，以及 jaba 的 `R/louis.R`（inner、inner_newton、predict_psi）、`R/jaba.R:430-463`（外層邊界）。**沒有**讀 `ml_small_torch.log`、`ml_small_torch.rds`，也沒看任何 trace。

背景事實（已驗證，讀原始碼）：
- `tppcm_random` 的 `sigma_a`、`sigma_b` 是 half_normal，原型只接受 identity 變換，所以外層直接用 σ，下界是 1e-8（`jaba.R:445`）。
- jaba 的 `inner_newton` 有三樣原型沒有的東西：
  - (a) 浮點極限停止規則（`louis.R:518-533`，Boyd 減量，連續兩次就算收斂）。註解寫明這是修 E39：σ 被外層試到 1e-8 時 |g| 卡在 0.5，「原本跑滿 200 步、每步重算 Hessian 才失敗：一個點 20 秒」。
  - (b) 隱函數一階外推當起點 `predict_psi`（`louis.R:461-475`）。
  - (c) 線搜尋失敗時遞增 Levenberg 阻尼（`louis.R:548-556`），不換起點重來。
- 原型 `jt_louis.R:193-236` 三樣都沒有。另外 `inner()`（`jt_louis.R:245-249`）在 Newton 失敗時，會從 `psi_build`、再從 0 **各重跑一次完整的 Newton**，每次最多 200 步。所以一個壞點最多 600 步。jaba 只挑第一個函數值有限的起點，跑一次。
- fn 和 RTMB 在固定中心差 1e-15，log det 也一致，所以原型的 Louis Hessian 在眾數是對的。Hessian 算錯不太可能是主因。

### 排名

**第 1 名（主因）：外層試到 σ 下界或其附近時，內層卡在浮點極限，原型沒有停止規則。**
- 機制：每個壞點跑滿 200 步，然後換兩個起點各再跑 200 步，回傳 NaN；nlminb 退回後再試。
- 壞點上幾乎每一步都是「慢」（|g| 沒降到十分之一），所以每步重算 Hessian。這和 2630 次 Hessian 對 2755 步（95%）一致。正常的二次收斂只有第一步算 Hessian，比例不會這麼高。
- 估計：4 個左右的壞點（每個約 600 步）就有約 2400 步，其餘約 106 次求解各 3 到 4 步。
- **trace 會看到**：`itrace` 的 steps 是雙峰。少數幾列（預測 2 到 8 列）steps 在 200、400 或 600（tries = 2 或 3，ok = 0），那幾列的 `sigma_a` 或 `sigma_b` 在 1e-6 以下（多半正好 1e-8）。其他列 steps ≤ 6。壞點的 gtrace 停在 1e-3 到 1 之間不降、上下抖，J 的變化在 1e-12 量級。
- **kill**：以下任一成立，第 1 名就被推翻。
  - steps ≥ 150 的求解少於 2 次，或這些求解的步數合計不到總步數 2755 的 50%。
  - 那些長求解的 σ 都大於 1e-4。

**第 2 名：沒有 `predict_psi` 外推，每次新外層點的起點差一截。**
- 這是均勻的額外成本，不是雙峰。jaba 註解說外推讓「Newton 少走一兩步」。
- **trace 會看到**：steps 的分布整體右移。中位數 5 到 8（RTMB 約 3），沒有長尾。gtrace 在每次求解開頭的 |g| 在 1e-2 到 10，之後二次收斂（每步 |g| 降兩個數量級以上）。
- 我預測它是真的，但只能解釋 2755 步裡的約 200 到 400 步。
- **kill**：所有求解的中位數 ≤ 4 步，或第一步的 |g| 中位數 < 1e-3。兩者任一成立就推翻。
- 若第 1 名被推翻，而中位數 ≥ 15、且沒有長尾，第 2 名就升為主因（但我認為不會發生）。

**第 3 名：線搜尋或 Hessian 重用的規則讓 Newton 退化成線性收斂。**
- 機制：
  - 原型在 `a < 1` 或 |g| 沒降到十分之一時，下一步才重算 Hessian。
  - 離眾數遠時，Louis Hessian = −E[∇²ℓ] − Var(∇ℓ) 可能不正定，`newton_dir` 加 ridge（tau 從 1e-8 起，每次乘 10），步長變成梯度方向的短步。
  - 線搜尋的接受條件 J_new ≤ J + 1e-10|J|，|J| ≈ 4800 時允許 J **上升** 4.8e-7。近眾數時，這讓雜訊步也被接受（`jt_louis.R:217`）。
- **trace 會看到**：
  - 中等長度的求解（10 到 50 步）。
  - |g| 每步只降 2 到 5 倍（線性）。
  - a < 1 的步多，或 newton_dir 用了 tau > 0。
  - 起點 |g| 大（> 1）時特別多。
- **kill**：所有 ok = 1 的求解中，steps 在 10 到 150 之間的少於 5%；而且 `dbg_inner.R` 從 `psi_build` 的 trace 每步 |g| 至少降 100 倍（二次收斂）。這時第 3 名不成立。

**附帶預測（可推翻）**：
- 補上 (a) 停止規則、(b) 外推、拿掉換起點重跑之後，400 × 10 的 ML 時間會從 190 秒降到 25 到 45 秒。
- 平均內層步數會降到 ≤ 5。
- nll 和 RTMB 差 < 1e-6。
- **kill**：補完後 ML 仍超過 60 秒，或平均步數仍超過 8。

我沒有排進前 3 名、但不排除的原因：
- Hessian 在眾數外算錯。不太可能，fn 和 gr 在 p̂ + 0.05 都對得上。
- 動差中心換中心以後 memo 起點離得遠（`with_centre` 不還原 `memo$psi`，見 §1.6）。
- louis_warmup 和 q 檢查造成的外層點數比 RTMB 多。這要對照 n_fn：RTMB 那次的 fn 次數沒記錄。如果 torch 的 n_inner 110 遠多於 RTMB，就是外層路徑不同，不只是內層。

## 0.1 研究組自己的小驗證（預測凍結之後跑，2026-12-07）

這一節不改上面的預測，只記錄研究組自己跑的結果。工程組 `dbg_inner.R` 的 trace 仍是正式的判定。

- 腳本：`lab/research/review/floor_check.R`、`floor_check2.R`。log：`floor_check.log`、`floor_check2.log`。
- 設定：TPPCM 400 × 10，4 批，taskset -c 6，單執行緒。只呼叫工程組的物件，不改他們的檔。
- **已驗證（實際跑過）**：

| 外層點 | fn | Newton 步 | Hessian | 秒 |
|---|---|---|---|---|
| p0（μ 全 0、σ = 1），從聯合眾數 | 有限 | 10 | — | — |
| μ_b = (−1, 0, 1)、μ_a = 0.2 | 有限 | 5 | 3 | 0.3 |
| 上一點 + 0.01 | 有限 | 4 | 2 | 0.2 |
| 同上，σ_b = 1e-3 | 有限 | 15 | 11 | 1.0 |
| 同上，σ_b = 1e-5 | **NaN** | **600** | 587 | **43.2** |
| 同上，σ_b = 1e-6 | **NaN** | **600** | 589 | 56.0 |
| 同上，σ_b = 1e-8 | **NaN** | **600** | 594 | 50.2 |

- 卡住時 |g| 每一步完全不變：σ_b = 1e-5 停在 5.13e-07，1e-6 停在 8.03e-05，1e-8 停在 47.6。步長小於 ψ 的 ulp，線搜尋因為允許 J 上升 1e-10|J| 而照樣接受。
- **μ = 0 時不會卡**（`floor_check.log`）：σ_b = 1e-8 只走 2 步。捨入誤差是相對於 |ψ| ≈ |μ| 的：|g| 的下限約等於 ulp(|μ|) / σ²。
- 所以卡住的界線約在 σ ≈ sqrt(2.2e-16 / 1e-8) ≈ 1.5e-4，不是只有正好在下界 1e-8 時才卡。
- 一個壞點 43 到 56 秒。只要 3 到 4 個這樣的外層點，就能解釋 190 − 43 秒的差距。
- 每步成本約 0.07 到 0.09 秒（43.2 / 600）。
- 這支持第 1 名的**機制**，但還沒證明真正的 ML 路徑有走到 σ < 1e-4。那要看 `itrace`。
- 我的預測寫「σ 在 1e-6 以下（多半正好 1e-8）」，實際界線比這高（約 1e-4）。這點我原本估錯了。
- 第 1 名的 kill 條件（長求解的 σ 都 > 1e-4）仍然適用。

另一個附帶發現：σ_b = 1e-3（還沒卡住）也要 15 步、11 次 Hessian。這是第 2 名和第 3 名的機制：
- 從 σ = 1 的眾數暖啟動，到 σ_b = 1e-3 時，ψ 的先驗精度變了 10⁶ 倍。
- 沒有外推，前幾步是阻尼或短步。

## 1. 數學審查：jt_louis.R 對 jaba louis.R

標記說明：
- 「不一致」= 和 jaba 參考實作不同。
- 「可疑」= 數學或數值上有問題。
- 「OK」= 核對過，沒問題。

### 1.1 內層 Newton（速度問題的根源）

| # | 位置 | 問題 | 類型 | 證據 |
|---|---|---|---|---|
| N1 | `jt_louis.R:193-236` | 沒有浮點極限停止規則。jaba 在 `louis.R:518-533` 用 Newton 減量 g'H⁻¹g/2 < 64ε·max(1,\|J\|)，連續兩次（Boyd & Vandenberghe 2004 §9.5.1）。原型在 σ < 約 1e-4 且 μ ≠ 0 時跑滿 200 步 | 不一致，**主因** | 已驗證（§0.1） |
| N2 | `jt_louis.R:245-249` | Newton 失敗後，從 `psi_build`、0 各重跑完整 Newton，最壞 600 步。jaba `louis.R:476-490`（起點清單在 `:479`）只挑第一個 J 有限的起點跑一次 | 不一致 | 已驗證（600 步） |
| N3 | `jt_louis.R:193-236`（缺） | 沒有 `predict_psi` 隱函數外推（`louis.R:462-475`，Δψ = −H⁻¹ J_ψx Δx） | 不一致 | 讀碼 |
| N4 | `jt_louis.R:224-226` | 剛重算 Hessian 而線搜尋 30 次減半都失敗時，原型直接判失敗。jaba 改加 Levenberg 阻尼 τ = 1e-4 起、每次乘 100（`louis.R:548-556`） | 不一致 | 讀碼 |
| N5 | `jt_louis.R:256` | 收斂後一律再算一次 `hess_total`。jaba 只在最後的 H 不是新鮮的時才重算（`louis.R:507-509`）。110 次求解就多 110 次 Hessian（約 8 秒） | 不一致，小 | 讀碼 |
| N6 | `jt_louis.R:217` | 線搜尋接受 J_new ≤ J + 1e-10\|J\|，允許 J 上升。jaba 相同，但 jaba 有 N1 的停止規則擋住；原型沒有，所以卡住時每一步都被接受，迴圈不會自己停 | 可疑（兩邊都有） | 已驗證（\|g\| 不變仍走 600 步） |

修正建議（工程組決定怎麼做）：照 jaba 補 N1、N3、N4，N2 改成只換起點不重跑。
- 推論：N1 加 N2 就能拿回大部分時間。
- N1 的停止規則要用 J 的**總和**算浮點解析度。分批時 J 是各批相加，誤差也相加，64ε·|J| 應該仍夠，但值得在 2000 × 20 上確認。

### 1.2 Louis Hessian、log det、伴隨梯度

- **OK（已驗證，間接）**：固定中心時 fn 相對差 9.4e-16，所以眾數上的 log det H 和 RTMB 一致，Louis Hessian（−B − C，`jt_louis.R:70-78`）在眾數是對的。
  - 結構是「完整資訊減缺失資訊」：∇²J = −E_π[∇²ℓ_t] − Var_π(∇ℓ_t)。這是 Louis (1982) 的觀測資訊恆等式。
  - 原文沒讀到，只用 Crossref 核對了書目資料，見參考文獻。
- **OK，推論**：離眾數遠時 −B − C 可能不正定（減掉 Var 項），`newton_dir` 有 ridge 處理（`jt_louis.R:178-191`），和 jaba 相同。
- **不一致 G1（torch 版其實比較好）**：伴隨梯度裡的 v。
  - 原型 `jt_louis.R:292-312`：l_psi = ∂_ψ[J + ½tr(W H)]，**含** ∂_ψ J。
  - jaba `louis.R:645-652`：s = W·½tr，**不含** ev$g。
  - 內層只收斂到 |g| < 1e-8，所以兩者差 J_φψ H⁻¹ g，量級約 1e-9 到 1e-8。
  - 原型的寫法剛好是「在精確眾數的梯度」的一階修正：
    - ∂_φ J(ψ̃) ≈ ∂_φ J(ψ*) + J_φψ(ψ̃ − ψ*)，而 ψ̃ − ψ* ≈ H⁻¹g；
    - 所以減掉 J_φψ H⁻¹ g 正好抵銷。
    - 數學上原型較準。
  - 後果：design.md 的 gr 門檻 1e-8 和內層容忍度同一量級，就算兩邊都沒錯，也可能誤判失敗。T1 在 p̂ + 0.05 量到 gr 差 2.6e-9，已經離門檻不遠。見 §3。
- **OK**：
  - 交叉項 ∂_φ(∇_ψJ · v) 用 create_graph 二次反傳（`jt_louis.R:315-327`），和隱函數定理 dψ̂/dφ = −H⁻¹J_ψφ 一致。
  - 常數 −k/2 log 2π（`jt_louis.R:270`）對。
- **可疑 G2**：`phi_units` 只在第一次 gr 偵測（`jt_louis.R:299`），之後固定。
  - 若第一次 gr 時某個 φ 在單位行的梯度圖剛好不連通，之後的交叉項會永遠漏掉。這要在模式結構上發生，例如 φ 只透過 `ifelse` 的一支進入。
  - 推論，風險低。建議改成在建物件時靜態判斷。

### 1.3 結構：Laplace 層是一個稠密塊（T1 最大的設計漏洞）

- `jt_louis.R:158` 是 `torch_zeros(c(k, k))`。`newton_dir` 對 k × k 做 chol（`:183`），fn 對 k × k 取 determinant（`:268`），gr 用 `solve(st$h)`（`:279`）。`jaba_louis$n_block = 1L, block_size = k`（`:424`）也寫明了。
- jaba 的 louis 是**區塊**對角（`louis_plan()`，`n_block` 個區塊，`louis_max_block` 預設 12）。
  - **勘誤（任務 G，2026-12-07，讀 a5f2cd6 快照 `R/louis.R` 後更正）**：上面這句說錯了。
    - louis 的「區塊」只用在逐列導數的著色（CPR，`louis.R:12-14`、`louis_blocks()`）。
    - Hessian 是稠密的 n_xl × n_xl 矩陣（`louis.R:400`），Cholesky、行列式、反矩陣也都對整個 k × k 做（`:447`、`:573`、`:592`）。
    - C1 在 jaba 的 auto 下走 TMB 的稀疏 Laplace，不走 louis。
    - 所以 jaba 沒有「區塊對角的 louis」可以照抄，T1b 的批次線性代數是新寫的。詳見 `prep_T1b_T2a.md` §1.2。
- TPPCM 隨機題目的 k = 60，稠密沒差。但 E51 的結構清點說：
  - 心理計量模式裡 θ 放 `laplace()` 的 22 個，20 個是 C1（每人一塊，1 到 3 維）。
  - k = N × d，N 2000、d 2 時 k = 4000：
    - 稠密 H 是 128 MB；
    - Cholesky 約 k³/3 ≈ 2e10 flop，一次內層每步要好幾秒；
    - `solve(st$h)` 再一次。
- 推論：T1 的三個模式（TPPCM、2PL 隨機題目、GRM 隨機斜率）都是「題目放 Laplace」，所以門檻抓不到這個問題。到了 C1（每人一塊）會直接爆掉。
- 建議 T1 加第四個案例：一個 C1 模式，例如 2PL 的 θ 放 laplace() 而不是 quadrature。
- kill：N 2000 時 fn + gr 比 RTMB 慢 5 倍以上，或記憶體高於 RTMB。不過了就要先做區塊對角或批次 Cholesky，torch 的 `linalg_cholesky` 支援批次。

### 1.4 移中心與求積（SR）

- **OK**：`moment_centre`（`jt_louis.R:352-376`）和 jaba `louis.R:795-812` 同一算法：後驗平均與變異、2 次、算不出的單位沿用。
  - 依據是 Naylor & Smith (1982) 與 Rabe-Hesketh, Skrondal & Pickles (2005) 的動差中心。後者的 DOI 已核對，原文本次沒重讀。
- **不一致 Q1**：原型沒有 `share_centre`。jaba `louis.R:209-219` 在 `options(jaba.louis_shared = TRUE)` 時，所有單位共用 2q 個節點；原型的 `apply_centre`（`:111-125`）不看這個選項。
  - 使用者開了這個選項時，torch 會默默用每單位的適應格點、q 點，函數值和 RTMB 不同，也不報錯。
  - 修：選項為真時就 stop 或退回 RTMB。
- **不一致 Q2**：jaba 有 `inc`/`lc0`（`log_c` 非有限的節點設 −Inf，`louis.R:340-341`），原型直接用 `log_c`。
  - 一維路徑的 `log_c` 都是有限值，所以現在沒差。
  - 多維單位的 `unit_quadrature` 會補 −Inf（`casewise.R:335`），原型目前拒絕多維，但之後放寬時要注意 −Inf 進 softmax 和 autograd 會出 NaN 梯度（推論）。
- **不一致 Q3**：原型 `is_corr = NULL`（`:421`）。
  - jaba 的 `jaba_elgm(control = list(laplace_is = M))` 會經過 `louis_recentred()`，呼叫 `lo$is_corr`，錯誤被 tryCatch 吃掉回 NULL，最後只發 warning「the importance-sampling correction ... failed」，不做修正（`louis.R:937-939`、`:975`）。
  - T2 會碰到：torch 版 ELGM 用 laplace_is 時結果和 RTMB 不同，但只有 warning。
- **不一致 Q4（外觀）**：`print.jaba_fit`（`jaba.R:1554-1556`）會印「1 blocks of up to k elements」，而且說的是 louis。torch 要有自己的標示。

### 1.5 和 Bell & Kristensen 的關係

- E46 已核對：TMBad 的 Jacobian 每個輸出各掃一次子圖、沒有著色（arXiv:2111.05207 第 8 頁）。torch 沒有磁帶，這個成本不存在。
- 原型的「slot 著色」（`jt_louis.R:39-48`，同一 slot 的列梯度相加後再反傳一次）就是手動著色。
  - 前提是每一列只讀自己那幾個 ψ（逐列可分），而且各「行」的密度是相加。
  - 對 jaba 產生的 `.llu <- ... %*% dens` 結構，這兩個前提成立。
  - 不成立的情況：某一列的密度讀了兩個不同單位的 ψ（交叉設計 C3）。jt_core 的 `[.jpsi` 只檢查長度對齊（`jt_core.R:99`），不會發現。推論，風險在 T4 擴充時。

## 2. T1 的門檻審查（design.md §6、§7）

### 2.1 現有門檻逐條

| 門檻 | 判斷 | 理由 | 建議 |
|---|---|---|---|
| fn 相對差 ≤ 1e-10 | 對 louis 合理；對 golden 的 Laplace 模式**太嚴** | J ≈ 5000，1e-10 是 5e-7，內層殘差的誤差約 g²/H ≈ 1e-16，louis 不會誤判。但任務 C 實測（golden_port.md §3）：RTMB 對 RTMB 重跑 golden，7/427 個 Laplace 模式在 fn_moved 差 1.0e-10 到 3.4e-10（TMB 內層起點不同）。已驗證 | 加一條：要在**移過中心之後**的點也比（`moment_centre` 後），不能只在建物件時的中心比 |
| gr 絕對差 ≤ 1e-8 | **太嚴，而且測錯東西** | 內層容忍度是 \|g\| < 1e-8，兩邊伴隨梯度又不同寫法（§1.2 G1），所以兩個都正確的實作也會差 J_φψH⁻¹g ≈ 1e-9 到 1e-8。T1 在 p̂ + 0.05 已經 2.6e-9。資料放大、J_φψ 變大就會越線 | (a) 測試時兩邊都把內層容忍度設成 1e-11；或 (b) 在同一個 ψ̂ 比，把 RTMB 的 ψ̂ 傳給 torch；或 (c) 門檻改成相對 max\|gr\| 的 1e-8。三選一，事先寫進 design |
| 2000 × 20 的 ML 比 RTMB 慢就 kill | 方向對，定義不全 | 沒寫執行緒數、批數、重複幾次、機器負載。E49 時機器上另有 agent，數字會飄 | 1 執行緒對 1 執行緒，torch 8 批；各跑 3 次取中位數；兩邊的計時都含建物件（RTMB 錄 t2 要 57 秒，torch 目前也建了 RTMB 物件 19 秒）；另外報告不含建物件的時間 |
| 峰值記憶體 < RTMB 的一半 | 合理，定義要補 | torch 目前的峰值含 jaba 建 RTMB 物件的 1.6 GB（design §4 說以後不建） | 同時報兩個數：整個 ML 加 SE 的行程峰值，以及扣掉建模之後的增量 |

### 2.2 漏掉的失敗模式

T1 的門檻目前全是「固定點」的比對，加上一個速度和一個記憶體門檻。下面幾種失敗不會被抓到：

1. **端到端的估計一致性**。固定點過關不代表 ML 停在同一點：torch 在 σ 小時回 NaN（§0.1），RTMB 回有限值，nlminb 會走不同的路。
   - 補：|Δnll| < 1e-6；|Δpar| < 1e-3 × SE；SE 相對差 < 1e-3；收斂碼相同；quad_check 的 shift_se 相同到 1e-6。
2. **內層失敗次數**。
   - 補：torch 的 fn 回 NaN 的次數 ≤ RTMB 的。
   - 以及：任一外層點，內層步數 > 50 就算一次「失敗事件」，ML 全程 0 次才算過。
   - 這條直接守住 §0.1 的問題。
3. **C1 結構（每人一塊 Laplace）**：§1.3。T1 的三個模式都抓不到稠密 k × k 的問題。
4. **邊界和 Heywood**：σ → 0、相關 → ±1。jaba 有 `test-l3-heywood.R`，應該挑一兩個進 T1。
5. **另外兩個模式只驗了固定點**。2PL 隨機題目、GRM 隨機斜率也要跑完整 ML，GRM 的 cut 是「φ 出現在單位行」的唯一案例（§1.2 G2）。
6. **門檻設在單一資料、單一種子**。至少換 3 個種子跑 400 × 10 的 ML，看步數和時間的變異。

### 2.3 對 T1 的整體判斷（推論）

- 速度門檻：補完 §1.1 的 N1 到 N4 之後，400 × 10 預測 25 到 45 秒（§0 的附帶預測）。
- 2000 × 20 時 torch 的 fn + gr 是 RTMB 的 0.35 倍（1.55 / 4.44），RTMB 又要多付 57 秒錄 t2。我預測 torch 的 ML 會是 RTMB 的 0.4 到 0.8 倍。
- kill：比值 > 1.0（design 的門檻）。
- 記憶體門檻：我預測會過（E53 已經量到 1.7 到 2.6 GB 對 7.9 GB）。

## 3. T2 的預測與 kill 門檻（ELGM 在 torch 上、格點當批次軸）

背景（已驗證，讀碼）：
- jaba 的 ELGM 是 `jaba_aghq()`（`bayes.R:198`）。外層轉到無界尺度 u（σ 用 log），乘積格點 k^d 點，每點呼叫 `ff$fn`。
- louis 的每點是 `louis_recentred()`：先 `with_moments`，也就是 2 次內層求解加換中心，再算 fn（`louis.R:915` 起）。
- 格點的求值在 `bayes.R:389` 用 `parallel::mclapply(rows, optres$ff$fn, mc.cores = cores)`。

### 3.1 ELGM 不批次（T2 第一半）

**P-T2-1**：bayes.R 不改，torch 版 ELGM 的後驗動差和 RTMB 版差 < 1e-8。
- 理由：同一個移中心算法、同一組節點；兩邊 ψ̂ 的差約 1e-8/H，傳到 log 後驗是 1e-12 量級。
- 格點在 log σ 尺度、眾數附近，不會碰到 §0.1 的 σ < 1e-4，所以 N1 對 ELGM 影響小。
- design 的 1e-6 門檻合理，我預測會過，而且有兩個數量級的餘裕。
- **kill**：任一後驗平均或 SD 差 > 1e-6，或兩邊回 NaN 的格點數不同。

**P-T2-2**：`control = list(laplace_is = M)` 在 torch 上會默默不做修正（§1.4 Q3），只發一個 warning。
- 預測差距：log σ_a 平均差 0.1 到 0.2 後驗 SD 的量級。這個量級是 E25 的修正量，而這次用的資料是 400 × 10，量級是推論。
- **kill**：（這條是要它「被抓到」）T2 的測試若沒有包含 laplace_is，這個差異不會被發現。要嘛 T2 加一案 laplace_is，要嘛 torch 在 is_corr 為 NULL 時直接報錯。

**P-T2-3（推論，要先驗）**：`cores > 1` 時 mclapply 會 fork 一個已經初始化 libtorch 的行程。
- libtorch 有自己的執行緒池，fork 後可能卡住或崩潰。這是推論，沒有查 R torch 的文件，也沒跑。
- **kill 測試**：TPPCM 400 × 10，`jaba_aghq(cores = 2)`，60 秒內沒完成或出錯就成立。成立時 torch 物件要禁止 fork，或改用 `parallel::makeCluster` 的 PSOCK（每個工作者自己建 torch 物件）。

### 3.2 格點當批次軸（T2 第二半）

**做法上的事實**：
- aghq 逐點呼叫 fn，所以「bayes.R 不改」和「格點批次」互相矛盾。
- 最小的改動是 `bayes.R:389` 那一處：把 `mclapply(rows, fn)` 換成後端可以提供的 `fn_batch(rows)`，沒有就退回逐點。
- 這要動 jaba，要使用者同意（design §4 的規則）。

批次要處理三件事：
1. 每個格點各有自己的 ψ̂ 和 θ 中心，所以 `shared$u_t` 從 [n_t, N] 變成 [B, n_t, N]。
2. 每點的 Newton 步數不同，要遮罩（收斂的點不再更新）。
3. 每點一個 k × k 的 Hessian，要用批次 Cholesky（`linalg_cholesky` 支援批次維度。這是 PyTorch 的行為，R torch 是否相同沒驗證）。

**P-T2-4**：
- 400 × 10、B = 27 時，批次比逐點快 3 到 8 倍。理由：這個規模時間主要花在每個運算 13 到 19 微秒的呼叫開銷（E46、E47），批次讓運算數不變、張量變大。
- 2000 × 20 時只快 1.2 到 2 倍。理由：E49 已經卡在記憶體頻寬；記憶體還乘上 B，要分批，分批後倍數再降。
- 所以 design 的「快不到 2 倍就不做批次」會**依資料大小得到相反的結論**。
- 建議門檻寫清楚：在 400 × 10 和 2000 × 20 兩個大小都量。比較對象不是逐點 torch，而是「逐點 torch」和「RTMB 4 個工作者」中較快的那個（E49：約 1.7 倍）。批次對它快不到 2 倍就不做。
- **kill（我的預測）**：
  - 400 × 10 批次快不到 2 倍，P-T2-4 的第一半就被推翻。
  - 2000 × 20 快超過 2.5 倍，第二半就被推翻。

## 4. Mplus 涵蓋清單（排 T4 的依據）

來源：Mplus User's Guide 第 8 版的章節與例題標題。2026-12-07 讀 statmodel.com 的 `ugexcerpts.shtml` 和 `usersguide/chapter5/6/7/8/9.shtml` 例題清單（只讀標題，沒讀例題內文）。

各欄的意思：
- 「前端或 IR」：用 jaba a5f2cd6 的 R/dsl.R 判斷（grep 驗證：`enumerate()`、`censor()`、截斷的分配、`multi_normal`、`lkj_corr`、`wishart`、`ordered_logistic/probit`、`partial_credit`、`cut()`、`jaba_rotate()`，以及 dist_spec 的 dzipois、dnegbin、dweib 等）。jaba 有測試檔的寫「有」。
- 「torch 缺」：對照原型 `jt_core.R:138-170` 的限制：
  - 只能有一個求積變數；
  - 只能一維單位；
  - 只接受 identity 變換；
  - 不能邊際化；
  - 密度只有 dnorm、dbern_logit、dtppcm、dpcm、dcatlogit、dordlogit。
- 「類」：torch-limits.md 的三類：
  - 1 = 結構上做不到；
  - 2 = 做得到但慢；
  - 3 = 工程量。

| # | 類別 | Mplus 例 | 前端或 IR 缺什麼 | torch 基本函數或引擎缺什麼 | 類 | torch 現在 |
|---|---|---|---|---|---|---|
| M1 | CFA 連續指標（含二階、MIMIC、平均結構、參數限制） | 5.1、5.6、5.8、5.9、5.11、5.12、5.20 | 無（normal + 因子，`multi_normal`、`lkj_corr` 都有） | 非 identity 變換（log SD）；多因子要多維單位或 C1 區塊對角 Laplace（§1.3）；dmnorm 與 Cholesky | 3 | 單因子、identity 才行；多因子不行 |
| M2 | 類別 CFA 與 IRT：2PL、GPCM、GRM | 5.2、5.5、5.10 | 無 | logit 已有（E50）；probit 要 `log_ndtr`（有匯出，torch-limits §4） | 3 | logit 版可以，probit 不行 |
| M3 | 3PL、4PL | 5.5（part 3、4） | 無（`dbern` 加機率式） | `dbern`（機率參數）；猜測參數的 logit 變換 | 3 | 不行 |
| M4 | MIRT、雙因子、二階 | 5.6、5.29 到 5.31 | 無 | 多維單位求積（jaba 的 `unit_quadrature` 支援，含 stroud7 的 3 到 6 維）；節點軸改成 [n_t, d] | 3 | 不行（原型只要一維單位） |
| M5 | 多群組與不變性（MIMIC、閾值結構、θ 參數化） | 5.14 到 5.17、5.27、9.11 | 無（群組就是索引） | 同 M1、M2；ordered_probit 加 scale（HETOP 式）要 scale 引數 | 3 | 單因子 logit 的版本可以 |
| M6 | 近似不變性 BSEM（小變異先驗） | 5.31 到 5.33 | 無（先驗語法有） | 外層維度大，ELGM 的格點做不到；要 MCMC（tmbstan 留 RTMB）或把交叉負荷放進 Laplace 層 | 1（MCMC）或 3（Laplace 寫法） | 不行 |
| M7 | EFA、ESEM | 第 4 章、5.24 到 5.30 | `jaba_rotate()` 是配適後的旋轉，和後端無關；EFA 的辨識限制在前端 | 同 M1、M4（多因子） | 3 | 不行 |
| M8 | LCA（二元、序位、名目、連續指標） | 7.3 到 7.16 | 無（`enumerate()` 加 `categorical`） | 邊際化（logsumexp 加一個類別軸）；simplex 或 softmax 變換 | 3 | 不行（`jt_core.R:141` 直接拒絕） |
| M9 | LPA、類內相關 | 7.9、7.10、7.22 | 無 | 同 M8；類內相關要 dmnorm | 3 | 不行 |
| M10 | 混合 IRT、因子混合、SEM 混合、非參數因子分配 | 7.17、7.19、7.20、7.26、7.27 | 要確認 jaba 是否允許同一單位既 `enumerate()` 又 `quadrature()`（未查） | 類別軸 × 節點軸的雙重 logsumexp；張量多一維 [K, n_t, N] | 3 | 不行 |
| M11 | 潛在轉移、隱馬可夫 | 8.12 到 8.15 | **缺**：jaba R/ 裡沒有前向遞迴（grep「forward algorithm\|hmm\|hidden Markov\|transition」沒有結果）。只能把 T 個離散變數都 `enumerate()`，是 K^T 的乘積空間。要新的 IR 節點（鏈狀的離散潛在變數） | 前向演算法是 T 次 logsumexp 的迴圈，torch 容易 | 前端與 IR 是主要缺口；torch 是 3 | 不行 |
| M12 | 成長模式（線性、二次、分段、多指標、平行歷程） | 6.1 到 6.18 | 無 | 每人的截距與斜率：C1 區塊對角 Laplace（§1.3），或二維求積；設限（6.2、6.3）要 CDF；ZIP（6.7）要 dzipois | 3 | 不行 |
| M13 | GMM、LCGA | 8.1 到 8.11 | 同 M10 | M8 加 M12 | 3 | 不行 |
| M14 | 多層 SEM（二層、三層） | 9.6 到 9.11、9.19 到 9.23 | `jaba_latent()` 的巢狀求積（latent.R）在 torch-limits 列為「要重寫」 | 叢集 Laplace 加人的求積：兩層單位（叢集內有人）；三層更深 | 3（工程量大） | 不行 |
| M15 | 交叉分類（隨機題目、隨機人） | 9.24 到 9.27 | 無 | 一般稀疏 Laplace（C3），R torch 沒有稀疏 Cholesky；可改寫成「θ 求積、題目 Laplace」的稠密塊（E51） | 1（原樣）或 3（改寫） | TPPCM 隨機題目的寫法可以 |
| M16 | 存活與設限：離散時間、Cox、參數式比例風險，含因子 | 6.19 到 6.22、7.30、8.16、8.17、9.18 | 無（`censor()`、dweib，有 test-l4-cox.R、test-l4-censored.R） | 常態、logistic、指數、Weibull 的 CDF 容易；gamma 的形狀參數拿不到 autograd 梯度；Cox 要風險集的累積 logsumexp | 3 | 不行 |
| M17 | 潛在交互作用（XWITH、LMS） | 5.13 | 無（θ1 * θ2 可寫） | 二維求積（M4）。另一條路是 SAM（Rosseel et al. 2025） | 3 | 不行 |
| M18 | 動態 SEM（N = 1 時間序列、二層 AR、交叉延宕） | 6.23 到 6.28、9.30 到 9.40 | 無（ARMA 在 golden 裡有） | 每人一條 AR 鏈：三對角或帶狀 Laplace，T 長時稠密塊太大，torch 沒有帶狀或稀疏 Cholesky | 1 或 2 | 不行 |
| M19 | 雙生子 ACE、QTL | 5.18 到 5.23 | 無（參數限制就是決定性式子） | 同 M1、M2 | 3 | 不行 |

**排序建議（推論）**：心理計量用得最多、補一個零件就能解開很多列的，依序是：
1. **非 identity 變換**（log、logit、simplex）：M1 到 M13 幾乎都要，工程量小。
2. **多維單位求積**：M1、M4、M5、M7、M12、M17。
3. **邊際化（類別軸）**：M8、M9、M10、M13。
4. **C1 區塊對角 Laplace**：M1、M12，以及 E51 的 20 個 θ 放 laplace() 的模式。
5. probit 與 3PL 密度。
6. CDF。
7. 前向遞迴的 IR 節點（M11，前端與 IR 的事）。
8. 多層的巢狀求積（M14）。

M6（BSEM 的 MCMC）、M15 原樣、M18 長鏈留在 RTMB。

## 5. 依新定位重排 T1 到 T4（任務 B (b)）

定位：主體是三層巢狀（外層 ELGM、中層 Laplace、內層求積），亮點是模組化（cut、SMI、SAM），範圍是 Mplus 能做的心理計量模式。

現在的 T1 到 T4 是依「引擎零件」排的，不是依定位排的。問題：
- ELGM 和 cut、SAM 只用到 fn、gr、par 和 `outer_hessian`，T1 一過就能跑，不需要等 T3、T4。把它們排在後面會讓「亮點」最晚被驗證。
- cut 的 ML 兩步（`cut.R:418-478`）只是兩次 ML，加上對聯合模式的 `outer_hessian`（`cut.R:544`）。torch 能跑 ML 就能跑。
  - `se = "sandwich"` 和 `"md"` 要 `unit_score_hessian`（casewise，`cut.R:621`、`:626`），要等 T3。
- SAM 的 global 版就是 cut 的兩步 ML 加修正 SE。`cut.R:10-12` 註明和 `lavaan::sam(se = "twostep")` 相同。
- cut 的貝氏版（`cut_bayes`，`cut.R:752` 起）是 M 個第一步抽樣，每個各跑一次第二步的 ELGM。這是比外層格點更自然的批次軸：結構完全相同，只有資料（固定的 ψ 值）不同。
- SMI：jaba 沒有實作（grep `smi`、`semi.modular` 在 R/ 沒有結果）。
  - 它要「結構模組的概似乘上 η 次方」，在 jaba 產生的程式裡就是某些 `.llu` 行乘 η。
  - jaba.torch 現在逐行求值（`jt_core.R:240-254`），加權只是一個乘法，比在 RTMB 磁帶裡做容易。
  - 前端和 IR 要有「行屬於哪個模組」的標記，而 cut 的模組切分（`cut_modules()`）已經有這個資訊。

建議的新順序：

| 階段 | 內容 | kill |
|---|---|---|
| T1a | 修內層 Newton（§1.1 的 N1 到 N4），400 × 10 ML，三個模式 | ML > 60 秒；平均內層步數 > 8；§2.2 第 1、2 條任一不過 |
| T1b | C1 區塊對角 Laplace；2000 × 20 ML | §1.3 的 kill；design 原本的速度與記憶體門檻 |
| T2a | ELGM 逐點；cut ML 與 SAM（corrected SE） | §3.1 與 §6 |
| T2b | 格點或第一步抽樣當批次軸 | §3.2 |
| T3a | 變換、多維單位、邊際化（解開 M1 到 M13 大部分） | 見下 |
| T3b | cut 貝氏版、SMI（含前端與 IR 的模組標記） | §6 |
| T4 | casewise（sandwich、md SE、分數檢定） | 原 T3 的門檻 |
| T5 | 其餘密度與 CDF、M11 的前向遞迴、M14 的巢狀 | — |

T4（原本）的 80% 門檻要不要改分母：**要改**。
- golden 是測試組，不是使用頻率（torch-limits.md 自己寫了）。
- 建議 T3a 的門檻：M1 到 M19 裡標為「心理計量核心」的 M1、M2、M4、M5、M8、M9、M10、M12、M16，每一類至少一個 golden 或書例案例，在 torch 上 fn 相對差 ≤ 1e-10。
- 達不到 80% 的類別（9 類中至少 8 類）就重新評估範圍。
- golden 的 80% 留作第二個指標，不當 kill。

## 6. cut、SMI、SAM 在 torch 上的預測與 kill（任務 B (c)）

| 編號 | 預測 | kill |
|---|---|---|
| P-M1 | cut ML（se = "corrected"）：torch 和 RTMB 的點估計差 < 1e-6（相對），修正 SE 差 < 1e-4（相對）。SE 用 Richardson 對 gr 數值微分，gr 差約 1e-9，步長約 1e-4，所以 Hessian 的誤差約 1e-5 | 點估計差 > 1e-6 或 SE 差 > 1e-4 |
| P-M2 | cut ML 的 se = "sandwich" 和 "md" 在 T4 之前會失敗（`unit_score_hessian` 錄 RTMB 磁帶），而且會在 torch 物件上報錯，不會默默算錯 | 若它默默回了數字，就要查它算的是不是 RTMB 物件（推論：可能會回 RTMB 的值，因為 `cut_corrected_cov` 另建 `joint` 模式） |
| P-M3 | global SAM 等於 cut ML 的兩步（`cut.R:10-12`）。在 torch 上和 `lavaan::sam(se = "twostep")` 的點估計差 < 1e-5，SE 差 < 1e-3。lavaan 的收斂容忍度比較寬，所以門檻放寬 | 超過門檻，或 local SAM 被誤認為已支援（jaba 只有 global 的兩步） |
| P-M4 | cut 貝氏版（第一步 M 個抽樣，每個跑一次第二步的 ELGM），同一種子下 torch 和 RTMB 的後驗平均差 < 1e-6 | > 1e-6 |
| P-M5 | cut 貝氏版的批次（第一步抽樣當批次軸）：400 × 10 時快 3 到 8 倍，2000 × 20 時快不到 2 倍，同 P-T2-4 | 同 P-T2-4 |
| P-M6 | SMI 的兩個端點（內部 kill，不需要 RTMB 參考）：η = 0 重現 cut（差 < 1e-8），η = 1 重現完整聯合模式（差 < 1e-8）。中間的 η 是單調地從 cut 移到聯合（後驗平均的路徑沒有反轉） | 任一端點差 > 1e-8；或路徑反轉。反轉可能是真的，Carmona & Nicholls (2020) 沒說一定單調，所以反轉要先查原文再判 |
| P-M7 | η 的格點也可以當批次軸。SMI 對 η 的格點比外層格點更適合批次：η 只是一個純量權重，ψ̂ 與中心隨 η 平滑移動，暖啟動好 | 沒有獨立的門檻，併入 P-T2-4 |

文獻依據：
- cut 的定義：Plummer (2015)，第 37 到 43 頁。只核對了書目資料，論文內文沒讀，所以不引用頁內的節次。
- SMI：Carmona & Nicholls (2020, AISTATS)。Crossref 查不到 DOI，沒有核對。
- 模組化與半模組化推論的後驗風險：Frazier & Nott（JASA, 2026，doi:10.1080/01621459.2025.2580690，第 1588 到 1600 頁）。Crossref 核對過，內文沒讀。可以拿來支持「η 要怎麼選」，P-M6 的單調性在讀它之前只是推論。
- SAM：Rosseel & Loh (2024)，PubMed 摘要。
  - 「global SAM 把測量部分固定再估結構部分」與「two-step corrected SE」都在摘要裡，已驗證。
  - 摘要也說 SAM 在小樣本比較不會有收斂問題、偏誤較小，這給了一個額外的可推翻預測：
    - **P-M8**：小樣本（N = 100）的 SEM 用 cut ML 在 torch 上，收斂失敗率低於聯合 ML。
    - kill：失敗率不低於聯合 ML。

## 7. 參考文獻（每篇標明怎麼核對）

| 文獻 | 識別碼 | 核對方式 | 用到的地方 |
|---|---|---|---|
| Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. JRSS B, 44(2), 226–233 | doi:10.1111/j.2517-6161.1982.tb01203.x | Crossref（題目、頁碼）。原文沒讀 | §1.2 的 Louis Hessian 恆等式。恆等式本身從 jaba 的程式和數值驗證（fn 差 1e-15）支持 |
| Kristensen, K., Nielsen, A., Berg, C. W., Skaug, H., Bell, B. M. (2016). TMB: Automatic differentiation and Laplace approximation. JSS 70(5) | doi:10.18637/jss.v070.i05 | Crossref | 背景 |
| Kristensen, K. et al. (2026). RTMB: An R package for fitting latent variable models with Template Model Builder. Ecology and Evolution 16(11), e74572 | PMID 42959515，doi:10.1002/ece3.74572 | PubMed 摘要 | 背景：RTMB 把 R 函數錄成 TMB 的磁帶 |
| Bell, B. M., Kristensen, K. (2021). arXiv:2111.05207 | doi:10.48550/arXiv.2111.05207 | E46 已讀第 8 頁（引用 jaba 紀錄，這次沒重讀） | §1.5 |
| Boyd, S., Vandenberghe, L. (2004). Convex Optimization. Cambridge UP | doi:10.1017/CBO9780511804441 | Crossref。§9.5.1 是 jaba louis.R 註解引用的位置，這次沒讀原書 | §1.1 N1 |
| Rabe-Hesketh, S., Skrondal, A., Pickles, A. (2005). J. Econometrics | doi:10.1016/j.jeconom.2004.08.017 | links.md 記載已用 Crossref 核對 | §1.4 |
| Liu, Q., Pierce, D. A. (1994). A note on Gauss–Hermite quadrature. Biometrika 81(3), 624–629 | doi:10.1093/biomet/81.3.624 | Crossref | 適應求積的背景 |
| Stringer, A., Brown, P., Stafford, J. (2022). Fast, scalable approximations to posterior distributions in extended latent Gaussian models. JCGS, 84–98 | doi:10.1080/10618600.2022.2099403 | Crossref | ELGM（§3） |
| Bilodeau, B., Stringer, A., Tang, Y. (2022). Stochastic convergence rates and applications of adaptive quadrature in Bayesian inference. JASA, 690–700 | doi:10.1080/01621459.2022.2141635 | Crossref | AGHQ（§3） |
| Plummer, M. (2015). Cuts in Bayesian graphical models. Statistics and Computing 25, 37–43 | doi:10.1007/s11222-014-9503-z | Crossref | §6 |
| Carmona, C., Nicholls, G. (2020). Semi-modular inference: enhanced learning in multi-modular models by tempering the influence of components. AISTATS（PMLR 108） | 無 DOI | **未核對**（Crossref 查不到） | §6 P-M6 |
| Frazier, D. T., Nott, D. J. (2026). Posterior risk of modular and semi-modular Bayesian inference. JASA, 1588–1600 | doi:10.1080/01621459.2025.2580690 | Crossref | §6 |
| Rosseel, Y., Loh, W. W. (2024). A structural after measurement approach to structural equation modeling. Psychological Methods 29(3), 561–588 | PMID 36355708，doi:10.1037/met0000503 | PubMed 摘要 | §5、§6 |
| Rosseel, Y., Burghgraeve, E., Loh, W. W., Schermelleh-Engel, K. (2025). SAM approaches for accommodating latent quadratic and interaction effects. Behav Res Methods 57(4), 101 | PMID 40009313，doi:10.3758/s13428-024-02532-y | PubMed 摘要 | §4 M17 |
| Muthén, L. K., Muthén, B. O. Mplus User's Guide, 8th ed. | 無 DOI | statmodel.com 的章節與例題標題頁（2026-12-07 讀） | §4 |

沒有引用、但 jaba 程式註解提到的：
- Jacob et al. (2017)「Better together?」：Crossref 查不到，不引用。
- Margossian et al. (2020, NeurIPS)：沒核對，不引用。

## 8. 事後檢討

2026-12-07 任務 F 寫。§0 沒有改。對照的資料是工程組的 trace 和 log，研究組自己重抄過，見 `audit_T1a.md` §1 與 `auditF/cmp_trace.log`。

### 8.1 逐條對照

| 預測 | 結果 | 判定 |
|---|---|---|
| 第 1 名：缺浮點極限停止，步數兩極 | steps ≥ 150 的求解有 4 次，全是 600 步（tries = 3、ok = 0），占 2755 步中的 2400 步（87%）。σ 正好是 1e-8 | **成立**，沒有觸發 kill |
| 第 1 名的細節 | 預測壞點 2 到 8 個：實際 4 個，中了。<br>預測其他列 ≤ 6 步：實際有 11 次是 7 到 10 步，**錯**。<br>預測 \|g\| 停在 1e-3 到 1、上下抖：實際是 0.497、0.921、1.10，而且完全不動，**部分錯**。<br>「J 變化約 1e-12」：沒有核對。 | 機制對，細節有偏差 |
| 第 2 名：缺 predict_psi | 一般求解的步數中位數 3，平均 3.35（≤ 4） | **推翻**（kill 第一條）。工程組的 h0 試驗省下三分之一的 Hessian，時間只快 3%，也支持這個判定 |
| 第 3 名：Hessian 重用或 ridge 讓收斂變成線性 | 400 × 10 沒有 10 到 150 步的求解；dbg_inner 是二次收斂 | **推翻**（kill 的兩條都成立） |
| 附帶預測：修好後 25 到 45 s，平均 ≤ 5 步 | 平均 3.61 步，中了。<br>時間 66.5 到 85.3 s：**字面上觸發 kill（> 60 s）**。<br>工程組沒有實作 predict_psi（h0 預設關），所以預測的前提也只做到一半。 | **不算成立**。用同時跑的 RTMB 換算是 32 到 47 s，但這個校正是事後才做的，而且受超執行緒影響（`audit_T1a.md` §4），所以記為「未判定」，不記為「中」 |

### 8.2 沒預測到的

- **2000 × 20 的阻尼下限問題**：ridge 1e-8 × max|H_ii| = 1e8，200 步失敗。
  - 我在 §0 第 3 名寫過「newton_dir 加 ridge，步長變成梯度方向的短步」，但機制寫錯，而且沒有把它和「SD 在下界時 H_ii ≈ 1e16」連起來。
  - 這不能算預測到。
- §1 的 N 表把 newton_dir 判為「OK，和 jaba 相同」（§1.2）。**「和 jaba 相同」不等於「對」**：jaba 的 E39 只修了 |g| 的浮點下限，沒有修阻尼尺度，原型照抄就一起繼承了。
  - 以後審查要把「和參考實作相同」和「在邊界與極端點上對」分開判。

### 8.3 方法上的教訓

1. **預測只看步數，沒看每步成本和執行條件**。附帶預測的時間門檻沒有寫「在什麼機器條件下量」，結果無法判定。以後時間的 kill 要寫明條件，包括核、兄弟執行緒和同時跑的行程，或者改用配對比值。
2. **前 3 名都假設在 400 × 10 上就能看到所有病因**。2000 × 20 多了一種病因，表示病因清單要按資料規模分開預測。
3. 第 1 名能中，主要靠讀到 jaba 註解（E39）的歷史，不是獨立推導。它的鑑別力比表面上低。
4. §0.1 我自己的重現把 σ 門檻猜成「1e-6 以下」，實際約 1.5e-4，已經在 §0.1 記錄。這次的 4 個點都在 1e-8，沒有檢驗到這個門檻。
