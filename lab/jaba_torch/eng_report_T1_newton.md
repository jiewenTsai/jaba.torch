# 工程組報告：T1 內層 Newton 步數（2026-12-07）

## 0. 動手前的假設與 kill 門檻（先寫，之後不改）

問題：400 × 10 整個 ML，torch 190.4 s，RTMB 43.1 s；110 次內層求解共 2755 步、2630 次 Hessian（平均約 25 步）。

- H1（主假設）：步數集中在少數幾次內層求解。外層試到極端點（例如變異數很小），|g| 有浮點下限、降不到 1e-8，
  原型沒有 jaba 的「浮點極限停止」（louis.R 的 n_stall 判準），一直走到 200 步才失敗，而且幾乎每步都重算 Hessian。
  kill：每次內層求解的步數分布裡，沒有任何一次超過 20 步（也就是步數平均分攤），H1 不成立。
- H2：暖啟動不足。原型只從上一個 ψ̂ 開始，沒有 jaba 的一階外推 predict_psi()。
  預期只影響每次 1 到 2 步。kill：正常求解（排除 H1 的那幾次）平均步數 ≤ 4，H2 不是主因。
- H3：Hessian 不是 J 的真 Hessian（Louis 寫錯），Newton 只有線性收斂。
  kill：正常求解中，新 Hessian 的一步讓 |g| 降到原來的 1e-2 以下（二次收斂），H3 不成立。
- H4：float32 混入，J 的解析度只有 1e-7 左右，|g| 停在 1e-8 之上。
  kill：J、g、H 各張量的 dtype 全是 float64，且固定中心 fn 相對差 ≤ 1e-14，H4 不成立。
- 修好後的整體門檻：400 × 10 整個 ML 平均內層步數 ≤ 5，nll 和 RTMB 差 ≤ 1e-6，時間 ≤ RTMB 的 43.1 s；
  任一條沒過，就是原因沒找全。

## 1. 判定總表

| 假設 | 結果 | 依據 |
|---|---|---|
| H1 浮點下限 + 沒有停止判準 | **成立**（已驗證） | 4 次求解各走 600 步（3 個起點 × 200 步），占 2755 步中的 2400 步 |
| H2 暖啟動不足 | 不是主因（已驗證） | 其餘 106 次求解平均 3.35 步（≤ 4） |
| H3 Louis Hessian 不對 | 不成立（已驗證） | dbg_inner：新 Hessian 一步 |g| 1.4e-2 → 4.9e-6 → 1.4e-13，二次收斂 |
| H4 float32 混入 | 不成立（已驗證，限 TPPCM） | ll_pt、chunk_j、reg、φ、glob 全是 Double；陷阱本身存在（R 純量 × 0 維 float64 → Float） |
| H1 的延伸：2000 × 20 另一個停不下來的情況 | **成立**（已驗證，事後發現，沒有事先門檻） | 阻尼尺度用 max|H_ii|（同 jaba），SD 在下界時一般方向的步長被壓到 1e-8 倍，200 步失敗；改成逐元素縮放後 19 步停在浮點極限 |
| 整體門檻：平均步數 ≤ 5 | 過 | 400 × 10：412 步 / 114 次 = 3.61；2000 × 20：585 / 154 = 3.80 |
| 整體門檻：nll 差 ≤ 1e-6 | 過 | 400 × 10：4.9e-10；2000 × 20：1.3e-10 |
| 整體門檻：時間 ≤ 43.1 s（400 × 10） | **沒過，門檻不可比**（見 §5） | 機器負載 5 到 10，RTMB 自己也從 43.1 s 變成 60 到 108 s；同時跑的配對 torch / RTMB = 0.75 到 1.10 |
| T1 速度（2000 × 20 整個 ML） | **過**（已驗證） | 同時起跑的配對：torch 741 s（舊阻尼）/ RTMB 1453 s；新阻尼 588 s |
| T1 記憶體（≤ RTMB 峰值的一半） | 勉強過，看用哪個 RTMB 數字（已驗證） | torch 5.39 GB，同一輪 RTMB 11.73 GB（46%）；對 E49 的 7.9 GB 就沒過 |

## 2. 診斷 log 摘要（已驗證）

- `dbg_inner.log`（p0，從 ψ_build 起）：7 步收斂，|g| 424 → 235 → 28.9（a = 0.0039）→ 11.2 → 2.19 → 1.4e-2 → 4.9e-6 → 1.4e-13。
  離眾數遠時步長被砍（第 3 步），近眾數二次收斂。Hessian 是對的。
- `ml_small_torch_trace.log` / `ana_trace_small.log`（原版、JT_TRACE=1，216.7 s，nll 4827.7851256237）：
  - 每次求解步數：0 步 4 次、1 到 10 步共 102 次、**600 步 4 次**。
  - 600 步那 4 次都在 sigma_a = 1e-8（外層把 SD 試到下界）。起點 |g| ≈ 1e16（先驗精度 1e16），
    幾步後 |g| 停在 0.497、0.921、1.10，之後 200 步不動；每步都「沒降到十分之一」所以每步重算 Hessian。
    走滿 200 步判失敗，再換 ψ_build、0 兩個起點各走 200 步，三次都失敗，回 NaN。
  - 這就是 jaba E39 的情況，jaba 的 louis.R 已經用「浮點極限停止」處理（n_stall），原型沒有搬過來。
- `probe_dtype.log`：`-0.5 * (0 維 float64)` 是 Float（陷阱確認）；TPPCM 的求值路徑沒有踩到。
- 收斂判準：兩邊都是 max|g_ψ| < 1e-8，絕對值、不縮放，一樣。暖啟動：兩邊都從上一個 ψ̂ 開始；
  jaba 多一個一階外推 predict_psi()。線搜尋：兩邊都是 J ≤ J₀ + 1e-10|J₀|、減半 30 次，一樣。

## 3. 原因

內層 Newton 的步數 87%（2400/2755）來自 4 次「注定失敗」的求解：外層把 SD 試到下界 1e-8，ψ 的捨入誤差乘上 1e16 的先驗精度，
|g| 降不到 1e-8。原型缺 jaba 的浮點極限停止，每次求解走 3 × 200 步、約 600 次 Hessian，才回 NaN。
其餘求解本來就正常（平均 3.35 步）。原型和 jaba 的差別另有兩處：失敗時換起點重跑整個 Newton（jaba 只在起點的 J 不是有限值時換起點），
以及線搜尋失敗就判死（jaba 改加阻尼 tau 再試）。

第二個原因（2000 × 20 才出現，已驗證）：照 jaba 補上停止判準後，2000 × 20 的 ML 還有 1 次求解（sigma_b = 1e-8）走滿 200 步失敗、
約 200 次 Hessian。`dbg_stall_torch.log`：離眾數遠，Louis Hessian 不正定，Cholesky 失敗後加阻尼 tau × max|H_ii|，
而 max|H_ii| ≈ 1e16（先驗精度），等於一般方向加 1e8 的阻尼；每步 J 只降 2.4，tau 每步歸零又重來，停止判準因為 tau > 0 永遠不成立。
這段程式和 jaba 的 newton_step() 一字不差，所以 **jaba 的 RTMB 版應該也有同樣的問題（推論，沒有在 RTMB 版重現：
`dbg_stall_rtmb.log` 用 jaba 的 adaptive_obj() 在 p_prev 就回 NaN，沒進到這個點，原因沒追）**。
改成逐元素縮放（`dbg_stall_torch_diag.log`）：19 步、28 次 Hessian，停在浮點極限（|g| 0.906，dec 7e-16），fn = 50124.74（遠差於最佳的 46481，外層會退回）。

## 4. 改了什麼

原檔保留：`jt_louis.orig.R`、`jt_core.orig.R`（沒改）、`dbg_inner.orig.R`、`t1_ml.orig.R`。中間版 `jt_louis.fix1.R`（沒有 h0 選項）、`jt_louis.fix1d.R`（有 h0、阻尼仍是 jaba 的 max）。

`jt_louis.R`（照 jaba R/louis.R 498–568 行的 inner_newton 重寫）：
- 183–195 行 `newton_dir(hh, g, tau = 0)`：可帶入阻尼，回傳 `list(step, tau)`。
  184 行阻尼尺度改成逐元素 `pmax(abs(diag(hh)), 1)`（Marquardt 對角縮放）；`options(jt.ridge = "max")` 回到 jaba 的 `max(abs(diag(hh)), 1)`。
  **這一條和 jaba 不同**，見 §5 的 2000 × 20 與 §8 給 jaba 的建議。
- 196 行 `jt_fail()`：失敗原因，`options(jt.debug = TRUE)` 印出。
- 209 行 `inner_newton(psi, gj, ph, h0 = NULL)`：
  - 234 行 `options(jt.debug_inner = TRUE)` 逐步印 |g|、dec、J、fresh、tau（同 jaba 的 jaba.louis_debug_inner）。
  - 238–245 行浮點極限停止（jaba 的 n_stall）：Hessian 剛重算、沒阻尼、Newton 減量的一半 < 64 eps max(1, |J|)、
    |g| > 0.5 |g_prev|，連續兩次就算收斂，回傳當下的 Hessian；計數 `stats$n_stall_stop`。
  - Hessian 重算判準改成 jaba 的「上一步 |g| 沒降到十分之一」（原版另外在 a < 1 時也重算）。
  - 線搜尋失敗：舊 Hessian 就重算；新 Hessian 就加阻尼 tau（1e-4 起，×100，> 1e8 才判失敗），成功後 tau ÷ 100。
  - 收斂時 Hessian 剛算過就直接沿用（原版在 inner() 結束時一律多算一次）。
- 278 行 `inner()`：三個起點只用來找 J 有限的起點，Newton 只跑一次（同 jaba）。
- 294 行 h0（`options(jt.warm_h = TRUE)`，**預設關**）：第一步沿用上一個收斂點的 Hessian，等於 predict_psi 的一階外推。
  Hessian 數 299 → 201，但 ML 時間只差 3%（66.5 → 64.7 s），而且固定中心檢查 p0 的 gr 差從 2.8e-10 變 7.8e-9
  （停在線性收斂的 |g| ≈ 1e-8 處，ψ 誤差直接進 gr），離 1e-8 門檻太近，所以不預設開。

`t1_ml.R`：14–15 行加 `jt.warm_h`（環境變數 JT_WARM_H，預設 0）；34 行統計多記 n_stall_stop。
`dbg_inner.R` 15 行：配合 newton_dir 的新回傳值取 `$step`。
新增：`ana_trace.R`（讀 trace）、`probe_dtype.R`、`prof_parts.R`（各部分計時）、`dbg_stall.R`（重現 2000 × 20 停不下來的那一點）。

## 5. 驗證數字（已驗證，全部 1 執行緒、`taskset` 單核，機器負載 4 到 10，研究組與其他使用者同時在跑）

固定中心（t1_check.R，對 RTMB 匯出的參考值）：

| 版本 | 資料 | fn 相對差 p̂ / p̂+0.05 | gr 絕對差 p̂ / p̂+0.05 | log |
|---|---|---|---|---|
| 修好（fix1） | 400 × 10，4 批 | 3.6e-15 / 4.7e-15 | 2.8e-10 / 8.3e-11 | check_small_c4_fix.log |
| 修好 + 逐元素阻尼（最終） | 400 × 10，4 批 | 3.6e-15 / 4.7e-15 | 2.8e-10 / 8.3e-11 | check_small_c4_diag.log |
| h0 開（不採用） | 400 × 10，4 批 | 4.1e-13 / 3.8e-16 | **7.8e-9** / 2.2e-10 | check_small_c4_fix2.log |
| 修好（fix1） | 2000 × 20，8 批 | 9.4e-16 / 4.2e-15 | 5.9e-11 / 2.6e-9 | check_big_c8_fix.log |
| 最終 | 2000 × 20，8 批 | 9.4e-16 / 4.2e-15 | 5.9e-11 / 2.6e-9 | check_big_c8_diag.log |

門檻 fn ≤ 1e-10、gr ≤ 1e-8：最終版過。修法沒有改變固定中心的值：fn 和原版逐位相同，gr 差在第 4 位有效數字以下（2.796e-10 對 2.797e-10），只改了步數。
注意 check_big_c8_fix 的 fn + gr 中位數 3.37 s，原版 1.55 s：步數、Hessian 數完全相同（73、36），所以是機器負載，不是修法變慢。

400 × 10 整個 ML（t1_ml.R，4 批）：

| 執行 | 時間 | nll | 內層求解 / 步數 / Hessian | 停止判準觸發 | 同時跑的 RTMB | log |
|---|---|---|---|---|---|---|
| 原版（trace） | 216.7 s | 4827.7851256237 | 110 / 2755 / 2630 | — | — | ml_small_torch_trace.log |
| fix1 | 77.7 s | 4827.7851256236 | 114 / 407 / 297 | 4 | 99.5 s（small_rtmb） | ml_small_torch_fix.log |
| fix1（JT_WARM_H=0） | 66.5 s | 4827.7851256236 | 115 / 408 / 299 | 4 | 60.4 s（small_rtmb2） | ml_small_torch_fix1b.log |
| h0 開 | 64.7 s | 4827.7851256235 | 114 / 454 / 201 | 4 | 同上 | ml_small_torch_fix2.log |
| fix1 | 80.8 s | 4827.7851256237 | 116 / 413 / 301 | 4 | 108.4 s（small_rtmb3） | ml_small_torch_fix1c.log |
| 最終 | 85.3 s | 4827.7851256237 | 114 / 412 / 301 | 4 | — | ml_small_torch_diag.log |

- RTMB 三次 nll 都是 4827.7851256232；torch 和 RTMB 差 4.9e-10，參數最大差 5.6e-7，SE 最大差 7.7e-8，收斂碼 0。
- 時間：負載下 RTMB 自己就在 60 到 108 s 之間跳，results.md 的 43.1 s 不能拿來比。同時跑的三組配對，torch / RTMB = 0.78、1.10、0.75。
  結論：400 × 10 大致打平，沒有證據說 torch 比較快或比較慢。
- 每部分成本（prof_parts_small.log，400 × 10）：grad_psi 0.018 s、hess_total 0.049 s、新點 fn 0.18 s、gr 0.098 s。
  h0 省掉三分之一的 Hessian 只快 3%，表示時間主要在 grad_psi（每步含線搜尋）和 gr，不在 Hessian。

2000 × 20 整個 ML（t1_ml.R，8 批，1 執行緒）：

| 執行 | ML 時間 | summary | nll | 內層求解 / 步數 / Hessian | 停止判準 | 失敗求解 | VmHWM | log |
|---|---|---|---|---|---|---|---|---|
| torch（jaba 的 max 阻尼） | 741.2 s | 35.2 s | 46481.1976062253 | 154 / 761 / 587 | 4 | 1（200 步） | 5.50 GB | ml_big_torch.log |
| torch 最終（逐元素阻尼） | **587.9 s** | 26.9 s | 46481.1976062254 | 154 / 585 / 412 | 5 | 0 | **5.39 GB** | ml_big_torch_diag.log |
| RTMB | **1452.6 s** | 65.7 s | 46481.1976062252 | — | — | — | **11.73 GB** | ml_big_rtmb.log |

- torch 與 RTMB：nll 差 1.3e-10，參數最大差 1.5e-7，SE 最大差 3.2e-8，收斂碼都是 0，q 檢查 shift_se 7.4e-5 / 7.2e-5。
- 計時公平性：torch（max 阻尼）和 RTMB 同一秒起跑（16:20:50，核 8、9），前 12 分鐘負載相同，torch 741 s、RTMB 1453 s，比值 0.51。
  最終版是之後單獨跑的（16:39 起，那時 RTMB 還在跑）。RTMB 在小資料上會因負載變動 1.8 倍，所以「快 2 倍」的幅度不可靠，「torch 比 RTMB 快」可靠（配對、同起跑）。
- 記憶體（mon_big.log 每 30 秒取 VmHWM）：RTMB 前 4 分鐘升到 8.05 GB（錄磁帶），16:43 起升到 11.73 GB（ML 結束前的 2q 檢查又建一個物件）。
  torch 4.9 GB → 5.5 GB，同樣在後段上升。t1_ml.R 的 peak_fit_gb 含 jaba 建模（約 1.6 GB）。

**T1 判定（2000 × 20）**：速度門檻過（torch 比 RTMB 快，配對 0.51 倍時間）；精度門檻過；記憶體門檻以同一輪 RTMB 11.73 GB 計是 46%，過，
但以 E49 的 7.9 GB 計是 68%，沒過。門檻沒寫清楚用哪一個 RTMB 峰值，請協調者決定；我傾向用同一輪整個 ML 的 11.73 GB，因為比的是同一件事。

## 6. 在 ELGM、cut 的呼叫方式下會不會出事（全部是推論，沒跑過 ELGM 或 cut）

- 浮點極限停止：ELGM 的格點與重要性抽樣會在離眾數很遠的外層點呼叫 fn，SD 靠近 0 的點比 ML 更常見。
  沒有這個停止判準，每個這種點要 600 次 Hessian；有了只要 3 到 4 步。修法對 ELGM 是必要的，不是只對 TPPCM 有用。
  它回傳的是「到浮點極限的 ψ」，fn 有限值（同 jaba），不是 NaN；ELGM 會把這些點的值當真用，這和 RTMB 版行為一致。
- 逐元素阻尼：ELGM 的遠端格點正是「Hessian 不正定、尺度差很多」的地方。2000 × 20 已驗證它把一個 200 步失敗變成 19 步收斂；
  對其他模式（GRM 的 cut 參數、多維 θ）沒測過。Marquardt 縮放在尺度懸殊時通常比單一純量穩，但它和 jaba 不同，兩個引擎在遠端點可能停在不同的 ψ，
  T2 比後驗動差（門檻 1e-6）時要留意（推論）。
- 只在起點 J 非有限時換起點：格點遠端若 Newton 本身走不下去，現在直接回 NaN，不再三個起點各跑 200 步。
  bayes.R 的 obj_fn 在 rc$fn 不是有限值時退回 obj$fn，NaN 會往上傳；這點和 jaba 一樣，沒有新增風險。
- 暖啟動：memo$psi 是「上一次呼叫」的 ψ̂。ELGM 依格點順序呼叫，相鄰格點不一定相鄰；起點較遠時多走幾步、
  步長被砍，但有線搜尋和阻尼保護。h0（沿用上一個 Hessian）預設關，就是因為遠端格點、移中心（set_centre）後舊 Hessian 可能很差，
  而且在固定中心檢查裡已看到它讓 gr 誤差接近 1e-8（已驗證，見 §5）。
- 收斂判準 |g| < 1e-8 的精度：cut 的 outer_hessian 和 ELGM 的 he 用 gr 的差分。內層停在 |g| ≈ 1e-8 時 gr 有 O(1e-8) 的誤差（已驗證：h0 版 7.8e-9），
  差分步長 1e-4 時，Hessian 誤差約 1e-4。jaba 的 RTMB 版也是同一個判準，風險相同，不是 torch 版新增的。
  建議（推論）：給 gr 用的求解在達到 1e-8 後，用剛算好的新 Hessian 再走一步 Newton（只多一次 grad_psi），把 |g| 壓到 1e-12 左右。
- 移中心：set_centre 清掉 memo$key，但保留 memo$psi，下一次 fn 從舊 ψ̂ 起步；with_centre 結束時還原。和 jaba 相同。
- 分批：批次只改求值順序，不改內層演算法，對 ELGM 的外層點沒有額外假設。ELGM 若用 cores > 1（fork 平行格點），
  torch 在 fork 後的子行程可能卡死（libtorch 執行緒池），還沒測過，是 T2 第一件要驗的事。
- 每個 jt_louis_obj 各自有 memo；ELGM 若在同一個物件上交替兩條鏈或兩組格點，暖啟動會互相干擾（只影響步數，不影響結果）。

## 7. 分叉（TD03，從 jaba a5f2cd6）要一起帶過來的東西

來源：`jt_needs.txt`（codetools 只掃 jt_core.R、jt_louis.R 的函數）加上我人工補 `jt_load.R` 與 `jt_install()` 用到的（*）。

- jaba 內部函數：`eng_par_list`、`sr_unit_info`、`unit_quadrature`；
  *`eng_last_par`、`eng_random_index`、`eng_inner_hessian`（jt_adaptive_obj，engine_tmb.R）；
  *`louis_dispatch`（被 jt_install() 用 assignInNamespace 換掉；正式版要變成後端註冊掛鉤）。
- 模式欄位（前端與 IR）：`model$idx`、`model$ir$layer$transform`、`model$ir$values`、`model$layers`（random、sr、marginalize）、
  `model$make_unit_f()`（codegen 產生的逐單位程式，原型原樣 eval 再換函數）、`model$obj`（TMB Laplace 物件，給聯合眾數與 Hessian）、`model$sr_units`。
- codegen 的命名約定：`.d_*` 密度名稱與參數順序（dtppcm_cols、dpcm_cols、dcatlogit_cols、dordlogit_cols、dnorm、dbern_logit）、
  `.U %*%`、列索引變數 `.iN_i`、`.iN_j`、`ilogit`/`expit`/`pow`。這些由 jt_core.R 的 make_t_dist、t_fun、求值器對上，
  codegen 改名或改參數順序，原型就壞。
- 外層契約（louis_obj 的回傳欄位，jaba 的 adaptive_ml、jaba_ml、louis_warmup、summary 會讀）：fn、gr、env$parList、
  with_centre、set_centre、centre、moment_centre、with_moments、hyper_fit、q_req、n_fallback、jaba_laplace、jaba_hess_compress、
  jaba_louis 清單。分叉時這個契約要寫成文件並加測試。
- 推論：jt_needs.R 沒掃 global 環境的 jt_adaptive_obj，所以 eng_* 三個沒列出；下次重跑 jt_needs.R 要把 jt_load.R 也納入。

## 8. 還沒解決的事

1. h0（沿用上一個 Hessian）預設關：省 Hessian 但讓 gr 誤差接近 1e-8。真正的問題是「停在線性收斂的 |g| ≈ 1e-8」對 gr 不夠準；
   建議試「收斂後用新 Hessian 多走一步」（§6），再決定要不要開 h0。
2. 時間主要在 grad_psi（含線搜尋）和 gr，不在 Hessian；400 × 10 和 RTMB 打平。要再快得從求值器的每運算開銷下手（E46），不是內層演算法。
3. 記憶體門檻的基準要定（11.73 GB 還是 7.9 GB）。若用 7.9 GB，試 16 批（E53：峰值降 0.7 到 1 GB）和刪掉 TMB 的 Laplace 物件。
4. 給 jaba 的建議（我沒動 jaba）：louis.R 443 行 newton_step() 的 `scale <- max(abs(diag(h_psi)), 1)` 改成逐元素 `pmax(abs(diag(h_psi)), 1)`。
   RTMB 版是否真的會停不下來沒重現（dbg_stall_rtmb.log 在前一點就回 NaN，可能是我用 adaptive_obj() 的方式不對），要研究組或 jaba 那邊確認。
5. 所有計時都在負載 4 到 10 的機器上；正式的 T1 數字建議在安靜時段、torch 與 RTMB 同時起跑重測一次。
6. jt_needs.R 沒掃 jt_load.R，清單漏了 eng_* 三個（§7）。
7. 只測了 TPPCM。2PL 隨機題目、GRM 隨機斜率還沒跑，float32 陷阱在 GRM（cut 參數是 0 維？）要再查一次 dtype。

## 9. 勘誤（研究組 TE06 審查之後補，原文不改）

1. 病因：應寫成「最小阻尼 1e-8 × max|H_ii| 在 SD 到下界時等於 1e8」。研究組指出，保留 max 尺度、讓阻尼從絕對值 1e-8 起算（max_abs）也能修好。
   在真實的 2000 × 20 邊界點，max_abs 走 19 步，逐元素走 18 步（dbg_memo_maxabs_fix.log）。
2. 「19 步」是 dbg_stall 那一點的數字。在 ML 裡，同一次求解（第 17 次）是 15 步。
   但下一次求解從 5 步變 14 步：浮點極限停止的 ψ 寫進了暖啟動。這是 bug，已修，見 eng_response_TD05.md 補記 3。
3. 600 步的 4 個點：sigma_a 都在 1e-8，其中 3 個 sigma_b 也在 1e-8。
4. 計時：核 8 和 9、10 和 11 各是同一實體核的兩個執行緒，同時跑每個慢 1.80 倍（研究組實測）。
   - §5 的 2000 × 20 比值不是配對，0.40 不能當證據。研究組校正後約 0.44。正式重測照 TD10（核 8 對核 10），結果在 eng_response_TD05.md 補記 4。
   - 「改阻尼省 21%」站不住，研究組估 5% 到 15%。
5. 記憶體：只看 ML 主體，比值是 59%（最終版 4.75 GB 對 RTMB 8.05 GB）；46% 是因為 RTMB 的 2q 檢查比較重。
6. TD10 重測（2000 × 20，torch 核 8、RTMB 核 10，同時起跑）：torch 322.0 s，RTMB 1135.5 s，nll 差 1.0e-10。
   RTMB 那段時間，兄弟核 11 被另一個對話的 anvl 工作（e2e_a1b.R）占滿，所以比值落在 0.28（未校正）到 0.51（用 1.80 倍全額校正）之間。
   T1 的速度門檻（torch 不比 RTMB 慢）兩端都過。這是速度實驗的收尾（TD11），細節見 eng_response_TD05.md 補記 4。
