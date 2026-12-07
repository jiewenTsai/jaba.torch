# golden 模式搬到 jaba.torch（任務 C）

研究組，2026-12-07。來源是 jaba commit a5f2cd6。

## 1. 做法與理由

### 1.1 為什麼用「重跑測試、攔截 jaba() 呼叫」，不是手抄模式

golden.csv 的 427 列都沒有帶模式。模式寫在 `tests/testthat/` 的 61 個測試檔裡，資料多在測試裡當場模擬，有些靠 `set.seed`，有些沒設種子、靠 golden.R 在每個測試開頭設的 `set.seed(20261205)`。手抄有三個風險：
- 抄錯；
- 漏掉測試裡前面幾行對資料的處理；
- 種子狀態不同。

所以照 golden.R 的做法重跑一次 a5f2cd6 的測試組，只多做一件事：在 `jaba()` 的包裝裡，把這次呼叫**已求值的引數**（模式物件或 BUGS 碼、資料、常數、起始值、其他設定）和**呼叫前的 `.Random.seed`** 存成一個 rds，並當場算 golden 的兩個點（自我核對）。這樣抽出的案例：
- 引數就是 jaba() 實際收到的東西，不經過人工轉寫；
- 種子是呼叫當下的狀態，jaba() 內部若用到亂數也能重現；
- 和測試的其他程式碼脫鉤，可以單獨重跑。

做法細節：
- a5f2cd6 的樹用 `git archive a5f2cd6` 唯讀匯出到暫存區，沒有碰 jaba 的 worktree，也沒有用工作樹裡未提交的 golden.R。
- golden.csv 用 `git show a5f2cd6:bench/golden/golden.csv` 取出，存成 `checks/golden/golden_a5f2cd6.csv`。

### 1.2 為什麼是「registry 加每案一個 rds」

- 每案一個 rds：資料是 R 物件（矩陣、list、jaba_dsl 物件、BUGS 的 language 物件），寫成 R 腳本要 `dput`，大資料會很長，language 物件也容易出錯。rds 原樣保存。
- registry.csv：一列一案，放參考值、標籤、重跑方式。runner 和人都只看這張表，要加欄位（例如之後凍結的 ML 參考值）只動這張表。
- 缺點：rds 不好讀。要看某一案的模式，用 `readRDS(...)$args[[1]]`。這點在 §7 的待辦裡。

## 2. 產出

| 路徑 | 內容 |
|---|---|
| `checks/golden/golden_a5f2cd6.csv` | `git show a5f2cd6:bench/golden/golden.csv` 原樣（427 列） |
| `checks/golden/cases/gNNN.rds`（427 個）、`xNNN.rds`（9 個） | 一案一檔：`args`（jaba() 收到的引數）、`seed`（呼叫前的 `.Random.seed`）、`reference`（n_par、fn_start、fn_moved、來源）、`file`/`test`/`call`、`source_commit = "a5f2cd6"`。共約 90 MB |
| `checks/golden/registry.csv` | 一列一案：參考值、`ref_source`、`replay`、標籤（§4） |
| `checks/golden/tools/capture.R` | 重跑測試組、攔截 jaba()（cwd = a5f2cd6 快照） |
| `checks/golden/tools/build_registry.R` | 合併 golden.csv、capture、E50 掃描、E51 結構清點，產生 registry 與 cases |
| `checks/run_golden.R` | runner 草稿（§3） |
| `checks/golden/capture/` | capture 的原始輸出（raw rds、capture_p1/p2.csv）。build_registry 重跑要用；確認 cases 沒問題後可以刪 |
| `checks/golden/selfcheck_*.log`、`result_*.csv`、`smoke_torch.log` | 自我驗證的紀錄 |

- **xNNN**：capture 抓到 436 次呼叫，golden.csv 只有 427 列。多的 9 次都在 `test-l3-louis.R`，是 golden.csv 錄製之後才加的測試。
  - 這 9 案的參考值暫用 capture 在 a5f2cd6 上當場算的值，`ref_source` 標「capture a5f2cd6 (not in golden.csv)」，不算正式 golden。
  - 它們是 louis 的測試，和 torch 最相關，所以保留。

重跑方式（`replay` 欄）：
- `fit`（147 案）：原呼叫有 `method`，或是 cut 模式，整個照跑，和 golden.R 記錄時相同。
  - 一開始我把所有呼叫都改成只建模，g193 就差了 0.18：`method = "ml"` 會改掉 `model$obj`（3 維格點），而 golden 記的是配適後的 `model$obj`。改成照跑之後就對了。
- `build`（289 案）：只建模。

## 3. 自我驗證（已驗證，實際跑過）

capture 當場算的值對 golden.csv（436 案，其中 427 案有 golden 值）：
- 429 案在 1e-10 以內；436 案全部在 1e-8 以內。
- 差 1e-10 到 3.4e-10 的 7 案，都是有 Laplace 層的模式，而且都在第二個點 fn_moved：
  - g232、g234、g240、g242（test-l4-cut.R）；
  - g300（巢狀求積）；
  - g342、g343（test-l4-dsl-psychometric.R 的 GRM、GPCM 對 mirt）。
- 同一個 a5f2cd6、同一台機器、RTMB 對 RTMB，只因為 TMB 內層 Newton 的起點（上一次呼叫留下的 last.par）不同。

runner 在新行程重跑（JABA_SRC = a5f2cd6 匯出的樹，taskset -c 6/7，單執行緒）：
- 跨檔分層抽樣 20 案（`n:20`，種子 20261207）：20/20 在 1e-10 內過，最大相對差 3.5e-15。`selfcheck_rtmb_n20.log`。
- g193 加 9 個 xNNN：10/10 過。`selfcheck_rtmb_louis.log`。

**對 design.md §6 門檻的影響**：
- fn 相對差 1e-10 對**有 Laplace 層**的模式太嚴：RTMB 對自己都會有 1.6%（7/427）不過。
- golden.R 自己用的門檻是 1e-8。
- 建議：
  - 沒有 Laplace 層的模式用 1e-10；
  - 有 Laplace 層的用 1e-8。
  - 或者兩邊都把內層容忍度收緊到 1e-12 再用 1e-10。
- 這和 research_T1.md §2.1 對 gr 門檻的意見同一個原因：比的是內層容忍度，不是實作差異。

## 4. 標籤（registry.csv）

| 欄位 | 來源 | 說明 |
|---|---|---|
| `mplus` | `build_registry.R` 的 `mplus_of()`，依測試名稱、密度、層自動判斷 | 對應 research_T1.md §4 的 M1 到 M19，另有「MOD（cut/SAM）」和「其他」。**要人工複查**：規則用關鍵字，縮寫區分大小寫並要求字界（第一版把 same 判成 SAM、delta 判成 LTA，已修） |
| `lap_class` | E51 `lab/research/audit/audit.csv` 的 `class_final`（快照 02d8fbf） | C0 286、C1 136、C3 3、對不上 2 |
| `psych` | 同上 | E51 的心理計量判斷 |
| `torch_scan` | E50 `lab/research/s2/scan_golden.csv`（較舊快照） | ok 317、scatter_ok 44、marginalize 26、cdf 12、row_loop 12、mvn 8、level_recursion 6、沒掃到 2 |
| `methods` | 自動 | ML 都有；ELGM 給 n_par ≤ 10（jaba_aghq 的 k^d ≤ 1e5，k = 3）；cut、SAM（global，只給 SEM/CFA 類的 cut）；SMI 標「未實作」（jaba 沒有） |
| `sr`、`random`、`marginalize`、`bayes`、`is_cut` | capture 當場從建好的模式讀 | 層的結構 |

自動分類的分布（436 案）：

| 類別 | 案數 |
|---|---|
| 其他（非 Mplus 心理計量類） | 190 |
| MOD（cut/SAM），全部在 test-l4-cut.R | 83 |
| M2 | 75 |
| M8 | 20 |
| M1 | 17 |
| M14 | 16 |
| M16 | 12 |
| M9 | 5 |
| M10、M15、M5 | 各 2 |
| M4、M7、M18 | 各 1 |

- 這也說明 golden 是測試組，不是心理計量用法的樣本：M4（MIRT）、M5（多群組）、M7（ESEM）、M12（成長）、M11（LTA）幾乎沒有。
- 所以 research_T1.md §5 建議 T4 改用 Mplus 清單當分母。golden 補不到的類別要從 bench/books 或新寫案例補（§6）。

## 5. torch 能比的有多少，以及一個設計問題

- 原型能接的結構（一個求積變數、有 Laplace 層、沒有邊際化），436 案裡只有 **24 案**，而且還沒算「只接受 identity 變換」。
- torch 模式的冒煙測試（`smoke_torch.log`）：
  - x003、x005（jaba 自己的 louis 測試）都因為 `.tr_log`（log 變換）被拒絕；
  - g384（2PL、沒有 Laplace 層）在原型裡直接出錯。
- 依這組資料，「非 identity 變換」是最優先的零件。這和 research_T1.md §4 的排序一致。

**設計問題（研究組的判斷，推論）**：
- golden 的值是 RTMB **建模物件** `model$obj` 的 fn。依模式不同，那是：
  - 沒有潛在層的聯合目標函數（164 案沒有 sr 也沒有 Laplace）；
  - SR 固定格點（`sr_grid = seq(-7, 7, 0.2)`）；
  - TMB 的 Laplace。
- 原型只換掉 `louis_dispatch()`，也就是 `adaptive_ml()` 用的適應求積物件，它的值和 `model$obj` 是不同的近似。所以：
  1. 要讓 torch 直接對 golden，jaba.torch 要提供 `model$obj` 的 torch 版（至少是沒有潛在層的聯合目標函數，加上 SR 固定格點）。
     - 第一種最簡單，而且 164 案馬上能比。這是「前端、IR 與基本函數對不對」最直接的檢核，和 louis 無關。
  2. louis 的比對要第二層參考：同一點、同一中心的 RTMB louis 物件。`run_golden.R` 的 torch 模式就是這樣寫的（草稿，還沒有一案跑通）。
- 建議 jaba.torch 把這兩層分清楚：
  - L4a「聯合目標函數」對 golden；
  - L4b「louis」對 RTMB louis。

## 6. 第二層參考：要不要凍結 ML 估計值

**建議要**，但分兩步，而且先問使用者。

理由：
- fn 在兩點相同，不代表 ML 停在同一點。research_T1.md §0.1 就是例子：torch 在 σ 小時回 NaN，RTMB 回有限值，外層路徑會不同。
- 第二層參考要記：nll、par、SE、收斂碼、quad_check、內層失敗次數。

時間估計（**還沒跑**，依 capture 的計時推）：
- 147 個 `fit` 案：capture 裡這些呼叫（含配適）共 313 秒，中位數 0.4 秒，最長 50 秒（g293 cut、g325 dissertation）。再加 SE（`summary()`，依 E48 約同量級）約 5 到 10 分鐘。
- 289 個 `build` 案：建模共 64 秒，中位數 0.03 秒。ML 若是建模的 10 到 30 倍，再加 SE，約 15 到 40 分鐘。其中有些是只為了測錯誤訊息或貝氏設定的模式，ML 會失敗，要記成「ML 不適用」。
- 合計：單核約 25 到 50 分鐘，兩核（taskset -c 6-7）約 15 到 30 分鐘。
- 建議先跑 20 案的試跑（同 §3 的抽樣），量實際的倍數再決定全跑。

books 和 bench：
- bench/books 共 39 個腳本：
  - 資料從 `lab20260928_session03/bayes_books_rtmb/data/` 讀；
  - 有幾個很重（d07_cfa_3level_cat 一次 1637 秒，kp08 建模記憶體不足，見 E51）。
  - 這次沒有搬。
- 它們補的正是 golden 缺的 Mplus 類：
  - d03_bsem_crossload、d05_approx_mi：M6；
  - d07_cfa_3level_cat：M14 加 M2；
  - d10_lgmm：M13；
  - kp07_multilevel、kp07_pisa_grm_school：M14；
  - kp08_cfa_grm：M1、M4；
  - kp08_lca：M8；
  - x01_verbagg_crossed：M15；
  - x02_2pl_item_sweep：M2；
  - b06_ordinal、k23_ordinal、r12_trolley：M2 序位。
- 建議用同一個 capture 方法，攔截腳本裡的 jaba() 呼叫。資料檔要一起複製進 `checks/books/`（大小未量）。重的幾個只存模式和資料，不在 runner 預設跑。
- bench/elgm（eight schools、GLMM、2PL d = 16 的 ELGM 格點與計時）和 bench/modular（cut 的 SE 覆蓋率模擬）是 ELGM 和 cut 的**方法層**參考，不是單點 fn。適合 T2 與 cut 的檢核。
  - grids.csv、timing.csv 已有凍結數字，可以直接當 T2 的參考；
  - modular 的覆蓋率模擬很重（REPS 500），只挑 `known_psi_se.R`（5 核約 1 分鐘）一類小的。

## 7. 限制與待辦

- registry 的 `mplus` 是關鍵字規則，沒人工複查。「其他」190 案裡可能還有心理計量模式。
- `lap_class` 與 `torch_scan` 來自較舊的快照，用 file/test/call 對。測試在快照之間若改了呼叫順序就會對錯，對不上的已標出（2 案）。
- 案例檔依賴 a5f2cd6 的程式碼。
  - 快照現在放在 scratchpad（`/tmp/claude-1000/s/212431275679/scratchpad/jaba_a5f2cd6`），會被清掉。
  - 工程組照 TD03 從 a5f2cd6 分叉前端時，要把那棵樹放到 jaba.torch 底下，JABA_SRC 改指那裡。
- rds 裡的 jaba_dsl 物件帶著 a5f2cd6 的類別結構。jaba.torch 的前端分叉之後若改了 DSL 物件，舊 rds 要靠 jaba.torch 的前端讀得懂。這是用 rds 的代價。
  - 替代：再存一份 `deparse()` 的模式文字。
- runner 的 torch 模式是草稿，0 案跑通（原型的限制）。

## 8. 任務 D：ML 參考值試跑 20 案（已驗證，實際跑過，2026-12-07）

設定：
- 腳本：`checks/golden/tools/ml_ref.R`。輸出在 `checks/golden/ml_ref/`：`run1/`、`run2/`、`run3_reverse/`，各有每案的 rds 和 `summary.csv`，另有 `VERSION`。
- jaba a5f2cd6，R 4.5.3，RTMB 2.0，TMB 1.9.25，單執行緒 BLAS。
- 每案的呼叫方式：
  - `method` 一律改成 `"ml"`；
  - 原本給貝氏方法的估計設定拿掉；
  - x003 加 `control = list(laplace_engine = "louis")`，確認走的是 louis（結果的 engine 欄是 louis）。

挑選的 20 案（涵蓋 13 個 Mplus 類別和 3 種 Laplace 結構）：

| 類別 | 案例 |
|---|---|
| M1 | g008（C1，三因子 CFA）、g014（C1，sleepstudy） |
| M2 | g001（2PL）、g342（GRM/GPCM）、x003（C1，**louis**） |
| M4 | g041（二維單位） |
| M5 | g378（MNLFA）、g323（HGRM DIF） |
| M7 | g349（C1，EFA） |
| M8 | g035（**邊際化**，LCA） |
| M9 | g003（邊際化） |
| M10 | g328（邊際化加求積，混合 Rasch） |
| M14 | g190、g040（C1，三層） |
| M15 | g330（C3，CCREM） |
| M16 | g320（Weibull 設限）、g230（Cox） |
| M18 | g007（C3，ARMA） |
| MOD | g235（cut 對 lavaan::sam） |
| 其他 | g015（C1，Seeds） |

結構分布：C0 10 案、C1 8 案、C3 2 案。

結果：
- 20/20 配適完成，沒有錯誤。
- 兩案收斂碼為 1：g035（LCA）、g040（三層）。
- 四案有部分 SE 不是有限值：g041 2/10、g323 6/42、g035 5/14、g040 8/8。這是參考值的一部分（torch 版要重現同樣的狀態），不是失敗。
- 時間：配適共 76.8 秒、SE 共 8.0 秒，平均每案 4.2 秒。最長的是 g040（29.3 + 0.3 秒）和 g323（10.5 秒）。
- 峰值記憶體：0.39 到 1.19 GB（VmHWM，每案前歸零；含行程本身約 0.4 到 0.6 GB 的常駐量）。

重跑比對：
- run1 對 run2（兩個新行程同時跑，同順序）：20/20 的 nll、par、SE **逐位元相同**。
- run1 對 run3_reverse（反向順序）：20/20 也**逐位元相同**。
- 所以在 ML 這條路徑上，同一台機器、同一版本的重跑沒有變異。這和 §3 的 fn_moved 差 3.4e-10 不同：那是測試組裡同一個 R 物件被連續呼叫，留下的內層起點不同；ML 每案從頭建模，沒有這個狀態。

**容忍度的建議**：重跑變異是 0，不能用來校準容忍度，所以分兩種用途。
- RTMB 對 RTMB 的回歸檢查（jaba 改版後）：nll 相對差 ≤ 1e-12，par 與 SE 相對差 ≤ 1e-10。實際上可以要求逐位元相同，但跨機器或跨 BLAS 會有捨入差，所以留一點餘地（推論）。
- torch 對 RTMB：容忍度要由收斂容忍度推，不是由重跑推。
  - 外層 nlminb 停止時，參數誤差約 SE × sqrt(rel.tol)；內層是 1e-8。
  - 建議沿用 research_T1.md §2.2：|Δnll| ≤ 1e-6、|Δpar| ≤ 1e-3 × SE、SE 相對差 ≤ 1e-3、收斂碼相同、非有限 SE 的位置相同。
  - 要校準可以做一個便宜的實驗（推論，還沒做）：同一案在 RTMB 上從起點 + 1e-3 起跑，看 par 和 nll 的差。這就是「同一引擎、不同路徑」的差，torch 不應該比它大。

**全部 436 案的時間估計（沒有開跑）**：
- 20 案平均每案 4.2 秒（配適 + SE），單核換算 436 案約 30 分鐘。
- 這 20 案偏向有 `method` 的案例（13/20），而且尾巴很重：build 案從建模到 ML 的倍數從 1 倍到 700 倍（g040：建模 0.04 秒，ML 29.6 秒）。capture 裡也有 g293（50 秒）、g325（47 秒）、g226（建模就 38 秒）這幾個重的。
- 估計範圍：單核 30 到 60 分鐘，兩核（taskset -c 6-7）15 到 35 分鐘。記憶體不是問題，最大 1.2 GB。
- 建議全跑時每案加 `setTimeLimit(elapsed = 600)`，超時記成「ML 逾時」，不讓一案卡住全部。另外有些案例只是為了測錯誤訊息或設定，ML 可能會失敗（比例是推論，估 10 到 20%，這 20 案裡是 0），記成「ML 不適用」，不算錯。

## 9. 任務 E：ML 參考值全跑與校準（已驗證，實際跑過，2026-12-07）

### 9.1 全跑 436 案

- 輸出：`checks/golden/ml_ref/full/`，每案一個 rds；`summary.csv` 由 rds 重建（`tools/ml_ref_summarize.R full`）。VERSION 已更新。
- 設定：兩核（taskset -c 6 和 7，各跑 registry 的一半），每案 `setTimeLimit(elapsed = 600)`，可以續跑（已有 rds 的案例跳過）。
- 時間：牆鐘 6 分 53 秒（16:42:52 到 16:49:45）。CPU 合計是配適 562 秒加 SE 93 秒。
  - 比 §8 的預估（兩核 15 到 35 分鐘）快很多：只建模的案例大多很小，尾巴只有幾案 30 到 55 秒（g325、g226、g225、g293、g191、g040）。
  - 沒有案例逾時。
  - 峰值最大 6.66 GB，是 g226（test-l4-casewise.R）；其次 g225 6.57 GB、g293 3.92 GB。
- 結果：432 案有參考值，4 案不適用。
  - 有參考值的 432 案裡，收斂碼為 1 的有 6 案，有部分 SE 不是有限值的有 65 案。這些都照原樣存，當作參考的一部分。
- 不適用的 4 案：

| 原因 | 案例 | 性質 |
|---|---|---|
| 模式宣告了 `vi()`，jaba 拒絕用 ML | g022 | 真正不適用 |
| 模式引數是暫存檔路徑，檔案已經不在 | g073 | capture 的限制，案例不獨立 |
| 測試裡用 `jaba_register()` 註冊的函數（sq_plus）或分配（dreadonly）沒有存下 | g154、g202 | 同上 |

- 後 3 案在 runner 的 golden 重建也會失敗。要修 capture：存檔案內容，以及 jaba 的註冊表狀態。

**我自己的錯誤（已修）**：第一輪有 9 案不適用，其中 5 案是 `ml_ref.R` 和 `run_golden.R` 的同一個 bug：
- 引數 list 完全沒有名字時，`names(a)` 是 NULL，沒有名字的模式引數被丟掉。
- 修正後重跑這 9 案，5 案就有參考值了。
- §3 的 runner 自我驗證剛好沒抽到這類案例，所以當時沒發現。

### 9.2 校準：同一引擎、起點平移 1e-3

做法：
- 先只建模取 `obj$par`，再用 `start = par + 1e-3` 跑 ML，和 full 比。
- 20 案：`ml_ref/calib20_shift1e-3/`，和 run1 比。
- 全部：`ml_ref/calib_full_shift1e-3/`，和 full 比，兩核，牆鐘 7 分 49 秒。
- 每案的分類寫在 `ml_ref/stability.csv`。

結果（436 案）：

| 分類 | 案數 | 用什麼門檻 |
|---|---|---|
| 穩定 | 381 | 標準門檻 |
| 穩定（平移沒有效果，結果逐位元相同） | 14 | 標準門檻 |
| 不穩定（超過門檻） | 27 | 只比 nll |
| 不穩定（收斂碼不同） | 3 | 只比 nll |
| 參考值本身不適用 | 4 | 不比 |
| 校準不適用 | 7 | 不比 |

- 「校準不適用」的 7 案：參考值有，但 cut 模式不接受單一的起點向量。

穩定的 381 案，兩個起點之間的差：

| 量 | 中位數 | 95% | 99% | 最大 |
|---|---|---|---|---|
| \|Δnll\| | 4.4e-12 | 1.1e-08 | 1.7e-07 | 8.9e-07 |
| \|Δpar\| / SE | 1.3e-06 | 2.2e-05 | 9.9e-05 | 4.1e-04 |
| SE 相對差 | 3.4e-08 | 8.8e-06 | 3.6e-05 | 1.2e-04 |

不穩定的 30 案分三種：
1. **不同的局部最佳**（|Δnll| > 1e-2），6 案：
   - g390、g391：LCA，Δnll 285；
   - g030：2.7；
   - g187：1.4；
   - g035、g040：參考值本身收斂碼為 1。
2. **nll 相同、par 差約 1 SE**，3 案：g237、g288、g292（cut）。Δnll 3.6e-12，所以是平坦或不可辨識的方向。
3. **近平坦或收斂慢**，21 案。例如 eight schools 類的 g153、g170 到 g174：τ 在 0 附近，Δnll 1.2e-6，Δpar 0.086 SE。另有幾個 M2、M8 的 Δnll 在 1e-5 到 6e-4。

### 9.3 對 torch 對 RTMB 門檻的建議

原提議是 |Δnll| ≤ 1e-6、|Δpar| ≤ 1e-3 × SE、SE 相對差 ≤ 1e-3。

- **對穩定的 395 案，維持不改。**
  - 同一引擎換起點的最大差，比門檻小：nll 小 1.1 倍（8.9e-07 對 1e-6）、par 小 2.4 倍、SE 小 8 倍。
  - 99 百分位：nll 小 6 倍、par 小 10 倍、SE 小 28 倍。
  - 這表示門檻大約落在「RTMB 自己換個起點會有的差」的上緣。
  - nll 的餘裕最小。若 torch 版有系統性的小差異（例如 research_T1.md §1.2 G1 的伴隨梯度寫法），可能剛好碰到 1e-6。
  - 可以考慮放寬到 |Δnll| ≤ 1e-6 × max(1, |nll| / 1000)。這是推論，等 torch 實測再決定。
- **對不穩定的 30 案，改規則。**
  - 這些案例 RTMB 換個起點就會超過門檻，所以 torch 超過不代表錯。
  - 規則改成：torch 的 nll ≤ max(兩次 RTMB 的 nll) + 1e-6，也就是不能比 RTMB 較差的那一次還差。par 和 SE 不比。
  - 標在 `stability.csv` 的 ml_tol 欄。
- **補一條**：收斂碼相同，而且非有限 SE 的位置相同。
  - 這條只對穩定案例要求。不穩定案例裡有 3 案，RTMB 自己換起點收斂碼就不同。
