# 任務 U3：審查 T1（5028497 重新凍結）與 T2（weights、blavaan、fit$model 重估）（研究組，2026-12-07）

範圍：
- `checks/golden/freeze_5028497.csv`、`freeze_5028497_nopolish.csv`、`lab/jaba_torch/t1_*`、`eng_T2a1.md` §3；
- `checks/golden/elgm_5028497/tppcm400_louis.rds`；
- `tests/testthat/test-torch-control.R`（commit 431559a）。

做法：腳本、log、rds 都在 `lab/research/review/taskU/u3/`。只用核 6、7；沒有改 R/ 和 lab/jaba_torch/。
`jaba_5028497_hpol/` 是快照的複本，只改了 bayes.R 一處（見 §2），不是 jaba 的程式。

標記：「已驗證」是實際跑過或讀到原始碼、log；「推論」是沒有拆開驗證的判斷。

## 0. 結論

1. **E1 重判的數字對得上（已驗證）。** 我從 rds 獨立重算，六列的差和 `t1_e1_rejudge.log` 每一格都一樣。
2. **工程組「剩下的 2e-7 來自 Hessian 取點」的推論成立（已驗證）。**
   - 補步後在新眾數重算 Hessian，torch_c1 對參考值的差從 2.1e-7（log p(y)）、3.4e-7（q975）降到 2.4e-9、3.5e-9，降了約 100 倍。
   - 建議用重算 Hessian 的版本再凍結一次 ELGM 參考值（§2）。
3. **新閘門（TD29）照字面套用，ML 有 101 案沒辦法判（已驗證）。**
   - ML 只在 nlminb 回報 conv ≠ 0 時才補步（`jaba.R:746` 的 `newton_check`）。nlminb 自己收斂的案子不補步，所以「補步被接受」這一條永遠不成立。
   - 我在 jaba 回傳的點上獨立算了 decrement：
     - 非 cut 的 ML 有 66 案能判：43 案 ≤ 1e-5，18 案 > 1e-5，最大 5.7e-4（g347、g348）。這 18 案都 < nu_tol 1e-3，jaba 照樣當收斂。
     - 另有 5 案判不了：3 案是 vi，g323 的 Hessian 不正定，g331 是不可微的 asymmetric_laplace。
   - 這也推翻了 eng_D1.md R2 欄的推論：那一欄寫「TMB 在 93 案都過閘門（decrement 還沒量）」。
4. **g159 標成 gate = fail：合理，但理由要寫對（§1.3）。** 另外 freeze 的 log 只記最後一次補步，所以 g159 的 nu_before 不是第一次補步前的值。
5. **「cut bayes 不用重新凍結」只在很窄的意義下成立（已驗證）。**
   - 黃金表只存 fn 探針（n_par、fn_start、fn_moved），不存後驗摘要。補步不改 fn，所以表看不出差。
   - 但 cut bayes 的輸出確實變了：g285 在 a5f2cd6 與 5028497 兩個快照下，cut_loc_theta 的 mean 與分位數差 8.8e-7。
   - 這個差超過引擎比較的 1e-8。所以只要有比較會拿 cut bayes 的摘要去對 a5f2cd6，就要重新凍結。
6. T2：weights 已修好；blavaan 的測試是靠通用的「需要 quadrature 層」錯誤才通過的，D1 之後會失效。fit$model 重估的 par 差見 §3。

## 1. 重新凍結的參考值：照 TD29 閘門逐一判

TD29 閘門的三條：補步被接受、補步後 decrement ≤ 1e-5、梯度是有限值。conv 只記錄，不用來判斷。

### 1.1 freeze_5028497.csv 本身（已驗證，`u3_check.R`）

- 436 列裡有配適的 147 列（conv 不是 NA）：ML 98、bayes 45、vi 3、其他 1。
- 有補步的 46 列都被接受（n_moved > 0）：
  - 45 列是 bayes。全部的 bayes 案在 ELGM 一定補步（bayes.R:257）。
  - 1 列是 ML，就是 g159。
- 46 列裡，nu_after ≤ 1e-5 的有 45 列。唯一不過的是 g159：nu 7.07e-4。
- 其餘 101 列沒有補步，CSV 裡沒有 decrement 欄位，閘門判不了。原因見 1.2。
- g285 是 cut bayes（42 次補步，41 次接受）。它的 conv 是 NA，所以不在上面的 147 列裡；它記下的 nu_after 是 3.6e-12。

### 1.2 沒有補步的 101 案：獨立算 decrement（已驗證，`u3_gate_ml.R`）

做法：
- 用 5028497 快照重跑每一案，入口和 run_golden.R 相同（`jaba_build_code`）。
- 在 jaba 回傳的 `fit$opt$par` 上，用 jaba 自己的 `outer_hessian` 與 `newton_decrement` 算 decrement。

| 類別 | 案數 | ≤ 1e-5 | > 1e-5 | 判不了 |
|---|---|---|---|---|
| 非 cut 的 ML | 66 | 43 | 18（1.0e-5 到 5.7e-4） | 5（vi 3；g323 的 Hessian 不正定；g331 不可微） |
| test-l4-cut.R | 35 | 23 | 11 | 1 |

非 cut 不過的 18 案：

| decrement | 案 |
|---|---|
| > 1e-4 | g347、g348（5.7e-4，常態肩形 2PL 與 DINA）；g005、g006（1.4e-4）；g014（1.0e-4） |
| 1e-5 到 1e-4 | g332、g190、g191、g327、g328、g339、g340、g336、g338、g015、g016、g210、g319、g330 |

- **cut 那一列不算數。** cut 的配適在 stage 1 固定 ψ，所以完整模式在 cut 的估計值上梯度本來就不是 0。g294 到 g299 的 decrement 是 1 到 4，反映的是 cut，不是沒收斂。cut 案要在各段自己的目標函數上判，我這次沒有做。
- **對 TD29 的建議（擇一，讓使用者決定）：**
  - (a) 閘門改成「最後那一點的 decrement ≤ 1e-5，梯度是有限值」，不管有沒有補步。這樣 101 案可以判，結果是上表：非 cut 的 ML 有 18 案不過。
  - (b) 讓 ML 在 conv = 0 時也補一步。這要改 jaba 的 jaba.R:746，要上游同意。
- 推論：不過的 18 案大多是測試裡的小模式，nlminb 用相對容忍停下。只要引擎比較是在同一個眾數上做（TD22 已經這樣規定），這些案的 fn 比較不受影響。但凡是比較 par 的檢核（例如 D1 的 R2 寫「par 絕對差 ≤ 1e-5」），這 18 案會讓門檻顯得太緊。

### 1.3 g159

- 測試名稱：「diverging adaptive rounds fall back to the fixed grid and name the running parameters」。這是一條刻意讓適應性輪次發散的路徑測試。
- 補步了 2 次，接受 1 次。log 記下的 nu 7.07e-4 → 7.07e-4 是第二次補步（沒被接受）的值，不是第一次補步之前的值（freeze 腳本只留最後一筆）。
- 補步改變了它的探針：對 a5f2cd6 的相對差 1.5e-3，對 jaba 自己在 5028497 重錄的 golden.csv 差 0。
- **判斷：標 gate = fail 合理，理由要寫對。**
  - 理由不是「補步失敗」，而是：這一案的最後一點在後備的固定格點上，離那個目標函數的眾數還有 7e-4 SE。
  - 它測的是行為（會不會退回固定格點、訊息有沒有點名參數），不是數值。所以要從引擎數值比較裡排除，只保留行為檢核。
- 建議：freeze 腳本改成記錄每一次補步的 nu_before／nu_after，或至少記下最大值。g285 有 42 次補步，現在也只看得到最後一次。

### 1.4 cut bayes 要不要重新凍結（已驗證，`u3_cutbayes.R`）

- cut bayes 每一個抽樣都跑一次 ELGM，所以每一次都會補步。
- 同一個 case（相同引數、相同 .Random.seed）在兩個快照下各跑一次，比較後驗摘要：

| 案 | 類別 | log p(y) 差 | 摘要最大差 |
|---|---|---|---|
| g243 | bayes（cut 檔裡的 ELGM） | 2.7e-9 | 4.6e-8（q975）；眾數差 1.2e-6 |
| g244 | bayes | 0 | 5e-16 |
| g285 | cut bayes | — | 8.8e-7（cut_loc_theta 的 mean 和各分位數一起移；beta 與兩個 SD 不變） |

- 判斷：
  - 如果「參考值」指黃金表的 fn 探針，cut bayes 不用重新凍結，因為探針不受補步影響。
  - 如果有任何檢核拿 cut bayes 的後驗摘要去對 a5f2cd6，就要重新凍結：8.8e-7 遠大於 1e-8。B 對 L2s 的比較就是這種檢核。
- 推論：g285 只有 cut_loc_theta 整體平移、SD 不變。這像是 stage 1 的眾數移了（補步把 ψ̂ 的中心往前推了一步），平移再傳到每個抽樣。沒有拆開驗證。

## 2. 2e-7 的來源：補步後重算 Hessian（已驗證）

做法：
- 複製 5028497 快照到 `u3/jaba_5028497_hpol/`，只在 bayes.R 補步被接受之後加兩行：在新眾數重算 `hess_classify(-prep$ff$he(opt$par), …)` 與 `hess`。
- 用工程組的 `t1_elgm_ref.R` 原樣重跑（相同的模式、資料、set.seed(11)），結果存成 `tppcm400_louis_hpol.rds`。
- 補步本身完全相同：nu 1.2e-4 → 1.3e-9，步長 1.2e-5。

和各版本的最大絕對差：

| 比較 | 參考值 | log p(y) | 平均 | SD | q025 | q975 | 眾數 |
|---|---|---|---|---|---|---|---|
| torch_c1 | 5028497（工程組） | 2.1e-7 | 7.1e-8 | 7.7e-8 | 1.3e-7 | 3.4e-7 | 1.7e-8 |
| torch_c1 | **hpol** | **2.4e-9** | **8.4e-10** | **8.0e-10** | **2.0e-9** | **3.5e-9** | 1.7e-8 |
| torch_c2 | hpol | 3.7e-10 | 1.1e-10 | 1.6e-10 | 6.1e-10 | 7.3e-10 | 2.1e-9 |
| torch_tol12 | hpol | 1.3e-8 | 3.1e-9 | 4.0e-9 | 1.5e-8 | 1.6e-8 | 6.5e-8 |
| a5f2cd6 參考值 | hpol | 8.9e-9 | 7.0e-9 | 4.5e-9 | 2.2e-8 | 2.5e-8 | 1.4e-7 |
| 分叉版 louis_c1 | hpol | 3.2e-7 | 6.0e-7 | 2.7e-7 | 1.6e-6 | 2.0e-6 | 1.2e-5 |
| 5028497 參考值 | hpol | 2.1e-7 | 7.2e-8 | 7.6e-8 | 1.3e-7 | 3.4e-7 | 0 |

判斷：
- **推論成立。** 眾數完全相同（差 0），只換了 Hessian 的取點，torch 對參考值的差就降了約 100 倍。
- 用 hpol 當參考值時，E1 原本的預測（log p(y) < 1e-8；平均、分位數 < 1e-7）對 torch_c1、c1b、c2 全部成立。torch_tol12 的 log p(y) 是 1.3e-8，略超過。
- a5f2cd6 參考值（Hessian 在它自己的停點上算）和 hpol 只差 ≤ 2.5e-8。所以 5028497 參考值反而是三個裡最不一致的：它的格點中心在補步後的眾數，尺度卻用補步前那一點的 Hessian。
- 成本只量了一次：hpol 的 ELGM 用 627 秒，5028497 是 499 秒，多 26%，沒有拆開看多在哪裡（推論：多一次外層 Hessian）。

**建議（給使用者決定）：**
1. ELGM 參考值改用「補步後重算 Hessian」的版本再凍結一次。
   - `tppcm400_louis_hpol.rds` 可以直接當候選，但它來自研究組改過的快照。正式版應由工程組在上游修 bayes.R 之後重錄。
2. 請 jaba 上游在 bayes.R 的補步被接受後重算 Hessian。如果嫌貴，至少在步長相對 SE 超過某個量（例如 1e-6）時才重算。
3. 若不改上游，E1 這類比較的門檻就要寫成 1e-6（現在的 kill 門檻），不能用 1e-8。原因要寫明：參考值本身的格點尺度帶了 2e-7 的誤差。

## 3. T2 抽查

### 3.1 weights（已驗證，讀 commit 431559a 的程式與測試）

- `ml_one()` 第一行就是 `torch_needs_quadrature(model, control, "jaba_ml", weights)`（R/jaba.R:732），在 weights 與 blavaan 提早 return 之前。
- weights 不是 NULL 而且指定 torch，就報「does not support `weights`」。單位權重也報錯，測試有涵蓋。
- 沒有 Laplace 層的模式，weights 加 torch 照原路走：測試確認 par 逐位相同。這符合 TD-P 第 3 項。
- `multi_start_ml` 每個起點都經過 `ml_one()`，所以也被擋住（讀碼，推論為成立）。
- 我原先的 TE18 B 點可以關掉。

### 3.2 blavaan（已驗證：讀測試；推論：D1 之後的行為）

- 測試期望的錯誤訊息是「needs an adaptive quadrature」。這是「純 Laplace 模式不能用 torch」的通用錯誤，不是專門針對 blavaan 兩步起點的檢查。
- `torch_needs_quadrature()` 裡只有 weights 的專門分支，沒有 blavaan 的。
- **漏洞（推論）：** D1 讓純 Laplace 模式能用 torch 之後，通用錯誤就不會再出現。這時 blavaan 的模式又會走到 `blavaan_two_stage()`。那一段會不會默默用 TMB，取決於 D1 的掛鉤放在兩步起點之前還是之後。
- 建議：
  - 在 `torch_needs_quadrature()` 加 blavaan（`source$type == "blavaan"` 且 rho_tab 非空）的專門分支，或在 D1 裡明確支援；
  - 測試改成比對專門的訊息，D1 合併時才會抓到。

### 3.3 fit$model 重估的 par 差 1e-5（`u3_t2_refit.R`）

做法：
- 設定和 test-torch-control.R 相同：TPPCM 80 × 5，torch chunks = 2。
- 三個配適：
  - fr：新建後配適；
  - fa：從 torch 配適的 fit$model 重估；
  - fb：從 fr 的 fit$model 重估。
- 每個配適都算 decrement。兩點的距離用 SE 單位 √(δᵀHδ)，H 取在 fr。
- 跑了一次（已驗證）：

| 引擎 | ν(fr) | ν(fa) | ν(fb) | max\|par 差\| fa−fb | SE 距離 fa−fb | SE 距離 fa−fr | nll 差 fa−fb |
|---|---|---|---|---|---|---|---|
| tmb | 4.2e-5 | 2.0e-6 | 4.6e-5 | 1.1e-5 | 4.5e-5 | 4.2e-5 | 1.3e-9 |
| louis | 8.9e-7 | 6.0e-5 | 6.0e-5 | 4e-9 | 2e-8 | 6.0e-5 | 2e-13 |

判斷：
- **1e-5 的 par 差不是暖啟動本身造成的，是 nlminb 在 decrement 約 4e-5 到 6e-5 就停了。** 暖啟動只決定停在哪一個「差不多的點」。
  - 例如 tmb：fa 停在 2e-6，fb 停在 4.6e-5，兩點相距 4.5e-5 SE，大約就是兩個 ν 的和。
  - 照 TD29 的 1e-5 閘門，這次 tmb 的 fr、fb 和 louis 的 fa、fb 都不過。
- **1e-4 的絕對 par 門檻：當回歸測試可以接受，但量錯了東西。**
  - 絕對 par 差依參數的尺度而定。同一個 1e-4，放到 SE 很小的參數上可能是好幾個 SE。
  - 建議改成：兩個配適各自補步到 ν ≤ 1e-5（或至少記下 ν），再要求 SE 距離 ≤ ν_a + ν_b + 1e-6。nll 門檻 1e-8 照舊。
- 測試註解記的 nll 差是 1.4e-12，我這次量到 1.3e-9。兩者都在 1e-8 之內，但差了三個數量級，表示停點不穩定，正好佐證上一點。沒有重複跑來估變異。
- 這一點和 §1.2 是同一件事：ML 在 nlminb 自己回報收斂時不補步，所以停點只定到 1e-5 到 1e-4 SE。
