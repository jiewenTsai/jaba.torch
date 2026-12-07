# T2a-1：ELGM 逐點在 torch 上跑（工程組，2026-12-07，TD12 第 3 步）

這份分兩段。§1 是跑之前寫的預測與 kill 門檻，commit 之後不改；§2 起是結果，跑完才寫。

## 0. 設定

- 程式：jaba.torch，TD12 commit 713b3fe 之後的 R/（torch 核心已搬進套件；`control = list(laplace_engine = "torch", torch = list(chunks = 4))`）。
- 模式：TPPCM 400 × 10，`jaba(m, data = dat, bayes = TRUE)`。資料生成和研究組 `prepG/elgm_ref.R` 的 `tppcm(400, 10)` 相同。
  - 外層 d = 6，product 格點 k = 3，共 729 點。
  - 每案先 `set.seed(11)`，再呼叫 `jaba_elgm(model, control = ...)`，其餘用預設。
- 參考值：
  - 研究組的 `prepG/elgm_ref/tppcm400_louis.rds`（jaba a5f2cd6，強制 louis，646 秒）。
  - 我另外在分叉版上跑一份 RTMB louis（同一個核、同一份程式碼，只差引擎）。原因：分叉版的 louis.R 換過阻尼（37b16fb），和 a5f2cd6 不同。
    兩份參考值如果互相差到 1e-8 以上，torch 的差異就要對分叉版那份判。
- 核心：計時只用邏輯核 8，同一個實體核的 9 空著。核 10 上一直有別人的工作（anvl 的 e2e_a1b.R），所以 10 不用來計時。
  只看數值、不計時的工作（cores = 2、laplace_is、層 C）等計時的跑完，再放到 8、9。
- 已知（已驗證，跑之前）：
  - 研究組表 2.2 寫「tppcm400 在 auto 下走 TMB」，我認為不成立，理由有兩個：
    - 兩份 rds 的 log p(y) 與後驗摘要逐位相同（-4844.580964330649）。
    - 讀碼：bayes = TRUE 時 `louis_dispatch()` 不看 lse 磁帶；ψ 有 60 個元素而且稠密，所以 auto 會選 louis。
  - rds 裡的引擎欄位寫 "laplace"，因為 louis 物件也帶 `jaba_laplace = TRUE`，這一欄分不出 louis 和 TMB。
  - 這一條是推論（讀碼加數字相同），沒有另外跑。

## 1. 預測與 kill（跑之前寫，不改）

| 編號 | 預測 | kill |
|---|---|---|
| E1（P-T2-1） | torch 對 RTMB louis 的 log p(y) 差 < 1e-8。後驗平均、分位數差 < 1e-7，SD 差 < 1e-6。SD 最大，因為眾數的 Hessian 是對 gr 做中央差分，gr 本身的差在 1e-9 左右。兩邊非有限值的格點數相同（預測都是 0） | 任一量的差 > 1e-6，或非有限格點數不同 |
| E2（P-T2-1b） | 浮點極限停止 0 次；沒有超過 50 步的內層求解；每次求解平均步數 ≤ 7.2（T1 ML 的 3.61 的 2 倍） | 有浮點極限停止，或平均步數 > 7.2，或有求解超過 50 步 |
| E3（P-T2-2） | `control = list(laplace_engine = "torch", laplace_is = 400)` 會報錯，錯誤訊息提到 torch。報錯發生在抽樣之前（眾數找到之後） | 跑完回數字，或只有 warning |
| E4（P-T2-3，修） | 研究組原本預測「父行程設 1 個執行緒，cores = 2 就不會卡」。跑之前就已經被推翻（已驗證，fork_autograd.log、fork_pkg.log）：父行程反傳過之後，子行程再反傳一定卡死，和執行緒數無關。TD12 commit 4 的保護是用過 torch 就不 fork。預測：`cores = 2` 會發一個「running on 1 core」的警告，正常跑完，結果和 cores = 1 逐位相同 | 卡住（超過 cores = 1 時間的 2 倍），或結果有任何差 |
| E5（P-T2a-9） | 層 C 的各案，指定 "torch" 和不指定，結果逐位相同：eight schools 與 g400 是 log p(y) 和後驗摘要；2PL 3000 × 8 是 ML 加 k = 1 的 ELGM（見下）。g189 要報錯，我預測原因寫「block-diagonal」（C1），不是研究組預測的 cdf：稠密檢查在 torch_prepare 之前。g289（cut sandwich，純 Laplace）由 `torch_needs_quadrature()` 報錯。分叉版 RTMB 對研究組 a5f2cd6 的參考值：eight、g400、g189 逐位相同，因為它們不走 louis | 任一案有差，或 g189、g289 回數字 |
| E6（計時，只當 kill） | ELGM 總時間 torch / RTMB louis（同核 8、9 空著）落在 0.3 到 0.7。尖峰記憶體 torch ≤ RTMB | 比值 > 1，或 torch 尖峰 > RTMB 的 1.5 倍 |

- E5 的 2PL 3000 × 8：d = 16，預設是 5,057 點的 sparse 格點。研究組交件時還沒跑完，兩邊各跑一次估計要好幾個小時。
  torch 在這一案唯一的差別是 `torch_dispatch()` 回 NULL，所以改成兩個比較：ML（adaptive_ml 每一輪都會經過 dispatch），以及 `jaba_elgm(k = 1)`。
  這是對檢核組的修改，記在這裡。
- 門檻都用絕對差。log p(y) 約 −4845，所以 1e-8 的絕對差等於 2e-12 的相對差。

## 待辦（跑 T2a-1 期間收到，先記著，不插隊）

- 研究組（TE09，協調者轉達）：分叉版 R/ 的 `cut_modules()` 在被 cut 的參數沒有寫先驗時，報 R 內部錯誤
  「missing value where TRUE/FALSE needed」。這一條等 torch 核心搬完、T2a-1 交件後再處理。
- 研究組 TE09 已驗證（taskI/engine_check.log）：auto 和強制 louis 都回傳 louis 物件。所以 §0 那條推論成立，參考值就是 −4844.580964330649。

## 2. 結果（跑完才寫；§1 不改）

程式是 R/ 1945e6a（c1b 與 tol12 兩次另加 52f4dfd 的 itrace 欄位，只影響 trace）。所有數字都已驗證，log 與 rds 在 lab/jaba_torch/t2a1_*。

| 跑次 | 核 | 設定 | log p(y) | ELGM 秒 | 尖峰 GB |
|---|---|---|---|---|---|
| torch_c1 | 8（9 空） | torch，cores 1 | −4844.580964319332 | 641.6 | 1.38 |
| torch_c1b | 8 | 同上，重跑，存 itrace | −4844.580964319375 | 1051.8 | 1.38 |
| torch_c2 | 10 | torch，cores 2 | −4844.580964322127 | 768.8 | 1.37 |
| torch_tol12 | 10 | torch，inner_tol 1e-12 | −4844.580964309100 | 1153.5 | 1.50 |
| louis_c1 | 8 | 分叉版 RTMB louis，cores 1 | −4844.580964642738 | 497.1 | 1.89 |
| 研究組 ref | 6 | a5f2cd6 RTMB louis | −4844.580964330649 | 646.2 | — |

最大絕對差：

| 比較 | log p(y) | 平均 | SD | q025 | q975 | 眾數 |
|---|---|---|---|---|---|---|
| torch_c1 對 a5f2cd6 ref | 1.1e-8 | 7.5e-9 | 5.3e-9 | 2.1e-8 | 2.9e-8 | 1.5e-7 |
| torch_c1 對分叉版 louis | 3.2e-7 | 6.0e-7 | 2.7e-7 | **1.65e-6** | **1.97e-6** | 1.2e-5 |
| 分叉版 louis 對 a5f2cd6 ref | 3.1e-7 | 6.0e-7 | 2.6e-7 | 1.66e-6 | 2.0e-6 | 1.2e-5 |
| torch_tol12 對 torch_c1 | 1.0e-8 | 3.7e-9 | 3.2e-9 | 1.8e-8 | 1.3e-8 | 8.0e-8 |
| torch_tol12 對 a5f2cd6 ref | 2.2e-8 | 8.3e-9 | 8.5e-9 | 2.0e-8 | 3.4e-8 | 1.6e-7 |
| torch_c1b 對 torch_c1（同設定重跑） | 4.4e-11 | 8.9e-12 | 1.5e-11 | 3.1e-11 | 5.7e-11 | 1.0e-10 |
| torch_c2 對 torch_c1 | 2.8e-9 | 7.5e-10 | 9.7e-10 | 1.4e-9 | 3.7e-9 | 1.5e-8 |

### 判定

- **E1：照事前寫的規則，kill。**
  - 兩份參考值互相差到 2e-6（分叉版 louis 對 a5f2cd6），超過 1e-8，所以照 §0 要對分叉版那份判：q975 差 1.97e-6 > 1e-6。
  - 事後分析（推論）：錯的應該是參考值，不是 torch。
    - torch 在 inner_tol 1e-8 和 1e-12 兩種設定下互相差 ≤ 1.8e-8，對 a5f2cd6 都差 ≤ 3.4e-8。
    - 分叉版 louis 對這三份都差 2e-6，眾數差 1.2e-5。
    - 分叉版 R/louis.R 和 a5f2cd6 只差阻尼那一個 commit（37b16fb，就是 jaba 的 58f9b7d 加 beb9112）。所以這很可能也是 jaba louis-engine 現在的行為。
    - 我沒有拆開看是哪一次內層求解造成的。建議研究組或 jaba 用 a5f2cd6 和現行的 louis 各跑一次 ELGM，在相同的外層點逐點比 fn。
  - 若改對 a5f2cd6 判：log p(y) 1.1e-8，比我預測的 < 1e-8 略大；平均與分位數 < 1e-7、SD < 1e-6 都符合預測。非有限格點都是 0。
- **E2：kill（字面）。**
  - 浮點極限停止 4 次。c1b 的 itrace 顯示 4 次都在前 20 次求解，也就是找眾數的階段：外層試到 sigma_a = 0（其中 3 次 sigma_b 也是 0），停止時 |g| 在 0.5 到 1.1 之間。
  - 729 個格點上 0 次。研究組「格點離眾數不到 2 SD，不會觸發」那一半成立，「整個 ELGM 0 次」不成立。
  - 其他都符合：平均 2.67 步（門檻 7.2），最多 15 步，沒有超過 50 步的求解。
- **E3：通過。**
  - 找到眾數之後（78.5 秒）就報錯，訊息是「control = list(laplace_is = ) is not available with laplace_engine = "torch"; use laplace_engine = "louis"」，在任何抽樣之前。
- **E4：kill（結果不逐位相同）。原因是事前的假設錯了，不是 fork 保護。**
  - 保護本身符合預測：有發「running on 1 core」的警告，沒卡住，正常跑完。
  - 但 torch 同設定重跑也不逐位相同（c1b 對 c1 差 4e-11，求解次數 3015 對 3016）。
  - 推論：浮點捨入的差改變了內層 Newton 的路徑（memo 的鍵要逐位相同才會命中），所以差會放大到 1e-9。來源可能是反傳執行緒池裡梯度累加的順序。我沒有查證。
  - 結論：torch 引擎目前不保證逐位可重現，差在 1e-9 量級。「cores = 2 和 cores = 1 逐位相同」這個檢查要改成 ≤ 1e-8。
- **E5：通過。**
  - eight schools、g400：指定 torch 和不指定逐位相同，也和 a5f2cd6 的參考值逐位相同。
  - 2PL 3000 × 8：ML 和 k = 1 的 ELGM 都逐位相同。
  - g189：報錯，原因是 block-diagonal（照我的預測，不是研究組預測的 cdf）。分叉版 RTMB 的 g189 和 a5f2cd6 逐位相同。
  - g289：jaba_ml 報「needs an adaptive quadrature() layer」，沒有回數字。
- **E6：時間 kill，記憶體通過。**
  - torch_c1 641.6 秒，louis_c1 497.1 秒，比值 1.29 > 1。尖峰 1.38 GB 對 1.89 GB（0.73 倍）。
  - 計時不穩，所以 1.29 只能當量級看。
    - 同設定的 c1b 在同一個核跑了 1051.8 秒。那時核 10 有 tol12，機器上也有別人的工作。
    - louis_c1 跑的時候，核 10、11 上有我的 c2、層 C 與 laplace_is。
  - 時間花在哪裡（已驗證，torch_stats）：
    - 主物件 fn 163 秒、gr 18 秒，只占 641 秒的 28%。
    - 3013 次內層求解裡，只有 1074 次來自 fn。其他約 2/3 來自每個格點的動差換中心：moment_centre 換兩次中心，每換一次 memo 就失效，要重解。
  - 推論：torch 在 T1 ML 贏的那一段（fn + gr）不是 ELGM 的瓶頸。ELGM 每點要解 3 次。要加快，得讓換中心之後的求解從上一個 ψ̂ 起步、少重解，不是加快 fn。照 TD11，速度只當 kill，這一條先記著，不追。

### 對計畫的影響

- T2a-1 的功能面都能用：ELGM 全程在 torch 上；laplace_is、C1、純 Laplace 都會報錯；fork 不卡。
- 數值上，torch 對 a5f2cd6 的 louis 差 ≤ 3.4e-8。對分叉版的 louis 差 2e-6，但那一份 louis 本身離 a5f2cd6 和 torch 一樣遠。這要 jaba 或研究組確認。
- 檢核的寫法要改兩處：
  - 浮點極限停止分「找眾數」和「格點」兩段計。
  - 可重現性的門檻從「逐位」改成 1e-8。

## 3. E1 用 5028497 參考值重判（TD26，torch 不重跑）

程式：`t1_elgm_ref.R`（jaba 5028497 快照，強制 louis，set.seed(11)，模式與資料同研究組的 tppcm400_louis）、`t1_e1_rejudge.R`、`.log`。參考值存在 `checks/golden/elgm_5028497/tppcm400_louis.rds`。

**新參考值的眾數（已驗證）**
- nlminb 停在 conv = 1，decrement 1.2e-4、max|g| 9.7e-4。這和研究組 audit_T2a1 對分叉版 louis 記的數字相同，所以 5028497 的 louis 和分叉版 louis 走的是同一條外層路徑。
- newton_polish 補一步之後，decrement 從 1.2e-4 降到 1.3e-9，max|g| 7.2e-9，移動量 1.2e-5。
- log p(y) = −4844.580964531006，ELGM 用了 498.7 秒，尖峰 1.70 GB。
- **眾數閘門照字面不過**：decrement 那一項過了，但 f$convergence 是 nlminb 補步之前的收斂碼 1。這一點要使用者決定：閘門的 conv 是看補步前的 nlminb 收斂碼，還是看補步後的 decrement。

**和新參考值的差（最大絕對差）**

| 比較 | log p(y) | 平均 | SD | q025 | q975 | 眾數 |
|---|---|---|---|---|---|---|
| torch_c1 | 2.1e-7 | 7.1e-8 | 7.7e-8 | 1.3e-7 | 3.4e-7 | 1.7e-8 |
| torch_c2、c1b、tol12 | 2.1e-7 到 2.2e-7 | 7e-8 | 8e-8 | 1.3e-7 | 3.4e-7 到 3.5e-7 | ≤ 6.5e-8 |
| a5f2cd6 參考值 | 2.0e-7 | 7.9e-8 | 7.2e-8 | 1.4e-7 | 3.2e-7 | 1.4e-7 |
| 分叉版 louis_c1 | 1.1e-7 | 5.3e-7 | 1.9e-7 | 1.5e-6 | 1.9e-6 | 1.2e-5 |

**判定**
- E1 對新參考值：kill 門檻（任一量 > 1e-6）沒有超過，最大是 3.4e-7（q975），所以不 kill。
- 預測只對一半：
  - SD < 1e-6 成立；
  - log p(y) < 1e-8 不成立（2.1e-7），平均、分位數 < 1e-7 也不成立（q975 3.4e-7）。
- torch 的眾數和補步後的眾數只差 1.7e-8。所以 torch 不補步就已經停在對的眾數上，分叉版 louis 不補步差 1.2e-5。
- 推論（沒有拆開驗證）：剩下的 2e-7 來自 Hessian 的取點，不是眾數。
  - bayes.R 的 Hessian 在補步前的點算，補步後只換中心、不換尺度。新參考值的 Hessian 取在離眾數約 1e-5 的點，torch 的取在眾數上。
  - a5f2cd6 參考值的眾數離補步後的眾數 1.4e-7，對新參考值同樣差 2e-7。
