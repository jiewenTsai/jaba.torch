# D1：純 Laplace 的模式走 torch（工程組，2026-12-07，TD22 任務 R）

這份分兩段。§0 到 §3 是實作之前寫的設計、預測與 kill 門檻，commit 之後不改（研究組審完、使用者定案後如有修改，另加一節寫明改了什麼）。§5 起是結果，跑完才寫。

## 0. 現況與名詞

- **純 Laplace 的模式**：有 Laplace 層（`model$layers$random` 不空），沒有適應性求積（`sr_adaptive` 是 NULL），也沒有邊際化。
  - 例子：θ 或因素直接寫 `|> laplace()` 的 SEM，cut 與 SAM 的兩個模組大多是這種。
  - jaba 在 `jaba_build_code()` 建模時就用 `RTMB::MakeADFun(random = ...)` 把 Laplace 層交給 TMB。現在的掛鉤 `louis_dispatch()` 在 `adaptive_obj()` 裡，碰不到這種模式。
  - 所以 `laplace_engine = "torch"` 目前由 `torch_needs_quadrature()` 報錯。
- **現有的 torch 物件**（`torch_louis_obj()`）不適用：
  - 它的結構是「每人一維 θ 的適應性求積 × 全域稠密的 ψ Laplace」。
  - 純 Laplace 的 SEM 正好相反：Laplace 元素全部屬於單位（每人 2 維一塊），沒有求積。
  - 用稠密的 ψ 硬算會落到 TD05 第 3 條的情形（C1，稠密比 TMB 慢 6 倍以上）。
- **與 T1b 的關係**：
  - D1 要的核心是「逐單位區塊的批次 Laplace」：Hessian 存成 [n_unit, d, d]，用批次 Cholesky 解。
  - 這也是 T1b（求積單位裡的區塊對角 Laplace）的核心。
  - D1 先在沒有求積的情形做出這個核心，T1b 再把它接到求積裡。

### 0.1 golden 盤點（已驗證：`d1_scan.R`、`d1_scan.csv`、`d1_cases.R`、`d1_cases.csv`）

**整體**

- golden 裡 `torch_layers = "laplace"` 的案例有 124 個。逐案建模，cut 案例的兩個模組各記一列。
- 每列記下：
  - k（Laplace 元素數）；
  - 單位數與最大單位維度（依 Laplace 變數的單位標記）；
  - 有沒有跨單位的 Laplace 元素；
  - 逐單位函數能不能照 `torch_prepare()` 的規則讀。

**D1 範圍內：93 案**

- 單位 1 維的 75 案，2 維的 18 案。
- 沒有跨單位元素，k ≤ 602。
- 依 Mplus 類別：MOD（cut/SAM）72 案、M16 2 案、其他 19 案。
- 這 93 案在 `ml_ref/full`（a5f2cd6，TMB）都 ML 成功，conv 都是 0。

**D1 範圍外：31 案**（研究組審的時候可以逐條挑）

| 原因 | 案數 | 歸到哪一期 |
|---|---|---|
| 潛在變數的 log 變換 | 21 | T3a |
| 潛在變數的 pd 變換 | 3 | T3a |
| 分配要 CDF（g220、g243） | 2 | T4 |
| 逐單位函數有讀不了的敘述（for 迴圈、`R[cbind()]`、決定性的 `u_slope[]`） | 3 | T3a |
| 單一單位 340 維、稠密（g338） | 1 | 不做（TMB） |
| 掃描時建模失敗（g022，vi 案例） | 1 | 不適用 |

**範圍內的 cut 案例**

- g238（SAM，預設 se）、g289（se = "sandwich"）、g293（se = "md"）、g304（預設 se）。
- g242、g234 是 SR + Laplace，不屬於 D1，屬於 T2a-2。

**TMB ML 在 1 秒以上的範圍內案例**

- g238 1.2 秒、g289 7.5 秒、g293 46.9 秒、g294 9.7 秒、g295 3.1 秒、g296 6.3 秒、g297 2.6 秒、g298 6.3 秒、g299 3.0 秒。
- 其餘 84 案的中位數是 0.05 秒。

**盤點時順便發現的 golden 工具問題**（已修，見 §4）

- 60 案是 jaba_cut() 內部的模組呼叫（`jaba(<jaba_model>, constants = list(), ...)`）。
- TD-O 跟進 07d6907 之後，`run_golden.R` 重播這 60 案會報錯：jaba() 不收 constants。
- 修好後這 61 個 id 全部通過（`golden_cutmodules_tdR.log`）。
- TD-O 的 n:20 抽樣沒抽到這些案，所以當時沒發現。

### 0.2 TMB 基準（已驗證：`d1_tmb_base.R`、`d1_tmb_base.log`，核 8）

- 模式：兩因素 SEM，也就是 g238 的模式拿掉 cut，純 Laplace，每人 2 維。
- 資料：模擬 N 人 × 6 題，`jaba_ml()` 走 TMB。

| N | 建模 | ML | SE | fn + gr 一次 | 峰值 |
|---|---|---|---|---|---|
| 301 | 0.58 秒 | 0.11 秒 | 0.04 秒 | 2.0 ms | 0.52 GB |
| 2000 | 0.95 秒 | 0.47 秒 | 0.19 秒 | 8.8 ms | 0.57 GB |
| 10000 | 3.26 秒 | 2.48 秒 | 2.10 秒 | 44 ms | 0.87 GB |

- jaba.torch 載入時 libtorch 就已經載入了（載入後 RSS 0.478 GB，做一次 autograd 後 0.486 GB）。所以 torch 本身沒有額外的固定記憶體成本。

## 1. 設計

### 1.1 掛鉤的位置

**和使用者說的「建模時」不同，請研究組和使用者確認**

掛鉤放在估計的入口：`ml_one()` 原本呼叫 `torch_needs_quadrature()` 的地方。建模（`jaba_build_code()`）照舊建 TMB 物件。理由有三：

1. `jaba_build_code()` 沒有 control，而 `laplace_engine` 是估計設定。
   - 要在建模時就決定，得在建模函數加一個引數。
   - cut 的 `run()` 也要分別傳給「只建模」與「估計」兩種呼叫。
2. 建模時的 TMB 物件另有用處：
   - golden 重播（fn_start、fn_moved 的參考值是 TMB 的）；
   - `make_unit_f`、單位標記都從建模結果取。
3. torch 物件只在估計時用得到。放在估計的入口，只建模（method = NULL）的呼叫就不會建它。

**代價**

- 估計時 TMB 與 torch 兩個物件同時在記憶體裡。
- §0.2 的 N 10000，TMB 物件連資料約 0.4 GB。§3 的記憶體預測已經算進去。

**入口做的事**

- 判斷條件：`laplace_engine == "torch"`，而且是純 Laplace。
- 這時 `model$obj <- torch_laplace_obj(model, par0)`。
- 之後的 `check_start_objective()`、`outer_nlminb()`、`newton_check()`、`fit$model$obj`、`vcov()` 都用 torch 物件。
- 一次配適裡不混用兩個引擎的數字（P-M2）。
- `fit$laplace_engine` 記成 "torch"。

### 1.2 torch 物件：`torch_laplace_obj()`（新檔 R/torch_laplace.R）

**單位**

- 用 `unit_labels(ir, random, character(), idx)` 取單位標記，每個 Laplace 元素屬於一個單位。
- 依單位維度 d 分組，同一組一起批次計算。
- 以下情形在建物件時就報錯，錯誤訊息寫原因：
  - 有跨單位的元素（盤點裡沒有）；
  - 有 d > 8 的單位（g338）。

**求值**

- 沿用 `torch_prepare()`、`torch_evaluator()` 讀逐單位函數（`make_unit_f`）的方式。
- 兩處要一般化：
  - 允許 sr 為空：沒有 θ 節點，n_t = 1，log_c = 0；
  - 單位改用 Laplace 變數的單位標記。
- Laplace 元素當成一個長度 k 的張量 b，可以求導。

**內層 Newton**

- 所有單位同時做，批次計算。
- 梯度：對 Σ ℓ 反傳一次。因為各單位可分，得到的就是各單位的梯度。
- Hessian 區塊：做 d 次反傳。第 j 次對「每個單位第 j 個元素的梯度總和」求導，得到每個單位區塊的第 j 欄。
  - 單位間沒有交叉項，所以次數和單位數無關。
- 每個單位的步長：用 `linalg_cholesky_ex` 解，每塊各自回報 info。
- 阻尼：照 `torch_louis_obj()` 的 newton_dir 規則，逐元素 Marquardt，失敗時退回共同尺度。差別是逐單位判斷，一個單位失敗不拖累其他單位。
- 停止條件：每個單位的 max|g| ≤ 1e-8，和 torch_louis 的 inner_tol 相同。
- 浮點極限停止的記錄方式也和 torch_louis 相同：每次求解記一列 itrace。

**函數值**

J(φ) = −Σ_u [ℓ_u(b̂_u, φ) + (d_u/2) log 2π − ½ log det H_u] − ℓ_glob(φ)

- 這和 TMB 的 Laplace 近似是同一個式子。
- golden 在固定 φ 比 TMB 的 fn，門檻 1e-10。

**梯度**

- 用隱函數微分，一次反傳做完。
- 在 b̂ 建計算圖，b̂ 是可求導的葉節點。
- 先用 create_graph 算出：g_b = ∂f/∂b、H 的各區塊、L = chol(H)、½ log det H = Σ log diag L。
- 再求 a = ∂(½ log det H)/∂b（三階導數），批次解出 w_u = H_u⁻¹ a_u，然後把 w 從計算圖切開（detach）。
- dJ/dφ 等於 [f + ½ log det H − Σ g_b·w] 對 φ 的梯度。
  - 第三項就是 ½ (∂ log det H/∂b)ᵀ db̂/dφ，其中 db̂/dφ = −H⁻¹ ∂g_b/∂φ。

**其他**

- 分批：單位分成 `control$torch$chunks` 批。每批各建自己的計算圖、反傳完就丟，用來壓低記憶體。
- `control$torch$threads`、fork 保護（`torch_state$used`）、`caps`：都照 TD-P 之後的規則。
- `caps$laplace_is` 與逐單位分數都是 FALSE（逐單位分數在 T4）。

### 1.3 SE

- TMB 的純 Laplace 物件沒有 obj$he()，所以 `ad_hessian()` 回 NULL，`outer_hessian()` 對 gr 做 `scaled_hessian()` 中央差分。
- torch 物件走同一條路。兩邊的差分演算法相同，差別只在 gr 的值。

### 1.4 cut

**估計設定**

- `est_args` 本來就把 control 傳給兩步，所以兩步都會走 1.1 的入口。

**修正 SE 的交叉 Hessian H₂₁**

- `cut_corrected_cov()` 用 `run(mods$joint, ...)` 只建模，`joint$obj` 是 TMB 物件。
- 第二步用 torch 時，joint 也要換成 `torch_laplace_obj()`，否則 H₂₁ 是 TMB 算的（P-M2）。

**se 的限制**

- 規則：torch 配 cut 時，se 只能明寫 "corrected" 或 "naive"。
- "auto"、"sandwich"、"md" 要逐單位分數（`jaba_casewise()`，T4），一律在第一步之前就報錯。做法和 TD-P 第 2 項相同，不讓使用者等配適完才知道。
- 預設 "auto" 在 20 個單位以上會選 sandwich 或 MD，所以 g238、g304 照預設跑會報錯；比較時改用 se = "corrected"（TD-Q 的 CUT_SE）。
- g289（sandwich）、g293（md）照 P-M2 要報錯。

### 1.5 不在 D1 範圍

- ELGM（`jaba_elgm()`）用在純 Laplace 的模式：`freeze_adaptive()` 照舊由 `torch_needs_quadrature()` 報錯，留給 T2a-2。
- 範圍外的 31 案：用 "torch" 時要報錯，訊息寫原因（變換、CDF、敘述、維度）。
- 逐單位分數（casewise）、cut 的 sandwich 與 MD：T4。

### 1.6 實作步驟（每步一個 commit）

1. 一般化 `torch_prepare()` 與 `torch_evaluator()`，允許沒有 sr、改用 Laplace 單位。
   - 求積模式的 fn 必須和現在逐位相同：TPPCM 固定中心 4827.7851256274425，加上 test-torch-* 全過。
2. `torch_laplace_obj()`：內層 Newton、fn、gr。
   - 單元測試：用小 SEM 和 TMB 比固定 φ 的 fn 與 gr。
3. `ml_one()` 的入口、`torch_needs_quadrature()` 改寫、cut 的 joint 與 se 規則；加測試。
4. 跑 §2 的檢核（`d1_check.R`）。

## 2. 檢核怎麼跑

**引擎比較（使用者 TD22 的規則）**

- 兩邊都先過眾數閘門：conv = 0，而且 Newton decrement ≤ 1e-5。
  - decrement 用 `newton_decrement(g, h)`，h 是 `outer_hessian()`，兩邊用同一個函數算。
- 在同一個眾數比，門檻 1e-8：
  - 取 TMB 的 p̂，兩個物件在 p̂ 各算 fn 與 gr；
  - 另外比各自 ML 的 nll、par、SE。
- 沒過閘門的一方：照實記下，不拿來判精度。

**範圍內 93 案**

- 重播方式同 ml_ref：method 一律改成 "ml"。
- cut 案例用 CUT_SE=corrected；g289、g293 照原樣，預期報錯。
- 每案各跑 TMB 與 torch，加 golden 兩個探測點（obj$par 與 1.01 p + 0.01）的固定 φ fn 和 gr。

**範圍外 31 案**

- 只檢查「指定 torch 時報錯，而且訊息寫原因」。

**計時**

- 合成 SEM 的 N 301、2000、10000，和 §0.2 同一份程式碼，只多 `control = list(laplace_engine = "torch")`。
- 計時只用核 8，9 空著；不計時的檢核放在核 10。

**可重現性**

- 範圍內任取 5 案（含 g238），torch 跑兩次。

## 3. 預測與 kill（實作之前寫，commit 之後不改）

| 編號 | 預測 | kill |
|---|---|---|
| R1 固定 φ | 93 案、兩個探測點，torch 對 TMB：fn 相對差最大 ≤ 1e-12，gr 絕對差最大 ≤ 1e-8。理由：內層停在 max\|g\| ≤ 1e-8，fn 的誤差約 g²/H ≈ 1e-16，剩下的是捨入 | 任一案 fn 相對差 > 1e-8，或 gr 絕對差 > 1e-6 |
| R2 眾數閘門與同一眾數 | TMB 在 93 案都過閘門（ml_ref 的 conv 都是 0；decrement 還沒量，這部分是推論），torch 也全過。在 TMB 的 p̂，fn 相對差 ≤ 1e-12。各自 ML 的 nll 相對差 ≤ 1e-9，par 絕對差 ≤ 1e-5（外層路徑不同，nlminb 的容忍） | TMB 過閘門而 torch 沒過；或同一眾數的 fn 相對差 > 1e-8 |
| R3 SE（P-M1、P-M3） | 範圍內各案 SE 相對差 ≤ 1e-6，兩邊用同一個差分演算法。g238 用 se = "corrected"，對 RTMB 的 ml_ref（CUT_SE=corrected）點估計 < 1e-8、修正 SE < 1e-6；對 lavaan 的容忍同 jaba 測試（beta 1e-4、SE 1%） | SE 相對差 > 1e-4；或 g238 點估計 > 1e-6、修正 SE > 1e-4，或超過 lavaan 容忍 |
| R4 報錯 | g289、g293 在第一步之前報錯，訊息提到 se 與 T4（逐單位分數）。cut 用預設 se 時也報錯，訊息建議 se = "corrected"。範圍外 31 案各自報錯，訊息寫原因。沒有一案默默改用 TMB 或回數字 | 任一案回數字，或默默用 TMB |
| R5 內層 Newton | 常態模式（內層是二次式）每次求解平均 ≤ 2 步；logit 等其他模式平均 ≤ 6 步。最多步數 ≤ 50。最後眾數那一次沒有浮點極限停止 | 有求解超過 50 步，或最後眾數那次有浮點極限停止 |
| R6 時間、記憶體（合成 SEM，N 10000，核 8） | TMB：ML 2.48 秒、fn + gr 44 ms、峰值 0.87 GB。預測 torch 的 fn + gr 100 到 250 ms（每次 fn 要 1 到 2 步內層，每步 1 次梯度加 2 次 Hessian 反傳；gr 多 1 次三階反傳；6 萬列資料），ML 時間比 2 到 6 倍（中心 3.5）。**預測會超過使用者給 T1b 的 2 倍門檻。** 峰值 0.8 到 1.2 GB，對 TMB 是 0.9 到 1.4 倍，含同時留著的 TMB 物件 | 照使用者給 T1b 的規則：時間 > 2 倍，或記憶體 > 1.5 倍 |
| R7 golden 大小的時間（只報告） | TMB 每次 fn + gr 1 到 2 ms；torch 每次固定開銷約 10 到 30 ms（每個 autograd 運算 10 到 20 µs，一次 fn 有幾百個運算）。所以 ML 時間 5 到 20 倍，但每案多出的時間 ≤ 10 秒。g238 預測 torch 5 到 15 秒（TMB 1.2 秒） | 只報告；任一案比 TMB 多 60 秒以上才算異常，要找原因 |
| R8 可重現 | 5 案各跑兩次，兩次都過閘門，nll 差 ≤ 1e-12（同一個行程、同一個執行緒數，內層從同一個起點開始，沒有外層格點）。T2a-1 的 4e-11 是 ELGM 的暖啟動差異經外層放大，D1 只有 ML，沒有那條路徑 | 兩次 nll 差 > 1e-8 |

**R6 預測會 kill，提出來給使用者決定**

- D1 的目的是讓 cut、SAM 進 torch 的管線（招牌菜 B 用到 SEM 上，TE15），不是求快。
- 我建議 R6 如果 kill，處理方式是：
  - 純 Laplace 的 "torch" 維持只在明寫時才用，auto 永遠不選；
  - D1 照樣合併；
  - 速度的問題交給 T1b 與 T2b（批次化外層格點）。
- 如果使用者要照 T1b 的規則 kill 掉整個 D1，那就不合併，招牌菜 B 在 SEM 上只能用 TMB 的 Laplace。
- 這一點要在實作前先定。

**以下任一條 kill，D1 就不合併**：R1、R2、R3、R4、R5。

## 3.1 使用者定案與研究組反論點之後的修改（TD27，實作之前，另一個 commit）

§0 到 §3 不改。以下各條取代 §1、§3 裡對應的內容；沒提到的照舊。研究組的反論點見 `lab/research/review/prep_D1.md` §4。

**使用者的決定（TD27）**
- 掛鉤放在估計入口 `ml_one()`，照 §1.1。torch 的檢查已經移到 `ml_one()` 最前面（commit 431559a，TE18 B 點），D1 的入口也接在那裡。
- R6 就算 kill 也合併，前提是 R1 到 R5 都過。
  - 純 Laplace 的 "torch" 只在明寫時才用，auto 不選。
  - `?jaba_ml` 要寫明它比 TMB 慢（§0.2 的量級）。
- 合併的理由改寫：**先在最簡單的情形驗證 T1b 和 T2a-2 共用的區塊批次 Laplace 核心，之後當 T2a-2 的對照。**
  - §3 那段寫的「D1 是為了招牌菜 B」撤回。理由（TE18 A 點，我同意）：B 在 SEM 上的現行版本是 cut 貝氏（M 個 ψ₁ 抽樣 × 第二步的 ELGM），§1.5 把純 Laplace 的 ELGM 排除了，所以在 T2a-2 之前，D1 只開放 cut ML 的 corrected、naive SE。

**SE 與 H₂₁：內層收緊（TE18 D 點）**
- §1.3 說 SE「兩邊用同一個差分演算法」，研究組指出差分是對 gr 做的：內層停在 max|g| ≤ 1e-8 時，gr 的誤差經過差分步長放大，非常態模式的 SE 可能差到 1e-4。
- 修改：`outer_hessian()`、`cut_corrected_cov()` 呼叫的 gr，內層停止條件收緊到 max|g| ≤ 1e-12。
  - 做法：物件帶一個 `with_tol(tol, expr)`，`outer_hessian()` 在 torch 物件上用它包住差分。
  - fn、gr 本身照舊用 1e-8，所以 ML 的路徑不變。
- R3 的預測改成按模式類別分開報（類別依內層是不是二次式：常態一類，logit、ordinal 等一類），kill 不變（1e-4）：

| 類別 | 案數（d1_cases.csv 的 torch_dens 欄） | 預測：SE 相對差 |
|---|---|---|
| 常態（內層二次式，一步 Newton 就精確） | 列在實作 commit | ≤ 1e-6 |
| 非常態（bernoulli、binomial、ordinal） | 列在實作 commit | 收緊之後 ≤ 1e-6；不收緊（另跑一次 1e-8 當對照）時最大在 1e-6 到 1e-4 之間，同研究組的預測 |

**R4 擴大：所有不經過 `ml_one()` 主路徑的入口（TE18 B、F 點）**
- 原本的 R4 照舊。另外加下面這些案例，每一案都要報錯並寫出原因，不能默默用 TMB：
  - `jaba_ml(m, weights = w, control = list(laplace_engine = "torch"))`，m 是純 Laplace（c1 型與 SEM 各一）；
  - blavaan 來源的模式（有殘差共變，會走兩步起點），指定 torch；
  - `jaba_elgm()`、`jaba_mcmc()`（freeze_adaptive 的路徑）用在純 Laplace 的模式；
  - n_starts 的多起點（每個起點都經過 `ml_one()`）；
  - cut 的 `jaba_pbmi()`（內部的 `run()`）。
- 已驗證的部分（commit 431559a，test-torch-control.R）：weights 與 blavaan 現在報錯，c1 型加權配適不再默默用 TMB。

**反論點 C：fit$model 拿去用 TMB 重估**
- 設計：入口換上 torch 物件時，建模時的 TMB 物件存在 `model$laplace_obj`，和適應性路徑的做法相同。
  - 入口一開始先換回 `laplace_obj`，再依 control 選引擎：control 給了就用 control 的；沒給就用模式上記的。
  - torch 配適的過程完全不對 TMB 物件求值（起點檢查也用 torch 物件），所以 TMB 物件停在建模時的狀態。
- 新檢核 R9：`jaba_ml(fit_torch$model, control = list(laplace_engine = "tmb"))` 不建任何 torch 物件，fit 標成 tmb。
  - 預測：結果和 `jaba_ml(<同一個模式重建>, control = list(laplace_engine = "tmb"))` **逐位相同**，因為 TMB 物件沒被碰過。
  - kill：建了 torch 物件，或標錯引擎。不逐位相同但差 ≤ 1e-8 時記成預測錯，不算 kill。
  - 對照（已驗證，適應性路徑）：commit 431559a 的測試顯示 TPPCM 從 torch 的 fit$model 改用 tmb 重估不逐位相同（nll 差 1.4e-12）。原因是適應性路徑的 TMB Laplace 物件在 torch 配適時有被用來找每輪的中心，暖啟動狀態不同。D1 的路徑沒有這一步，所以預測逐位相同。

**R2、R8 的條件寫清楚（TE18 E 點）**
- R2 的 par 差：研究組預測至少 1 案在 1e-6 到 1e-5 之間，原因是外層停點不定。我同意，這不影響 kill（kill 看同一個眾數的 fn）。
- R8 分兩種：
  - 新建物件、同一個行程：兩次 nll 差 ≤ 1e-12；
  - 兩個行程：兩次 nll 差 ≤ 1e-10。
  - kill 都是 1e-8。

## 4. 這次一起修的檢核工具（已驗證）

**`checks/run_golden.R`、`checks/golden/tools/ml_ref.R` 改用 `jaba_build_code()` 重播**

- 有 jaba_build_code 時直接呼叫它；a5f2cd6 快照沒有，照舊用 jaba。
- 原因：jaba 07d6907 之後，jaba() 拒收「內嵌語法配 constants」，而 golden 裡 jaba_cut() 的模組呼叫就是這個形式。
- 修完：g022 加 60 個 cut 模組案，61 / 61 通過（`golden_cutmodules_tdR.log`）。
- golden 全部重跑（`golden_all_tdR.log`）：426 / 436 通過。
  - 沒過的 10 案用 a5f2cd6 快照本身重播，結果相同，所以是原本就有的，不是分叉版造成的。
  - g073、g154、g202：案例不獨立，模式是暫存檔，或要先 jaba_register。
  - g232、g234、g240、g242：moved 1.71e-10。
  - g300、g342：1.05e-10；g343：3.38e-10。
  - 這和 design §7.1 記的「RTMB 自己重跑就有 7/427 案差 1e-10 到 3.4e-10」是同一類。

## 3.2 TD29、TD30 之後的修改（第二任工程組，實作 R1–R9 之前）

§0 到 §3.1 不改。以下取代對應的內容。

**眾數閘門（TD29，照字面）**
- 三條：補步（`newton_polish()`）被接受、補步後 decrement ≤ 1e-5、梯度是有限值。conv 只記錄。
- 程式：`R/converge.R` 的 `mode_gate(pol)`，`pol` 是配適記下的補步結果（ML 在 `fit$opt$polish`，ELGM 在 `fit$polish`）。
- TD30 V1 之後，分叉版的 ML 不管 conv 都補一步，所以每一個 ML 配適都判得了。
- 「補步被接受」的條件是新點的 decrement 比舊點小。舊點的 decrement 已經在浮點的底（約 1e-10 以下）時，
  補步可能因為雜訊被拒，閘門照字面就不過。這種案例照實記下，在 §5 另外列出，不改閘門。
- **2026-12-07 協調者澄清（取代上一條，使用者有異議再改）**：TD29 的「補步被接受」用意是確認眾數夠好，不是要求
  補步一定要被接受。閘門改成：補步後的 decrement ≤ 1e-5、梯度是有限值。補步因為已在浮點的底而被拒時，用補步前
  那一點的 decrement 判（`newton_polish()` 被拒時回傳的就是它），≤ 1e-5 算通過；decrement 是 0 也算通過。
  只有 decrement 是 NA（算不出來），或補步後仍 > 1e-5，才不過。`moved` 照樣記錄。`mode_gate()` 已照這個改。
  1b13564 照字面的凍結中，因此改判通過的：bayes 23 案、g194、g285 的模組 2、ML 參考的 g065（ν = 0）、g244。
- `jaba_vi()` 的配適（g022、g023、g423、g425）不是眾數，不判閘門（kind = vi）。

**cut 的閘門按模組判（研究組 U3、TD30 補充）**
- cut 的估計值本來就不是完整模式的眾數（g294 到 g299 在完整模式上的 decrement 是 1 到 4），所以不在完整模式上判。
- 兩步 ML：
  - 模組 1：在模組 1 自己的目標函數上判（`fit$modular$stage1$opt$polish`）；
  - 模組 2：在 ψ₁ 固定時的條件目標函數上判（第二步配適的 `fit$opt$polish`，ψ₁ 是資料）。
  - 兩個都過，這一案才算過閘門。
- cut bayes：模組 1 是第一步的配適，模組 2 是每一個 ψ 抽樣上的 ELGM（`modular$stage2[[m]]$polish`），全部都要過。
- 修正 SE 用的聯合模式（H₂₁）只算 Hessian，不是眾數，不判閘門。
- 這個定義也寫在 `checks/golden/tools/freeze_fork.R` 的開頭與凍結的 log。

**參考值（TD30 V3）**
- 引擎比較改用分叉版自己的 RTMB 引擎（含 V1、V2）凍結的參考值，在 `checks/golden/ref_fork_<hash>/`。
- 5028497、a5f2cd6 只當歷史對照。

**R2 的預測要重寫**
- 研究組 U3 已經推翻「TMB 在 93 案都過閘門」：照 conv = 0 時不補步的舊行為，非 cut 的 ML 有 18 案 decrement > 1e-5。
- V1 之後每個配適都補一步，結果會不同。新的 R2 預測等 V3 的凍結結果出來再寫（§3.3），寫完 commit 之後才跑 torch。

## 3.3 R2 重新預測（V3 凍結之後、跑 torch 之前）

§0 到 §3.2 不改。這一節取代 §3 的 R2。

**TMB 這一邊（已驗證：checks/golden/ref_fork_b338c92/ml/，guard 版，閘門照 §3.2 的澄清）**
- 範圍內 93 案（ml_ref 的重播：method = "ml"，cut 用 CUT_SE=corrected）：89 案過閘門，4 案不過。
- 不過的 4 案是 g237、g288、g292、g303，補步前後的 ν 都是 NA（`lab/jaba_torch/v3_nu_na.R`、`.log`）：
  - 外層 Hessian 是有限值，但有一個負的特徵值，接近 0：g237、g288、g292 是 -3.7e-5（最大 4.4e3），g303 是 -1.2e-12（最大 50）。
  - 停點的 max|g| 是 4e-5 到 5e-5。
  - 這 4 案都是 cut 測試裡的「完整模式」配適（HolzingerSwineford1939 的 21 參數模式；g303 的 6 參數模式）。外層有一個幾乎平的方向，停點不是嚴格的眾數。所以 decrement 算不出來，閘門不過是對的。
- cut 的 4 案（g238、g289、g293、g304）：兩個模組都過。g289、g293 照原樣（sandwich、md），torch 那邊預期報錯（R4），不進 R2。

**預測（torch 這一邊）**
- 引擎比較（R2 的同一個眾數、R3）只在兩邊都過閘門的案例上做。
- 預測 1：TMB 過閘門的 89 案中，torch 全部過閘門。
  - 理由：外層是同一個目標函數。R1 預測固定 φ 時 fn 相對差 ≤ 1e-12、gr 絕對差 ≤ 1e-8，補步用同一個 `ml_polish()`。
  - 例外：g289、g293 在 torch 報錯（R4），所以實際比較的是 87 案。
- 預測 2：TMB 不過的 4 案，torch 也不過，ν 一樣是 NA。理由：平的方向是模式本身的性質，不是引擎造成的。
- 預測 3：在 TMB 的 p̂，兩個物件的 fn 相對差 ≤ 1e-12（同 §3）。各自 ML 的 nll 相對差 ≤ 1e-9；par 絕對差 ≤ 1e-5，至少 1 案落在 1e-6 到 1e-5 之間（研究組 TE18 E 點）。
- kill（同 §3，寫清楚）：
  - TMB 過閘門而 torch 沒過，任一案；
  - 兩邊都過的案例中，同一個眾數的 fn 相對差 > 1e-8，任一案。
- 預測 2 錯了（torch 在那 4 案過閘門）不算 kill，記成預測錯，並查原因。

**§3.3 附記（研究組 audit_V 之後，跑 torch 之前；上面的預測不改）**
- g237、g288、g292、g303 改標成**不可識別**，不寫成「Hessian 有負特徵值」。
  - 研究組實測（lab/research/review/taskW_nu_na.R、.log）：沿那個方向的梯度是 1e-13 到 1e-16，特徵值比是 8.6e-9 與 2.5e-14。v3_nu_na.log 裡的負號是差分雜訊。
  - 閘門照樣判不過（ν 是 NA）。R2、R3 的引擎比較把這 4 案排除在 par、SE 的比較之外；fn（固定 φ 與同一個眾數）照樣比。
- 預測 2（這 4 案在 torch 也是 ν = NA）是銅板：差分雜訊一翻號，Cholesky 就過得去，ν 就會有值。結果照實記下，對錯都不影響 kill。
- 預測 3 的「至少 1 案 par 差在 1e-6 到 1e-5 之間」是補步之前（TE18 E 點）的預測。V1 之後兩邊都補一步，par 差很可能都小於 1e-6，所以這一句很可能落空。照實記下。
- 閘門的邊角情形（研究組第 4 點）已經改成兩邊一致：conv ≠ 0 而且 ν = 0（或 NA）時，`newton_check()` 也把這次補步照補步的格式記進 `opt$polish`。以前沒記，閘門判 fail；同樣的情形在 conv = 0 時（g065）判 pass。
- 研究組建議 ML 最多補 3 步、每步重算 Hessian（g347、g348 補一步只從 5.7e-4 降到 2.0e-4）。這會改到使用者看得到的行為，等使用者決定，這次不改。

## 5. 結果（2026-12-07，commit 083cb2c 的程式碼；照實抄數字，預測不改）

- 輸出位置：
  - 逐案：`d1_check.R` → `d1_out/`、`d1_check_8.log`、`d1_check_10.log`；
  - 彙總：`d1_summary.R` → `d1_summary.csv`、`d1_summary.log`；
  - R4：`d1_r4.R` → `d1_r4.log`、`d1_r4.csv`，另有 `d1_r4_extra.log`；
  - R6：`d1_r6.R` → `d1_r6.log`；R8、R9：`d1_r8r9.R` → `d1_r8r9_run1/2.*`；g098：`d1_g098_tol.*`。
- 執行條件：
  - 全部經過 guard（TE28）。
  - 逐案檢核在核 8、10 上跑（兩個行程）；同時有 R4、R8 在核 0、1 上跑，研究組的 P2 也在跑。所以 R7 的時間受干擾。R6 一個行程獨占核 8。

**範圍（不在預測裡，先列出）**
- 範圍內 93 案中，torch 報錯 12 案，都沒有回數字：
  - g289、g293：cut 的 se 是 sandwich、md，預期報錯（R4）。
  - g294 到 g299（6 案）：這幾案有 weights。D1 不做加權，報錯是設計上的；但盤點（§0.1）把它們算進範圍內，是盤點的錯。
  - g015、g016、g023、g319：torch 的求值錯誤，入口回報成「起點的目標函數是 NaN」，這個訊息有誤導性。在固定 φ 時 torch 物件本身就出錯：
    - g015、g023 是「Not compatible with requested type: externalptr」；
    - g319 是張量大小不合（960 對 5）。
    - 這是 torch_core 讀模式的缺陷，沒有回數字。
- 所以 R1 到 R3 能比的是 81 案；兩邊都過閘門的是 77 案。

**R1 固定 φ**：預測 fn 相對差 ≤ 1e-12、gr 絕對差 ≤ 1e-8；kill 是 fn > 1e-8 或 gr > 1e-6。
- fn 相對差最大 4.0e-12（g408），超過 1e-12 的有 3 案 → 預測錯，沒有到 kill。
- gr 絕對差最大 **7.37e-5（g098，第一個探測點）**，超過 1e-8 的有 3 案（g098 7.4e-5、g097 1.5e-8、g408 1.4e-8）。
- **照字面，g098 觸發 R1 的 kill（gr 絕對差 > 1e-6）。**
  - g098 是「SE 不隨共變量的尺度改變」的測試，共變量放大了很多倍。
  - 在建模時的 obj$par，TMB 的 max|gr| 是 1.05e7，torch 對 TMB 的 gr 差 3.7e-9，換成相對差約 4e-16。內層停止條件 1e-8、1e-10、1e-12 的結果都一樣（`d1_g098_tol.log`）。
  - 7.4e-5 那一點是 TMB 配適後物件上的 obj$par。那一點的 |gr| 沒有記下。推論：|gr| 同一量級，相對差約 1e-11。
  - kill 門檻是絕對差，沒有考慮梯度的尺度。**要不要算 kill，交給使用者。**

**R2 眾數閘門與同一眾數**（§3.3 的預測）
- 預測 1：TMB 過閘門的案例 torch 全過 → 對。TMB 過、torch 不過的案例是 0。
  - TMB 過 77 案。§3.3 預測 89 案扣掉 g289、g293，即 87 案；少的 10 案是上面報錯的 g294–g299 與 g015、g016、g023、g319。
- 預測 2（不可識別的 4 案 torch 也不過）→ 3 案對、1 案錯：g303 在 torch 過閘門（ν 有值），g237、g288、g292 是 NA。這是研究組說的銅板。
- 預測 3：
  - 同一眾數的 fn 相對差最大 4.06e-12，在預測的 ≤ 1e-12 之外 → 預測錯，kill 門檻 1e-8 沒到；
  - nll 相對差最大 4.2e-14 → 對；
  - par 絕對差最大 6.4e-12（不含不可識別的 4 案）；「至少 1 案在 1e-6 到 1e-5」→ 錯，0 案，§3.3 附記已說很可能落空。
  - 不可識別的 4 案 par 差是 7.9e-8、6.7e-8、1.0e-7、5.9e-5（g303）。照附記不比 par；fn 差 ≤ 1.8e-15。

**R3 SE**：預測常態 ≤ 1e-6；非常態收緊後 ≤ 1e-6，不收緊在 1e-6 到 1e-4。kill 1e-4。
- 常態 65 案：最大 2.18e-7（g386）→ 對。內層 1e-8 時也是 2.18e-7。
- 非常態 12 案：收緊時最大 1.45e-11 → 對；不收緊（1e-8）時最大 3.28e-7 → 預測的 1e-6 到 1e-4 錯了，實際更小。
- 兩邊的 SE 都是 NA 的有 9 案：參數在界限上，例如 g027、g065 的 sigma。
- g238 的修正 SE 不在這次的檢核裡（d1_check 比的是 torch 對 TMB）。對 RTMB ml_ref 與 lavaan 的那一項還沒做。

**R4 報錯**：47 項中 45 項如預期。
- **g220、g243 是「範圍外（分配：cdf）」，torch 卻回了數字。**
  - 這兩案的 ML 模式裡沒有 cdf 分配：盤點用的是 registry 的 torch_scan，來自原本的貝氏呼叫。
  - torch 的數字和 TMB 相同：R1 fn 差 0 與 3e-16，nll 差 0 與 8.8e-16（`d1_r4_extra.log`）。
  - 照字面「任一案回數字」是 kill；但回的是 torch 自己算的正確數字，不是默默用 TMB，錯在盤點。**要不要算 kill，交給使用者。**
- 其餘 29 個範圍外的案例、g289、g293、g238（se 預設 auto）、weights 兩種、blavaan、ELGM、MCMC、fit$model 上的 ELGM、VI、casewise、simulate：都報錯，也寫了原因。
- n_starts = 3 建了 4 個 torch 物件 → 對。
- jaba_pbmi() 報錯，但訊息講的是 weights（pbmi 的內部路徑是加權配適），不是 torch。訊息可以改得更直接。

**R5 內層 Newton**：預測常態平均 ≤ 2 步、其他 ≤ 6 步、最多 ≤ 50 步、最後一次沒有浮點底停止。
- 每案平均步數的最大值是 2.34，最多 5 步。浮點底停止 0 案，最後一次 0 案 → 對。
- 2.34 出自哪一類沒有另外分。

**R6 時間與記憶體**（合成 SEM，核 8，一個行程）
| N | TMB ML / SE / fn+gr / 峰值 | torch ML / SE / fn+gr / 峰值 | ML 倍數 |
|---|---|---|---|
| 301 | 0.18 s / 0.07 s / 2.2 ms / 0.52 GB | 48.1 s / 8.8 s / 245 ms / 0.54 GB | 267 |
| 2000 | 0.82 s / 0.27 s / 11 ms / 0.57 GB | 48.7 s / 9.7 s / 248 ms / 0.62 GB | 59 |
| 10000 | 4.91 s / 2.08 s / 44 ms / 0.87 GB | 71.7 s / 26.4 s / 361 ms / 0.97 GB | 14.6 |
- 預測 N 10000 時 fn+gr 100 到 250 ms，實際 361 ms → 錯。ML 倍數預測 2 到 6 倍，實際 14.6 倍 → 錯。
- **照 T1b 的規則（時間 > 2 倍）R6 kill，和預測一樣會 kill。** 記憶體 1.11 倍 → 對（0.9 到 1.4 倍）。
- TMB 的 ML 從 §0.2 的 2.48 s 變成 4.91 s，是 V1 一律補步多算的一個外層 Hessian（推論）。
- torch 在 N 301 與 2000 都要約 48 s：固定開銷佔大部分（推論）。nll 兩邊差 7e-12（N 10000）。

**R7 golden 大小的時間**（受干擾）
- torch 對 TMB 的倍數中位數 59.5。
- 多出最多的是 g237：92 s。多出 60 s 以上的有 g237、g238、g288、g292（都是 HolzingerSwineford 的 21 參數 SEM）→ 照 §3 算異常，要找原因。
- 預測 g238 torch 5 到 15 s，實際 62 到 76 s → 錯。

**R8 可重現**
- 同一個行程新建物件：g238 的 nll 差 5.0e-12（相對 2e-15），另 4 案 0 → 預測 ≤ 1e-12 照絕對差錯了，kill 1e-8 沒到。
- 兩個行程：g238 差 9.1e-13，另 4 案 0 → 預測 ≤ 1e-10 → 對。

**R9 fit$model 用 tmb 重估**
- 4 個非 cut 案（g244、g257、g275、g276）nll、par 都逐位相同，沒有建 torch 物件，標成 tmb → 對。
- g238（cut）的比法不對：拿 torch 配適的第二步模式（ψ̂ 來自 torch 的第一步）去比 TMB 第二步的模式，兩個 ψ̂ 本來就差約 1e-12，所以不逐位相同（nll 差 1.1e-10）。這一案不算數。

**總結**
- 照字面觸發 kill 的有兩項，都要使用者決定：
  - R1 的 g098：絕對門檻碰上 1e7 量級的梯度；
  - R4 的 g220、g243：盤點錯，torch 算對了。
- R2、R3、R5 沒有 kill。R6 照預期 kill（使用者已同意 R6 kill 也合併）。
- 程序上的偏離：D1 第二、三步在跑 R1–R5 之前就 commit 到 main 了（cc66511）。torch 只有明寫時才用，auto 不選，不影響預設行為。
- 要修的缺陷：
  - g015、g016、g023、g319 的 torch 求值錯誤；
  - 報錯訊息被 check_start_objective 包成「NaN at start」；
  - R7 的 4 案異常慢；
  - jaba_pbmi() 的訊息。

## 6. 任務 Y 與 TE34（2026-12-07，§5 之後；§5 的預測與數字不改，這裡只補記）

**使用者的決定（TD34、TD35）與研究組的審查（audit_X，TE34）**
- ML 維持只補一步。
- R4 的 g220、g243 不算 kill，錯在盤點。
- g098：研究組量到第一個探測點的相對差是 7.0e-12，D1 合併。
- R1 的門檻改成兩條，兩條都要成立：
  1. ‖Δgr‖∞ / max(‖gr‖∞, 1) ≤ 1e-10；
  2. 每個元素的絕對差 ≤ 1e-6。
  - §3 原本的 R1 門檻（gr 絕對差 kill 1e-6）由此取代。

**新 R1 門檻照字面重算（已驗證，`d1_r1rel.R` → `d1_r1rel.csv`、`d1_r1rel.log`）**
- 範圍內 87 案。探測點和 d1_check 相同：TMB 配適後模式的 obj$par 與 1.01 p + 0.01；cut 兩個模組各一次。
- **torch 用預設的內層停止條件（1e-8）時，兩條門檻都有案例不過：**
  - 第一條有 7 案超過 1e-10：g015、g016、g023、g043、g097、g319、g408，最大 1.44e-9（g015）。
  - 第二條有 1 案超過 1e-6：g098，7.4e-5。它的相對差只有 7.0e-12，是 g098 的大分量（|g| ≈ 1e7）讓絕對差變大。
- 內層收緊到 1e-12 時：
  - 第一條全部 ≤ 1e-10，最大 4.0e-11（g023）。**g023 是邊界案例**（任務 Z1b，研究組 audit_Z1 §4.1）：研究組在同一點、同一內層容忍度量到 c1 9.2e-11，是門檻的 0.92 倍。內層停點稍有不同就可能跨過 1e-10；之後內層有任何改動，都要先看這一案；
  - 第二條仍然只有 g098 不過，1.7e-6，在第二個探測點，相對差 1.3e-13。
- 推論：第一條超出的 7 案，差異來自內層停止條件；收緊後 rel 都落到 4e-11 以下。
- **照字面，g098 不符合新門檻的第二條。** 這和「g098 合併」的決定互相衝突，請使用者或研究組決定：
  - 第二條是不是只針對 |g| 不大的分量；
  - R1 要用預設內層還是 1e-12。
  - 程式沒有因此改動。

**盤點改成實際求值（研究組 audit_X §2.3，已驗證，`d1_inventory.R` → `d1_inventory.csv`、`.log`）**
- 做法：
  - 124 個純 Laplace 案例，用 ML 重播的模式（同 d1_check）在 φ₀ 建 torch 物件，求一次 fn 與 gr，和 TMB 比；
  - cut 案例先用 TMB 配適兩步，兩個模組各比一次；
  - 呼叫裡有 weights，或 cut 寫了 sandwich、md、auto 的，列為範圍外。
- `d1_cases.R` 改成讀這份結果；依名字的舊分類留在 `why_scan` 欄。
- 結果：範圍內 87 案、範圍外 37 案。範圍內的案例在 φ₀ 上 fn 相對差最大 2.2e-15，gr 最大 3.8e-11（以 max|g| 正規化）。
- 和舊盤點相比，改了 10 案：
  - g220、g243 改進範圍內；
  - g294–g299（weights）改成範圍外；
  - g289、g293（cut 的 se 是 sandwich、md）改成範圍外。R4 照舊另外驗它們會報錯。
- g015、g016、g023、g319 修好之後在範圍內（見下一段）。

**torch_core 的兩個缺陷（研究組 audit_X §2.2 確認的原因；已修）**
1. g015、g016、g023：
   - 原因：make_t_dist() 沒有 `dbin_logit`，求值時掉到 RTMB 的 `.d_dbin_logit`，張量被送進 `RTMB::dbinom_robust`。
   - 修法：
     - 補上 torch 版：lchoose(size, x) + x·η − size·softplus(η)；
     - 二項的 `size` 引數當資料，留在 R（torch_num_consts）；
     - torch_prepare 檢查每個 `.d_*` 都有 torch 版，沒有就在建物件時報「the distribution … has no torch version yet」。
2. g319：
   - 原因：`Q[cbind(i, k)]` 的 Q 被轉成二維張量，cbind 索引被當成切片。
   - 修法：二維的數值常數改成 `jconst` 類別，`[.jconst` 在 R 裡取子集再轉成 float64 張量（NAMESPACE 加 S3method）。
3. 錯誤訊息：
   - torch_laplace_engage() 建好物件後先在 φ₀ 求一次 fn。出錯時報「cannot evaluate this model at the starting values (原因). This is a limitation of the torch engine, not of the starting values」。
   - check_start_objective() 遇到 torch 物件的錯誤也照實報出，不再顯示「起點是 NaN」。TMB 的路徑不變。
- 測試：test-torch-laplace.R 多了兩個區塊。
  - binomial logit 與 Q 矩陣的 inprod 對 TMB 比 fn、gr，並驗證沒有 torch 版的分配（binomial probit）會報錯；
  - 用 mock 模擬 φ₀ 求值出錯，檢查報錯訊息。
- 這幾案的 R1–R3 重跑（`d1_check_Y.log`，`d1_out_Y/`；第二個表在預設內層停止條件下，以 max|g| 正規化）：

| 案 | R1 fn | R1 gr 絕對 | 閘門 TMB / torch | 同一眾數 fn | nll | par | SE（內層 1e-12） |
|---|---|---|---|---|---|---|---|
| g015 | 9.6e-12 | 1.2e-8 | 過 / 過 | 5.1e-13 | 2.1e-15 | 2.6e-14 | 2.6e-13 |
| g016 | 9.6e-12 | 1.2e-8 | 過 / 過 | 5.1e-13 | 1.6e-15 | 2.6e-14 | 1.7e-13 |
| g023 | 4.5e-12 | 1.2e-8 | 過 / 過 | 2.1e-12 | 1.1e-15 | 3.4e-14 | 6.5e-12 |
| g319 | 1.3e-12 | 1.2e-7 | 過 / 過 | 1.2e-12 | 8.4e-13 | 3.7e-13 | 1.1e-11 |
| g220 | 0 | 3.9e-14 | 過 / 過 | 0 | 0 | 4.4e-16 | 8.1e-14 |
| g243 | 3.1e-16 | 2.1e-14 | 過 / 過 | 1.1e-15 | 1.1e-15 | 5.6e-17 | 1.1e-13 |

| 案 | 新 R1 第一條（rel） | 第二條（abs） |
|---|---|---|
| g015、g016 | 1.4e-9（不過） | 1.2e-8 |
| g023 | 1.4e-9（不過） | 1.2e-8 |
| g319 | 2.6e-10（不過） | 1.2e-7 |
| g220、g243 | ≤ 1e-13 | ≤ 4e-14 |

- 內層收緊到 1e-12 時，第一條都過，最大 4.0e-11。
- 其餘 81 案沒有重跑整個 d1_check。改動只動到二項分配、二維常數、size 引數這三種情形；盤點在 φ₀ 上對 87 案的比較（fn ≤ 2.2e-15）顯示沒有回歸。
- 推論：沒有用到這三種情形的案例，數字不變。

**§5 的更正**
- 「逐位相同」：TMB 這一邊的 nll 和 ref_fork_b338c92 的 ML 參考值相比，93 案裡只有 2 案逐位相同，最大相對差 2.4e-15（研究組 audit_X §2.5，已驗證）。§5 與先前的回報裡，凡是「和 ref_fork 逐位相同」的說法都應讀成「差 ≤ 2.4e-15」。原因沒有拆開。
- R3 不收緊（內層 1e-8）時的最大值 3.28e-7 出自 g043。g043 的密度是 dbern_logit 加 dnorm，屬於非常態，所以 §5 把它放在非常態的段落是對的，在這裡補寫明。
- R7：研究組查過，HolzingerSwineford 那 4 案多出的時間，是每次求值約 0.27 s 乘上約 333 次內層求解，不算異常。這一項我們沒有碰。
- 這一輪全部改動之後：golden ref=fork 435 / 435，436 案的相對差和改前逐案相同（`y_golden.log`、`y_golden_result.csv`）；12 個測試檔逐檔全過（`y_tests.log`）。

**任務 Y2：用 TD37 的新門檻重算 R1（2026-12-07；程式碼不改，已驗證，`d1_r1rel_td37.R` → `.csv`、`.log`）**
- 新門檻，兩條都要成立：
  1. ‖Δgr‖∞ / max(‖gr‖∞, 1) ≤ 1e-10；
  2. 每個元素 |Δg_i| ≤ 1e-6 × max(|g_i|, 1)，|g_i| 取 TMB 的值。
  - 主判定用 torch 內層 1e-12。
  - 範圍和探測點同 d1_r1rel：87 案、每案兩點，cut 兩個模組各算一次。csv 每個元素存一列，共 690 列。
- **結果：87 案全部通過，沒有 kill。**
  - 內層 1e-12 下：第 1 條最大 3.95e-11（g023），第 2 條最大 3.95e-11（g023）。
- 只記錄、不當判定：預設內層 1e-8 下，第 1 條最大 1.44e-9（g015），超過 1e-10 的有 7 案，和前面那次相同；第 2 條最大 1.13e-8（g023），沒有超過 1e-6 的。
- g098（內層 1e-12）：
  - 第 1 條 1.30e-13；
  - 第 2 條 1.55e-11，出在 |g_i| 小的分量。
  - 預測說第 2 條約 1.3e-13，錯了；實際 1.55e-11 仍遠低於門檻，通過的結論不變。
- 程序上的更正：
  - 第一版腳本先算 1e-12、再算預設內層。1e-8 那次因此從 1e-12 的解暖啟動，兩種內層算出一樣的值。
  - 改成先算預設內層，再收緊到 1e-12。主判定不受影響：兩個版本的 1e-12 結果相同，最大都是 3.95e-11。
