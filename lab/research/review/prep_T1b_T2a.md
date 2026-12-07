# T1b 與 T2a 的事前準備（任務 G，研究組，2026-12-07）

沒有動 `lab/jaba_torch/`。工程組的檔案只讀，要讀的 rds 先複製到 `lab/research/review/prepG/`，所有程式、log 與參考值都在那裡。

核的分配照 TD10：
- 計時的行程只放在核 6，核 7 空著。批次 Cholesky 與 ELGM 參考值都是這樣跑的。
- 只算數值的工作（qcheck、表格）放在 6 或 7。
- 單執行緒 BLAS，`ulimit -v 12000000`。

標記：**已驗證** 表示實際跑過或讀到原始碼；**推論** 表示沒有直接驗證。

## 0. 先講結論：三件會改變計畫的事

1. **jaba 沒有「區塊對角的 louis」可以照抄（已驗證，讀 a5f2cd6 快照）。**
   - louis 的區塊只用在逐列導數的著色。Hessian 是稠密的 k × k，Cholesky、行列式、反矩陣都對整個矩陣做（`R/louis.R:400`、`:447`、`:573`、`:592`）。
   - C1 在 auto 下走 TMB 的稀疏 Laplace：`louis_dispatch()` 要求耦合超過 50%（`louis.R:899-901`、`engine_tmb.R:52-61`）。
   - research_T1.md §1.3 說「jaba 的 louis 是區塊對角」是我說錯了，已在該節加勘誤。
   - 所以 T1b 的參考引擎是 **TMB 的稀疏 Laplace**，不是 RTMB louis。
2. **兩種 C1 的接法不同，其中一種現在根本接不上 torch（已驗證）。**
   - `louis_dispatch()` 只在 `adaptive_obj()` 裡被呼叫（`casewise.R:798`、`:814`），也就是只有「SR 求積加 Laplace」的模式會走到 torch 的掛鉤。
   - golden 的 C1 多數是**純 Laplace**（θ 或因素直接放 `laplace()`，沒有 SR）。例如 HS CFA、EFA、2PL θ-Laplace，以及 SAM 的兩個測量區塊。
   - 這些模式 jaba 在建模時就交給 TMB，torch 的掛鉤碰不到。
   - T1b 要先決定：torch 要不要取代「建模時的 TMB Laplace」。這是新的掛鉤，見 §1.6 的 D1。
   - T2a 的 cut 與 SAM，在 golden 裡全部是 C1。所以 **cut 與 SAM 要等 T1b**，T2a 現在只能先做 TPPCM 的 ELGM（§2.1）。
3. **SR 加 Laplace 的 C1，torch 對 TMB 參考值的差會落在求積誤差的量級，不是 1e-10（已驗證）。**
   - 原因：louis 用後驗動差當求積中心，TMB 路徑用聯合眾數（`louis.R:910-914` 的註解）。兩者是不同的近似。
   - 同一個 RTMB 裡切換 louis 和 TMB：x003 的 Δnll 是 −2.8e-7，x005 是 −3.1e-6（`prepG/qcheck_*.log`）。
   - 工程組的題組 Rasch N 200：torch 對 TMB 是 −2.66e-6（`prepG/c1_eng_cmp.log`）。
   - 三個 golden 案例的 |nll(2q) − nll(q)|：g190 3.0e-6、g339 1.4e-5、g359 1.3e-3。
   - 這些都大於 TE05 的 1e-6，所以這類案例的門檻要另訂（§1.4）。

## 1. T1b：Laplace 層改成區塊對角（每人一塊）

### 1.1 檢核組（11 個 golden 加 2 個合成）

挑法：
- 從 registry 的 C1 145 案（`prepG/c1_cases.csv`）挑，涵蓋 Mplus 類別 M1、M2、M7、M14、M16。
- 涵蓋兩種接法（純 Laplace、SR 加 Laplace）和三種區塊大小（1、2 到 4、稠密 30）。
- 加一個應該拒絕的案例。
- 參考值：ML 用 `checks/golden/ml_ref/full/`，容忍規則用 `stability.csv` 的 ml_tol；固定點用 golden 的 fn。

| 編號 | id | Mplus | 接法 | 區塊（個數 × 大小） | 外層參數 | RTMB ML 時間 / 峰值 | stability | 為什麼選 |
|---|---|---|---|---|---|---|---|---|
| 1 | g032 | 其他（2PL，θ 放 Laplace） | 純 Laplace | 1000 × 1 | 10 | 1.24 s / 0.45 GB | 穩定 | golden 裡最大的 C1 |
| 2 | g319 | 其他（序位混合、LLTM） | 純 Laplace | 316 × 1 | 6 | 0.77 s | 穩定 | 非常態的列密度 |
| 3 | g350 | M1 單因子 CFA | 純 Laplace | 300 × 1 | 12 | 0.16 s | 穩定 | M1 的代表，scatter_ok |
| 4 | g349 | M7 EFA | 純 Laplace | 301 × 2 | 35 | 0.54 s | 穩定 | 2 維區塊，外層參數最多 |
| 5 | g389 | M16 | 純 Laplace | 150 × 1 | 3 | 0.06 s | 穩定 | 二元資料、尺度很小 |
| 6 | g373 | M14 隨機斜率 | 純 Laplace | 30 × 3 | 9 | 0.19 s | **不穩定** | 3 維區塊；用「只比 nll」的規則 |
| 7 | g223 | M14 巢套 | 純 Laplace | 20 × 4 | 4 | 0.07 s | 穩定 | 4 維區塊（兩層巢套併成一塊） |
| 8 | g339 | M14 人與題目交叉、DIF | SR + Laplace | 30 個 Laplace 元素；Louis 下推論是 1 × 30 稠密 | 9 | 3.29 s | 穩定 | 區塊發現要能判出「整個是一塊」 |
| 9 | g359 | M2 | SR + Laplace（q = 5） | 10 個 Laplace 元素（Louis 下的結構待判） | 5 | 0.29 s | 穩定 | 求積誤差最大（1.3e-3），檢驗 §1.4 的規則 |
| 10 | g190 | M14 三層 | SR + Laplace | 25 個 Laplace 元素（Louis 下的結構待判） | 8 | 0.52 s | 穩定 | 巢套求積加 Laplace |
| 11 | g008 | M1 HS CFA 三因子 | 純 Laplace（mvn） | 301 × 3 | 30 | 1.30 s | 穩定 | **應該拒絕**：多變量常態列密度 torch 還沒有（T3a），要報錯或退回 RTMB，不能算錯 |
| S1 | 合成：題組 Rasch（工程組 `t1b_c1.R`） | M2 類 | SR + Laplace | N × 2，N = 1000、2000 | 11 | TMB：N 1000 18.4 s、1.33 GB | — | 大的那個；稠密原型 N 1000 跑 13 分被砍、5.9 GB |
| S2 | 合成：2PL θ 放 Laplace，N 2000 × J 20 | M2 | 純 Laplace | 2000 × 1 | 40 | 待量 | — | 大的純 Laplace |

- 規模的問題：golden 最大的 C1 只有 1000 個 1 維區塊（g032），RTMB 1.2 秒就跑完。golden 只能驗精度和介面，速度與記憶體只能靠 S1、S2。
- 其他 C1 不選的原因：
  - MOD 類 80 案留給 T2a。
  - g014、g334、g385 是 mvn 或 row_loop，和 g008 同一類。
  - 「其他」類的 1 維小例子和 g032 同型。

### 1.2 jaba 的做法，以及 torch 要新寫什麼（已驗證，讀碼）

| 部分 | jaba 怎麼做 | torch 可以照抄嗎 |
|---|---|---|
| 區塊的發現 | `louis_plan()`：`unit_labels()` 的 union-find，讀同一筆資料的元素併成一塊（`louis.R:61-70`）。`louis_blocks()` 檢查「每個列單位只讀一個區塊」「外層參數只屬於一塊」（`:106-133`） | 可以，規則照抄。但要加一步：**同一個求積單位（θ 的人）讀到的區塊要再合併**，因為 Var 項 crossprod(√π (D − Ḡ)) 會耦合它們。g339 應該就是這樣（推論）：30 個題目效果被每個人讀到，Louis 下會變成一個稠密塊 |
| 逐列導數 | CPR 著色：z_c 同時移動所有區塊的第 c 個元素（`louis.R:12-14`） | 原型已經有（`jt_hess_part` 的 n_pass），本來就和區塊數無關 |
| Hessian 的存法 | 稠密 n_xl × n_xl（`:400`） | **不行**。原型的 dd 是 [n_p, k, n_t]、bb 是 k²。題組 N 2000 時 k = 4000，dd 單是 640 MB，而且隨 N² 長。要改成 [n_blk, c, c] 和 [n_p, c, n_t] |
| Cholesky、log det、solve | 整個 k × k | 新寫：批次 `linalg_cholesky`（§1.3） |
| C1 的預設引擎 | TMB 稀疏 Laplace（auto 門） | 參考值就是它（§1.4） |

### 1.3 R torch 0.17 的批次 Cholesky（已驗證，`prepG/batch_chol.R`、`.log`，核 6）

- 有：`linalg_cholesky`、`linalg_cholesky_ex`、`linalg_slogdet`、`torch_cholesky_solve`、`linalg_solve_triangular`，都接受 [B, d, d]。
- **可以反傳**：
  - 批次 log det = 2 Σ log diag(L) 對 A 的梯度，和 base R 逐塊的 A⁻¹ 差 2.2e-16。
  - `autograd_grad(..., create_graph = TRUE)` 再反傳一次（二階），值有限。
  - PyTorch 的 Cholesky 梯度只用下三角，這裡對稱矩陣的原始梯度也直接對上，沒有要對稱化。
- **不正定的塊**：`linalg_cholesky_ex` 逐塊回 info（實測 `0 0 2 0 0`），不會整批丟錯；`linalg_cholesky` 則整批丟錯。所以逐塊阻尼要用 `_ex`。
- **速度**（單執行緒，每次的秒數）：

| 區塊數 × 大小 | k | 批次（chol + solve + logdet） | 含反傳 | torch 逐塊迴圈 | base R 逐塊迴圈 | torch 稠密 k × k |
|---|---|---|---|---|---|---|
| 2000 × 1 | 2000 | 0.0004 | 0.0010 | 0.084 | 0.008 | 0.073 |
| 2000 × 2 | 4000 | 0.0006 | 0.0016 | 0.084 | 0.007 | 0.525 |
| 2000 × 3 | 6000 | 0.0006 | 0.0022 | 0.072 | 0.008 | 1.57 |
| 2000 × 6 | 12000 | 0.0010 | 0.0042 | 0.169 | 0.018 | — |
| 20000 × 2 | 40000 | 0.0034 | 0.011 | — | 0.077 | — |
| 20000 × 6 | 120000 | 0.0082 | 0.036 | — | 0.093 | — |

  - 2000 × 2 的批次比稠密快約 900 倍，比 torch 逐塊迴圈快 140 倍。逐塊迴圈每塊約 40 µs，就是 E46 的每運算開銷。
  - 線性代數不會是 T1b 的瓶頸，時間會在求值器和 Hessian 的著色次數上（§1.5 P-T1b-3）。
- **float32 陷阱又出現了（已驗證，`prepG/batch_chol_dbg.log`）**：
  - `2 * torch_log(diag)$sum()` 的結果是 **Float**，log det 差 2.1e-6（相對 9e-9）；寫成 `$sum() * 2` 或 `$mul(2)` 就是 Double，差 0。
  - 這和工程組 T1 的 probe_dtype 是同一個陷阱（R 純量 × 0 維 float64）。
  - 區塊版的 log det 一定會寫到這一行，要在程式裡斷言 dtype。

### 1.4 精度：參考值與門檻（建議，等工程組回應）

| 案例類 | 固定點 | ML | 理由 |
|---|---|---|---|
| 純 Laplace（1–7、S2） | fn 相對差 ≤ 1e-8（golden_port §3：RTMB 自己重跑 Laplace 案就有 1e-10 到 3.4e-10 的差） | stability.csv 的規則：穩定案 \|Δnll\| ≤ 1e-6、\|Δpar\| ≤ 1e-3 SE、SE 相對差 ≤ 1e-3；g373 只比 nll | 同一個 Laplace 近似，差的只有內層容忍度 |
| SR + Laplace（8–10、S1） | **對 RTMB louis**（強制 `laplace_engine = "louis"`）：fn ≤ 1e-10。louis 拒絕時（例如 S1：「b read by more than one Laplace block」），改成**在 TMB 磁帶的中心上**比（`with_centre`），fn ≤ 1e-10 | 對 TMB：\|Δnll\| ≤ max(1e-6, 2 × \|nll(2q) − nll(q)\|)，\|Δpar\| ≤ max(1e-3 SE, 2 × shift_se)。三個 golden 的 shift_se：g339 2.1e-5、g359 1.7e-4、g190 8.7e-5（`prepG/qcheck_a.log`） | §0 第 3 點：兩種求積中心是不同的近似，差在求積誤差的量級 |
| 拒絕（11） | 要報錯（jt.strict）或退回 RTMB 並提示 | 同左 | 不能默默算錯 |

### 1.5 事前預測與 kill（研究組的預測，寫完不改）

| 編號 | 預測 | kill（任一成立就推翻我的預測） |
|---|---|---|
| P-T1b-1 精度，純 Laplace | 7 案的固定點 fn 相對差都 ≤ 1e-10，ML 都過 stability 規則 | 任一案固定點 > 1e-8，或穩定案 ML 不過 |
| P-T1b-2 精度，SR + Laplace | torch 對 TMB 的 ML \|Δnll\| 落在該案 \|nll(2q) − nll(q)\| 的 0.1 到 10 倍之間，而且 torch 的 nll **較低**（同 x003、x005、題組的方向）。在 TMB 中心上的固定點比，差 ≤ 1e-10 | 三案都 \|Δnll\| ≤ 1e-7（表示兩種中心其實一樣，我的解釋錯了）；或方向相反 |
| P-T1b-3 時間在哪裡 | S1 N 2000 的 fn + gr 剖析：Cholesky、log det、solve 合計 < 5%。主要是 grad_psi 和 Hessian 的著色次數 | 線性代數 > 20% |
| P-T1b-4 時間對 TMB | S1 N 2000 整個 ML：torch / TMB = 1 到 3（**torch 比較慢**）。TMB 的稀疏 Laplace 對區塊對角已經很省；T1a 對 RTMB 快，是因為 RTMB louis 的 lse 磁帶大，C1 沒有這個優勢 | 比值 < 0.7 或 > 5 |
| P-T1b-5 記憶體對 TMB | S1 N 2000 的峰值：torch / TMB = 0.6 到 1.5。design 的「低於 RTMB 一半」**不會過** | 比值 < 0.5 或 > 2 |
| P-T1b-6 記憶體隨 N | 區塊版峰值隨 N 線性成長（N 1000 → 2000 增加不超過 2.3 倍）。稠密原型是平方：dd 是 N × 2N × n_t | 增加超過 3 倍 |
| P-T1b-7 逐塊阻尼 | 每塊各自的 tau（cholesky_ex 的 info）比全域 tau 少走步數。一個遠端的人（例如全對）不應拖慢其他 1999 個人 | 兩者步數差 < 10% |
| P-T1b-8 拒絕 | g008 在 jt.strict 下報錯、訊息指出 mvn；非 strict 時退回 RTMB，nll 和 ml_ref 相同到 1e-12 | 回了數字而且和 ml_ref 不同 |

- 照 P-T1b-4、P-T1b-5，**design 的 T1 速度與記憶體門檻，在 C1 上預計不會過**。
- 這不代表 T1b 失敗：T1b 的目的是讓 C1 能進 torch 的管線（T2b 的批次 ELGM、cut 的第二步），不是贏 TMB。
- 建議 T1b 的門檻改成「torch ≤ 2 倍 TMB 時間、≤ 1.5 倍 TMB 記憶體」，加上 §1.4 的精度。這要使用者決定。若維持原門檻，依我的預測 T1b 會被 kill，那就應該讓 C1 留在 TMB，torch 只接稠密的 louis 路徑。

### 1.6 要先決定的設計問題

- **D1**：純 Laplace 的 C1（1 到 7、S2、SAM），torch 要不要接？
  - 要接，就得在建模時取代 TMB 的 Laplace，也就是新的掛鉤，不是 `louis_dispatch()`；這屬於分叉版的前端或 IR 工作。
  - 不接，T1b 只剩 SR 加 Laplace（8 到 10、S1），golden 裡能驗的只有 3 案，而且 T2a 的 SAM（g238，純 Laplace）就沒有 torch 版。
- **D2**：SR 加 Laplace 的 C1，若 RTMB louis 拒絕（S1 就是），參考值用 §1.4 的「TMB 中心固定點」加「求積誤差容忍」，或請 jaba 放寬 `louis_blocks()` 的條件。後者要動 jaba。

## 2. T2a：ELGM 逐點計算，加 cut ML 與 SAM

### 2.1 檢核組（三層）

| 層 | 案例 | torch 走哪裡 | 參考值 |
|---|---|---|---|
| A：現在就能做（louis 稠密路徑） | **TPPCM 400 × 10**（d = 6，product k = 3，729 點）；TPPCM 2000 × 20 只計時 | louis 掛鉤 | 本節表 2.2（RTMB auto，bayes 版會走 louis），另加強制 louis 一份 |
| B：等 T1b（與 D1） | GLMM（bench/elgm，25 個 1 維 Laplace 塊，d = 7）、g393（Laplace，眾數在邊界）、g025；cut：g242、g234（多層 Rasch，SR + 學校 Laplace）、**g238（global SAM，HS，純 Laplace 301 × 2）**、g301（V3 Laplace cut） | C1 | 表 2.2；cut 的 ml_ref；g238 另有 lavaan 0.7.2 的值（見下） |
| C：不應該變（torch 不介入或要拒絕） | eight schools（沒有內層）、g400 與 2PL 3000 × 8（只有 SR，沒有 Laplace，掛鉤不會被呼叫）、g189（cdf，torch 沒有）、g289（cut sandwich，要 casewise，屬 T4） | 不介入或拒絕 | 表 2.2；結果要和 RTMB **逐位相同** |

- g238 的 lavaan 參考值（已驗證，讀 `tests/testthat/test-l4-cut.R:85-93` 的註解；那是 jaba 測試裡記下的 lavaan 0.7.2 結果，這次沒有重跑 lavaan）：
  - beta 0.38845，textual 殘差變異 0.84911。
  - naive SE 0.07198；twostep SE 0.08705（observed）或 0.07810（expected）。
  - jaba 的修正 SE 是 0.08751。
- bench/elgm 的 `grids.csv`、`timing.csv` 是 2026-12-05 的 commit 9a0bd9b / 2f0e064、6 核跑的，比 a5f2cd6 早。之後預設格點改了，例如 GLMM 從 sparse 3（120 點）變成 nHe 4（407 點）。**那些數字不能當 T2a 的引擎對照**，只能當「格點方法本身的誤差」參考。所以我在 a5f2cd6 上、單核重跑了表 2.2。
- bench/modular 的 4 支程式是覆蓋率模擬，快照裡沒有輸出。它們的模式可以借來當大一點的 cut 案例（例如 `marker_scale.R`，n = 2000），但 T2a 的引擎對照用 golden 就夠。

### 2.2 RTMB 端 ELGM 參考值（已驗證，a5f2cd6，核 6 單核，`prepG/elgm_ref/*.rds`、`elgm_ref.log`）

- 每案都是 `set.seed(11)` 後呼叫 `jaba_elgm(model)`，用 jaba 的預設格點。
- 引擎欄位**不可信**，已作廢。`elgm_ref.R:90` 讀 `obj$jaba_louis$engine`，但 louis 物件的 `jaba_louis` 沒有 engine 這個元素（`louis.R:843`），所以永遠退回「laplace」。這是我的錯。
- 計時是單核（核 6，核 7 空著）。tppcm400_louis 執行期間，我在核 7 跑過兩次各約 2 秒的讀檔，影響可忽略。

| 案 | 層 | 格點 | log p(y) | build 秒 | elgm 秒 |
|---|---|---|---|---|---|
| eight（eight schools） | C | product k = 5 | −32.529850978 | 0.8 | 0.6 |
| glmm（bench/elgm） | B | sparse nHe level 4，407 點 | −193.347273964 | 1.0 | 1.2 |
| g025 | B | product k = 5 | −37.512270552 | 0.0 | 0.1 |
| g393 | B | product k = 5 | −213.122859553 | 0.0 | 0.1 |
| g400 | C | product k = 5 | −208.955229218 | 0.0 | 0.5 |
| g189（cdf） | C | sparse level 4，609 點 | −199.541587335 | 0.1 | 1.7 |
| tppcm400（auto） | A | product k = 3，729 點 | −4844.580964330649 | 1.8 | **679.3** |
| tppcm400_louis（control 強制 louis） | A | product k = 3，729 點 | −4844.580964330649 | 1.7 | **646.2** |
| twopl3000（bench 2PL） | C | 16 個外層參數，jaba 改用 sparse level 4，約 5057 點 | 沒跑完，我停掉了 | | |

這張表帶出四件事：

1. **auto 和強制 louis 的 TPPCM 結果逐位相同**（已驗證）。
   - log p(y) 差 0，後驗摘要表每個數字差 0。
   - 推論：兩次都走 louis。理由是 `louis.R:887–901` 的 auto 條件：bayes = TRUE、Laplace 元素 60 個（log_a、b 各 10 × 3）、稠密。這三條 TPPCM 都符合，auto 本來就會選 louis。
   - 如果兩次都走 TMB，louis 與 TMB 應該差在求積誤差的量級（§0 第 3 點），不會逐位相同。
   - **任務 I 已確認（已驗證，`taskI/engine_check.R`、`.log`）**：用同一個 TPPCM 400 × 10，對 `louis_dispatch` 加 trace，並在 `freeze_adaptive()` 與 `jaba_elgm(k = 1)` 的結果上呼叫 `is_louis()`。
     - auto 和 control 強制 louis 兩種設定下，`louis_dispatch` 都呼叫 2 次、都回傳 louis 物件，`is_louis(obj)` 都是 TRUE。
     - 所以上表兩列 TPPCM 都是 **louis**。P-T2-1 的參考值可以直接用，不再是「推論」。
     - k = 1 時兩種設定的 log p(y) 差 6.3e-8（−4844.710551613 對 −4844.710551550）。729 點時則逐位相同。這個差異的來源沒有追。
2. **層 A 的 RTMB 基準約 650 到 680 秒，約每個格點 0.9 秒**（已驗證，單核）。
   - 這是 torch 要比的數字。
   - 2000 × 20 的 ELGM 沒有跑。推論：每點的成本至少放大 10 倍（人數 5 倍、題數 2 倍），外層維度若仍 ≤ 6，總時間約 2 小時以上。這不適合當單核的檢核案，只拿來計時。
3. **twopl3000 的外層有 16 維，jaba 自動改用約 5057 點的 sparse grid。**
   - 照 TPPCM 的每點成本推，要 1 小時以上，所以我停掉了它。
   - 它在層 C，只需要「torch 沒介入、結果逐位相同」，不需要獨立參考值，用同一個 a5f2cd6 跑兩次比就可以。
4. **其他案都在 2 秒內。**
   - 這些案的 ELGM 時間被 R 的額外負擔主導，torch 不會有優勢。
   - 對這些案只檢精度，不檢時間。
- bench/elgm 的 grids.csv、timing.csv 來自 9a0bd9b / 2f0e064，用 6 核，格點設定也和 a5f2cd6 的預設不同（已驗證，讀 csv 的 commit 欄）。上面這張表才是 a5f2cd6 的基準，舊表不要拿來比。

### 2.3 事前預測與 kill

沿用 research_T1.md §3、§6 的編號，修正的地方標「修」。

| 編號 | 預測 | kill |
|---|---|---|
| P-T2-1（沿用） | TPPCM 400 × 10 的 ELGM：torch 對 RTMB louis 的後驗平均、SD、log p(y) 差都 < 1e-8 | 任一 > 1e-6，或兩邊 NaN 的格點數不同 |
| P-T2-1b（新） | 729 個格點都正常收斂。product k = 3 的節點離眾數不到 2 SD，所以 audit_T1a 說的阻尼差異與「浮點極限 ψ 污染暖啟動」都不會觸發：浮點極限停止 0 次 | torch 有浮點極限停止，或步數比 ML 時的平均多 2 倍以上 |
| P-T2-2（修） | 原本預測 laplace_is 會被默默忽略。**已不成立**：工程組在 jt_louis.R 加了 `is_corr = function(...) stop(...)`（已驗證，讀 diff）。剩下的檢查：T2a 的測試要有一案 laplace_is，確認它報錯 | 測試裡沒有這一案 |
| P-T2-3（修） | 工程組的 fork_probe 已經量了（已驗證，讀 log）：父行程 torch 執行緒 1 時，mclapply 的子行程正常；父行程 2 或 4 個執行緒、子行程沿用時會卡住（timeout，exit 124）。預測：`jaba_elgm(cores = 2)` 在 `torch_set_num_threads(1)` 下 60 秒內完成，結果和 cores = 1 相同到 1e-12 | 卡住或結果不同 |
| P-M1（修） | cut ML 的點估計：torch 對 RTMB 的相對差 < 1e-6。修正 SE：有 Laplace 時兩邊都不用 AD Hessian（`ad_hessian()` 在 jaba_laplace 時回 NULL，`jaba.R:1355`），都對 gr 做 scaled_hessian（中央差分，起始步長 1e-3），所以誤差對稱，預測相對差 1e-6 到 1e-5。SR + Laplace 的 g242、g234 要照 §1.4 的求積容忍 | 點估計 > 1e-6，或 SE > 1e-4（SR + Laplace 案用 §1.4 的放寬值） |
| P-M2（沿用） | g289（sandwich）在 T4 之前要報錯或退回 RTMB 並提示，不能默默回「一半 torch、一半 RTMB」的數字 | 默默回數字 |
| P-M3（修） | g238（global SAM）：torch 對 RTMB ml_ref 點估計 < 1e-6、修正 SE < 1e-4。對 lavaan 維持 jaba 測試的容忍（beta 1e-4、SE 1%），RTMB 已經過了 | 超過 |
| P-M8（沿用） | 小樣本 SEM 的 cut ML 收斂失敗率低於聯合 ML | 不低於 |
| P-T2a-9（新） | 層 C 的五案：torch 安裝後結果和 RTMB **逐位相同**（torch 沒介入）；g189 在 jt.strict 下報錯並指出 cdf | 任一案有差，或 g189 默默算 |

- 依賴關係（推論，來自 §0 第 2 點）：
  - T2a 能在 T1b 之前做的，只有層 A（TPPCM 的 ELGM）和層 C。
  - cut 與 SAM 全部在層 B。
  - 建議把 T2a 拆成 T2a-1（ELGM 在稠密 louis 路徑，現在做）和 T2a-2（cut、SAM、C1 的 ELGM，T1b 之後做）。
