# 從 jaba 的 IR 產生模式函數：設計筆記

2026-12-18。程式在 `R/gen.R`，檢查在 `tests/check_gen.R`，涵蓋範圍在 `scan/gen_scan.R`、`scan/gen_merge.R`、`scan/gen_coverage.csv`。

## 介面

```r
m <- advb_from_jaba(model, data, inits = list(), bayes = FALSE, latent = "own", points = NULL, share = TRUE, check = TRUE)
advb_gen_ok(m)        # FALSE 時 attr(m, "why") 是原因
```

- `model`：`jaba({...})` 的物件，或已經建好的程式物件（`jaba.torch:::jaba_torch_program()` 的回傳值，這時 `data`、`inits`、`bayes` 不用給）
- 回傳 `list(d, points, psi, data, par, lj, prior)`，和 `bench/models.R` 的 `advb_model()` 相同，另外附 `n_unit`、`lower`、`upper`（外層參數的界限，引擎現在不用）、`latent`、`prog`、`info`
- 不支援時回傳長度 0 的 list，原因在 `attr(, "why")`。任務寫的是回傳 `NULL`，但 R 的 `NULL` 不能掛屬性，所以改成空的 list（決定：選簡單的做法）
- 產生器本身的任何錯誤也轉成拒絕，原因以 `generator error:` 開頭

## 分工：哪些借用 jaba.torch，哪些自己寫

每次求值分兩段。

1. 外層（大小只跟參數有關，和單位數、節點數無關）：直接用 jaba.torch 的東西
   - `prog$unpack()`：未受限向量 → 各參數的值（log、logit、simplex、相關矩陣的 CPC 等），所以參數化和對照組完全相同
   - `outer_prog_steps()` 與 `torch_prog_eval_step()`：不含潛在變項的決定性變數（例如由 `R_cpc` 組出相關矩陣 `R`），以及不屬於任何單位的對數密度
   - `prior(par)` 就是這些對數密度的和取負號（ψ 層變數的分配、不碰潛在變項的觀測列；`bayes = TRUE` 時 IR 的 `row_in_obj` 已經含外層先驗，另加 Jacobian）。所以 `bayes = TRUE` 不用多寫程式。只檢查過 `bayes = FALSE` 的基準模式；golden 裡 `bayes = TRUE` 的案例在涵蓋範圍掃描裡一起比過
2. 單位的列（大小跟單位數、節點數有關）：自己寫的小型轉譯器，把 IR 的宣告（`lhs`、分配的引數）轉成張量運算

## 資料的排法（TD240：補齊加遮罩）

每個含潛在變項的隨機宣告自成一塊。它的列依單位排好，單位內第幾列是 `pos`，最多列數是 `R`。

| 東西 | 形狀 |
|---|---|
| 每列一個純量的資料 | `[單位, R]`，式子裡 `unsqueeze(2)` 成 `[n, 1, R]` |
| 每列一個向量的資料 | `[單位, R, C]` → `[n, 1, R, C]` |
| 潛在變項 `u` | `[n, S, d]`；讀一個元素得到 `[n, S, 1]` 或 `[n, S, R]`，讀一段得到 `[n, S, 1 或 R, C]` |
| 一列的對數密度 | `[n, S, R]`，乘遮罩 `[n, 1, R]` 後對第 3 維加總 |

- 補的格子抄同一單位的第一列（單位在這個宣告沒有列時抄整份資料的第一列），所以值有限，乘上遮罩的 0 不會出現 NaN
- 每個單位的列數都相同時不產生遮罩
- 靜態的式子（只含資料、常數、迴圈索引）在建立時用 R 逐列算好（`[` 用 jaba.ir 的 `ir_elementwise_bracket`）。全部相同的變成常數。各單位都相同而且列數相同時（平衡資料的 `item`）變成 `[1, 1, R]` 的常數，不進資料（`share = TRUE`）。其餘才是資料張量，內容相同的只存一份
- 沒有 `index_add`，沒有依節點平移的索引

### 讀參數的元素

`a[item[i]]` 的索引是靜態的。

- 各單位相同：`index_select` 配常數索引，得到 `[1, 1, R]`
- 各單位不同（不平衡資料、每人的評分者不同）：索引當資料。R 的 torch 不能拿「輸入」當索引：它把索引轉成從 0 起算時會讀張量的值，lumos 錄不起來（`take`、`[`、`embedding` 都試過，都一樣）。所以式子裡把索引（浮點數）和「用到的元素編號」比對成 one-hot 再 `matmul`。留住的只有索引 `[單位, R]`；one-hot 是每次求值的暫存，大小是 塊 × R × 用到的元素數。同一份索引在一次求值裡只比對一次

### 加減的重新結合

`a[item] * theta[person] - b[item] - s[rater]` 攤平成帶正負號的項。不含潛在變項的項先加成一個張量 N，再和含潛在變項的部分相加。ψ 因此只經過一個對 ψ 線性的張量、用一個逐元素的加法進到每一列，這是 lumos 逐列算法要的形式。順序統計模式（`dordlogit`）照手寫的 grm 寫成上、下切點兩個張量。

### 潛在變項的尺度

- `latent = "own"`（預設）：`u` 就是模式裡的潛在變項，它自己的分配是其中一塊。和現有套件相同，任何分配都能用
- `latent = "std"`：`u` 是標準常態，θ = 平均 + sd × u 或 θ = 平均 + L u（L 是共變數的 Cholesky）。只在潛在變項只有一個、分配是 `normal` 或 `multi_normal`、參數不含潛在變項時能用，否則拒絕。這是手寫基準模式的寫法

1 維時兩者的目標值相同（眾數與尺度都由引擎解出來）。2 維時節點轉了一個角度，數值會差一點：基準模式 a、b 在擾動點相差 3.4e-09 與 2.9e-09（相對），起始值（R = I）相差 0。

### 由潛在變項算出來的決定性變數

`eta[i] <- a * theta[g[i]]` 這類：讀到 `eta[...]` 時把定義式代進來，迴圈索引換成定義那一列的值。不含潛在變項的決定性變數走外層。

## 寫給 lumos 重播時遇到的限制

1. 一元負號不能用：R 的 torch 把 `-x` 算成 `torch_zeros_like(x) - x`，錄下來是固定大小的常數。產生器自己用 `$neg()`。借用 jaba.torch 的密度與函數時，在它們的環境前面墊一層，把一元負號換成 `$neg()`（`patch()`）。這是權宜的做法，只管得到函數本體，管不到它再呼叫的函數（例如 `lumos::td_log1mexp()`、`lumos::td_log_ndtr_diff_safe()` 裡面的一元負號與 `zeros_like`）
2. 所以產生器建好之後自己錄一次（3 個單位、2 個節點），再用 2 個單位、3 個節點重播，和 R 的值比。不同就拒絕，不會悄悄算錯。`check = FALSE` 可以關掉
3. 輸入的張量不能當索引（見上）

## 支援的

- 分配：`dnorm`、`dlnorm`、`dexp`、`dbern`（含 logit、probit、cloglog 的改寫）、`dbin`（同）、`dpois`（含 log）、`dgamma`、`dbeta`、`dnegbin`、`dinvgamma`、`dt`、`dweib`、`dlogis`、`dunif`、`dzipois`、`dshash`、`dald`、`dpc_sd`、`dpc_prec`、`dflat`、`dhalfflat`（借用 jaba.torch）；`dmnorm`（共變數對各列相同）、`dordlogit`、`dordlogit_cols`、`dcat`、`dcat_sum_one`、`dcatlogit`、`dcatlogit_cols`、`dpcm`、`dtppcm`、`dpcm_cols`、`dtppcm_cols`（自己寫）
- 式子：加減乘除、次方、`max`/`min`（兩個引數）、`equals`、`inprod`、`sum`/`prod`/`mean`（對一列的向量）、`exp`、`log` 等逐元素函數、`log_mix`、`stukel`。常數範圍的 `sum(x[i, 1:K])` 先由 jaba.torch 的 `expand_ranges()` 展開
- 多個 integrate() 變數、每單位多維、一個單位在不同宣告有不同列數、沒有觀測的單位
- 能不能錄、逐列算法用不用得上，以實際檢查為準（借用的密度裡有的會被第 2 點擋下）

## 拒絕的（原因寫在 `why`）

- 沒有 integrate() 變數；列舉（混合）變數；明確的格點 `grid(nodes = )`
- 5、6 維而且 jaba.torch 會改用每單位 RQMC 節點的情形（`points` 無法代表它的節點）；超過 6 維
- 設限（`dinterval`）、單位的列裡的截斷分配
- ψ 層或潛在變項只有部分元素要估計
- 索引依賴參數或潛在變項；一列讀到別的單位的潛在變項；每列不同的索引範圍
- 每列不同的共變數矩陣；`dordprobit`、`ddirch`、`dwish` 等沒有寫的分配；沒有列在上面的函數（含使用者註冊的函數）
- 決定性變數只有部分的列依賴潛在變項、或同一個宣告讀到由兩個以上宣告定義的決定性變數
- 錄製檢查不過（式子裡有東西把大小記成常數）

## 選擇與理由

- 一個宣告一塊，各自補齊，不把所有宣告的列併成一個 R：每塊的補齊比例只跟那個宣告有關，程式也最簡單
- 參數的名稱與順序照 jaba.torch 的未受限向量依變數切開，ψ 層變數是行優先攤平的向量。和對照組比較時不用轉換
- 預設 `latent = "own"`：和現有套件一致，任何分配都適用
- 索引用 one-hot 而不是真正的 gather：受限於 R 的 torch（上面第 3 點）。元素很多（上千題）而且各單位的索引不同時，暫存的 one-hot 會很大

## 還沒解決的

- 真正的 gather：需要 lumos 提供一個「拿輸入張量當索引」的運算（不經過 R torch 的 1 起算轉換），或在 C++ 端把索引資料標成不檢查。有了之後留住的與暫存的都只剩 `[單位, R]`
- 一元負號：jaba.torch 的密度（`R/torch_core.R`）與 lumos 的 `td_*` 函數裡的 `-x` 改成 `$neg()`、`zeros_like` 改成乘 0，墊環境的做法就可以拿掉
- 外層參數的界限（`lower`、`upper`）有回傳，但 `advb_optim_cpp()` 不用界限
- 起始值照 jaba.torch 的（`prog$par` 與 IR 的值），ψ 沒有起始值的元素用 0
- 截斷、設限、混合、`dordprobit` 沒有做
- 大資料時建立的成本：靜態式子是用 R 逐列算的，N 500 的基準模式建立約 0.2 到 0.7 秒，沒有量過大 N

## 檢查結果（2026-12-18）

第一階段（`BN=500 Rscript tests/check_gen.R`）：22 項全過。

- a 產生的目標函數對手寫的：五個模式在起始值與擾動點的相對差都是 0（a、b 用 `latent = "std"`；用預設的 `"own"` 時擾動點相差 3.4e-09、2.9e-09）。rasch、grm 另用 R 引擎比過，相對差 0
- b 完整擬合對 `out/ref_<model>_N500.rds`：目標值差 1.0e-11 到 1.8e-09，外層估計值最大差 0.00005 SE
- c 五個模式（與兩個不平衡的）lumos 都回報 rows: in use、rows: accurate
- d 不平衡資料（丟掉 20% 的列）對現有套件的目標函數：rasch 相對差 0，b 是 8.3e-16 與 3.5e-16

第二階段（`scan/gen_scan.R`、`scan/gen_merge.R`，golden 裡 kind 是 quad 或 quad+laplace 的 144 個案例）：

- 支援而且相等（兩個點的相對差 < 1e-6）：132 個。其中 quad 111 個，最大相對差 2.2e-14
- 支援但超過 1e-6：1 個（g359，2.07e-05）。原因不在產生的函數：把引擎的逐列算法關掉（`rows = FALSE`）之後相對差是 0。逐列算法把節點固定，是近似；這個案例現有套件自己的錄製用不上逐列算法（走逐元素），產生的函數用得上，所以兩邊差的是這個近似（5 個求積點、ψ 是 θ 的平均）
- 有 ψ 層的 22 個：全部 rows: in use、rows: accurate。每個案例在 `rows = TRUE` 與 `rows = FALSE` 之中有一個和套件相差 1e-14 以下，另一個相差 2.1e-10 到 2.1e-05（19 個是 rows = TRUE 那邊相等，3 個是 rows = FALSE 那邊），看套件自己那一邊用的是哪一種
- 拒絕 11 個：決定性變數被當成向量讀 2、5 維改用 RQMC 節點 2、類別數在建立時不知道 2、錄製檢查不過 2、設限 1、截斷 1、`inverse()` 1
- 產生器出錯 0 個

## 2026-12-19 的增補

實驗記錄 TE271 到 TE273。檢查在 `tests/check_gen2.R`、`tests/check_gen_flow.R`、`scan/gen_one.R`。

- 回傳值可以直接交給 `advb_setup()`（流程層接受有 `lj`、`par`、`data` 的 list）
- 設限：`build_censor()`。界限由 `dinterval` 的指示變數與切點在建立時算好（同 `torch_prog_compile_decl()`），只取 y 缺失的列另成一個列的集合（`sub_ctx()`）。分配的引數是 y 自己那個宣告的式子，把它的迴圈索引換成設限宣告的索引式再轉譯
- 區間機率：`mass_node()`，設限與截斷共用。normal、lognormal、logistic 用「a + b > 0 時翻到左半邊」的寫法，exponential、weibull 用 −u_lo + log1mexp(u_lo − u_hi)。三種列（左邊沒界限、右邊沒界限、兩邊都有）用靜態遮罩相加，沒用到的那一邊在建立時換成有限的安全值
- 截斷：界限要是靜態的。觀測值在界限外就拒絕（現有套件會回傳無限大的目標值）
- 值不隨列變的宣告（例如混合裡類別自己的分配，機率各單位相同）：值乘上各單位的列數（`finish()`），不再拒絕
- 每列向量的長度 `cdim` 記在節點上，沿著 `nary()`、`stack_nodes()` 傳
- 混合：每個類別把列舉變數設成那個類別的值並當成靜態的，所有宣告（含列舉變數自己的分配）各建一次。回傳的 `lj` 是函數的 list，一個類別一個。多個屬性的列舉（`state_tab`）照同一條路走，沒有檢查過
- `latent = "std"` 不能和混合一起用

仍然沒有：`dordprobit`、`ddirch`、`dwish`、`inverse()`、決定性變數被當成向量讀、5 維以上、明確格點、依參數的截斷界限、真正的 gather。
