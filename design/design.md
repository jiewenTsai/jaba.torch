# jaba.torch 設計圖（2026-12-07，提案）

問題：jaba 的前端與 IR 不變，計算核心換成 R torch，讓同一個模式可以在 torch 上估計。

## 0. 定位（使用者，2026-12-07）

- 主體：以 ELGM 改良的三層巢狀估計。外層 φ 用格點和 ELGM，中層 ψ 用 Laplace，內層 θ 用求積。
- 亮點：模組化估計，包括 cut、SMI、SAM。
- 涵蓋：大部分心理計量模式，至少 Mplus 做得到的那些。

程式分三層：上層是內嵌式模式介面，中介層是 IR，計算後端是 R torch。

前端與 IR 的歸屬（使用者，2026-12-07）：
- 實驗階段，jaba.torch 自己也維護前端（內嵌語法）和 IR，不再只共用 jaba 的。這取代第 1、2 節「前端、IR、程式產生共用，不重寫」的說法。
- 等 jaba 和 jaba.torch 都成熟後，再討論要不要把語法和 IR 抽成一個獨立套件。
- 做法（Claude 的建議，還沒做）：T1 內層 Newton 的問題修好以後，從 jaba commit a5f2cd6 複製 dsl.R、ir.R、codegen.R 和它們的相依檔到 jaba.torch，記下分叉點。之後兩邊的語法差異要記錄，方便以後合併。
- 外層最佳化、SE、ELGM、cut、SMI、SAM 這幾層要不要也複製，還沒決定。

定位更新（使用者，2026-12-14，TD51）：
- jaba.torch 是 jaba 的 torch 版，把 TMB 換成 torch。心理計量很少用到 TMB 擅長的大型稀疏；torch 的 AD 環境較好。
- 引擎自己做，外圍接現成。引擎是要碰每個單位的張量、或要穿過潛在層求導數的部分，出口是 as_objective()。外層 ELGM 用 aghq、mvQuad，也就是原論文的 TMB + aghq 做法，把 TMB 換成 torch。
- 大型稀疏交叉、三向交叉退回 jaba。
- INLA 只當對照答案和演算法參考，不當後端，不掛名。
- 模組化做到 cut 和 SAM，SMI 凍結。下面招牌菜的 C 改成 cut 對完整貝氏的兩端比較。
- 規劃清單在 leads.md §3。

定位重申（使用者，2026-12-14，TD54）：
- jaba.torch 是適用大部分心理計量模式的貝氏近似計算框架，原理是分層巢狀估計（個人層 θ 求積、內層 ψ Laplace、外層 φ）。
- 主推模式：factor-structure CCREM、cut 這類模式。也向下支援其他模式，但要有主推，像 Blimp。
  - factor-structure CCREM 三型都要（使用者）：(a) 人 × 題目交叉、題目隨機效果；(b) 人 × 評分者 × 題目；(c) 縱貫，人 × 時間點交叉加成長因素。
  - 同日追加：LCA、DCM、MNLFA、IPCR、SHASH。
- 工具：R torch、lumos（把 libtorch 的底層能力釋放到 R，例如 torch.func 式轉換）、jaba.ir（介面，要像 PyMC 一樣工程化）。
- 數學不超過 Chaudhury《Math and Architectures of Deep Learning》的程度。原理盡量簡單，靠現代軟硬體（AD、GPU）做估計的突破。
- 推論（Claude）：能交給 AD 算的就不手推（三階導數、著色、Louis 恆等式改用 lumos 轉換）；規劃清單要依「和主推模式的關係」與「是否超過數學上限」重新排序。

招牌菜（使用者，2026-12-07，TD14；C 在 2026-12-14 由 TD51 修改，見上）：
- 主張放在統計層：測量—結構模式的確定性模組化貝氏。cut 和完整貝氏都能算，不用巢狀 MCMC。（原本是「從 cut 一路到完整貝氏的 SMI 路徑」，TD51 改。）
- B：確定性 cut 後驗。ψ 抽樣、ELGM 格點、Laplace 塊三個軸一起批次。
- C：把 SMI 的 η 路徑當成測量模式和結構模式衝突的診斷。（TD51 改成：cut 對完整貝氏的兩端比較，差小於 0.2 個後驗 SD 算沒有衝突。SMI 凍結。）
- 批次分解只是讓它跑得動的工程手段。「格點批次化」本身不是新的，INLA 和 sTiles 已經這樣做。
- 成立條件：P-T1b-1、P-H2-B、P-H2-C 三個預測都沒被推翻（lab/research/review/positioning.md）。
- 排在 T2a-2 之後做。
- 前人文獻：研究組沒找到「factored regression 或測量模式加上 cut、SMI」的做法，但搜尋有限。投稿前要再查。

後驗分配物件（使用者，2026-12-07，TD15）：
- ELGM 算出來的後驗本身就是一個分配。外層 φ 是格點和求積權重，中層 ψ 是每個格點上的 Laplace 常態近似，內層 θ 用求積積掉。jaba 目前只把它摘要成 log p(y)、平均、SD 和分位數，沒有包成可以直接用的物件。
- 要補：把後驗包成物件，提供 d/p/q/r 四個方法（密度、CDF、分位數、抽樣），邊際和聯合都要有。
- 用途：
  1. 使用者可以直接拿來畫圖、算區間、抽樣做後續分析。
  2. 招牌菜 B 的前置工作：確定性 cut 後驗的第一步，要從模組 1 的後驗抽 ψ。
- 介面（使用者採用研究組的 torch 風格草案，TD18；細節見 lab/research/review/distributions.md §4）：
  - 繼承 R torch 的 Distribution（R6，torch_Distribution）。基底類別沒有匯出，要用 getFromNamespace() 取。如果 torch 改版後繼承壞掉（P-K-4），就改成不繼承，自己寫同名方法。
  - 方法：post$sample()、rsample()、log_prob()、cdf()、icdf()、mean、variance、stddev、marginal()、conditional(phi)。
  - 預設回 float64 張量，另外提供 as_array、as_draws_df、as_draws_rvars、as.mcmc。
  - ψ 可以 rsample（在眾數上多做一步帶梯度的 Newton）。φ 用 SIR 抽，不能 rsample，用 has_rsample 和 reparam 標示。
  - 另加四個一行的 S3 包裝（jaba_dpost、jaba_ppost、jaba_qpost、jaba_rpost）。
  - 稀疏格點有負權重，要另寫 jaba_SignedMixture。R torch 的 MixtureSameFamily 會默默把負權重夾掉。
  - 驗收門檻：P-J1-1 到 P-J1-6、P-K-1 到 P-K-4。
  - 實作排在 T2a-2 之後、招牌菜 B 之前。
- 模式裡的分配（先驗、概似）照舊寫成 log 密度函數，不用 torch 的 distr_* 物件。要擴充的是 jaba.torch 自己的密度與 CDF 函數庫（R/torch_densities.R），排在 T3a。

所以第 7 節的階段順序和 T4 的涵蓋門檻，要依這個定位重新檢查。研究組正在審查，結果記在 lab-log。

目前的判斷：
- torch 不是為了速度。N 2000 × J 20 時 torch 單執行緒只比 RTMB 快約 1.5 倍（E49）。
- torch 的好處是記憶體。torch 可以按人精確分批，16 批時峰值 1.69 GB，RTMB louis 要 7.9 GB（E52、E53）。以後也可以上 GPU。
- jaba 的 ELGM、模組化、SE 只用到 `fn`、`gr`、`par`，所以這幾層可以直接共用。

## 1. 架構圖

```
            使用者
              │  jaba_model() / BUGS 文字 / jaba_bugs()
              ▼
 ┌──────────────── jaba（RTMB 引擎，參考實作）────────────────┐
 │ 前端 dsl.R → IR ir.R → 程式產生 codegen.R（make_unit_f）   │
 │                    │                                        │
 │        ┌───────────┴────────────┐                           │
 │        ▼                        ▼                           │
 │  RTMB 物件（MakeADFun、     後端掛鉤（要新增）──────────┐    │
 │  SR、TMB Laplace、louis）                              │    │
 │        │                                               │    │
 │        ▼                                               │    │
 │  外層：nlminb、SE（對 gr 數值微分）、ELGM／AGHQ／EB、  │    │
 │  cut／SMI／SAM ← 只用 fn、gr、par                      │    │
 └────────────────────────────────────────────────────────┼────┘
                                                          │
 ┌──────────────── jaba.torch（torch 引擎）────────────────▼────┐
 │ torch 版基本函數（密度、轉換、gather 取代 [ 與 [<-）           │
 │ 列函數求值器：make_unit_f() 產生的程式原樣 eval，只換呼叫的函數 │
 │ 按人分批（精確累加）                                          │
 │ louis：內層 Newton + Louis Hessian + log det + 伴隨梯度       │
 │ 之後：casewise、SR 節點軸、ELGM 格點批次                       │
 │ 回傳一個「長得像 jaba 物件」的東西：fn、gr、par、eng_* 存取     │
 └───────────────────────────────────────────────────────────────┘
```

## 2. 哪些共用，哪些 jaba.torch 自己寫

| 層 | jaba 的檔案 | jaba.torch 要做的 |
|---|---|---|
| 前端、IR、程式產生 | dsl.R、ir.R、codegen.R | 共用，不重寫 |
| 外層最佳化 | jaba.R（nlminb） | 共用 |
| SE | inference.R:72（richardson_jacobian 對 gr） | 共用 |
| ELGM、AGHQ、EB | bayes.R（obj$fn、obj$gr、obj$par 共 20 處） | 共用，只要 torch 物件介面一樣 |
| 模組化 | cut.R、nested.R（4 處） | 共用。巢狀 casewise 除外 |
| 基本函數 | densities.R、transform.R | torch 版，原型已有 TPPCM、2PL、GRM 用到的 |
| louis（結構化 Laplace） | louis.R | torch 版，原型 `lab/jaba_torch/jt_louis.R` |
| SR 求積 | louis.R、recentre.R | 節點是張量的一個軸，移中心邏輯共用 jaba 的 R 程式 |
| case-wise score | casewise.R（11 個 MakeTape） | 重寫，最大的一塊 |
| jaba_latent 巢狀求積、變分估計 | latent.R、vi.R | 重寫或不支援 |
| 留在 jaba（RTMB） | tmbstan、TMB 一般稀疏 Laplace、逐列迴圈模式 | 不做 |

## 3. 後端契約

jaba 的上層實際用到的：

1. `fn(par)`、`gr(par)`、`par`：外層的 Laplace 近似和梯度。
2. 內層狀態：`eng_last_par`、`eng_inner_mode`、`eng_inner_hessian`（torch 版回傳區塊對角的稠密塊）、`eng_state_save`、`eng_state_restore`。
3. louis 的移中心：`moment_centre()`、`set_centre()`、`with_centre()`、`with_moments()`、`hyper_fit()`。原型的 `jt_louis_obj()` 已經照 jaba `louis_obj()` 的介面做，所以 jaba 的 `adaptive_ml()`、`louis_warmup()`、`summary()` 不用改。
4. 逐單位：每個單位的對數概似與 score（casewise 用，T3）。

## 4. jaba 要開放什麼

原型目前用 `new.env(parent = asNamespace("jaba"))` 載入，等於用 `:::` 拿 jaba 的內部函數。正式套件要 jaba 開放下面這些。原型實際用到的清單在 `lab/jaba_torch/jt_needs.txt`。

| 東西 | 現在 | 要改什麼 | 動到匯出介面嗎 |
|---|---|---|---|
| `eng_par_list`、`eng_last_par`、`eng_random_index`、`eng_inner_hessian` | 內部函數 | 改成 S3 generic，依物件類別分派；或匯出 | 是，要使用者決定 |
| `sr_unit_info`、`unit_quadrature` | 內部函數 | 匯出給後端用，或包成一個「求積單位資訊」的存取函數 | 是 |
| `louis_dispatch` | 內部函數。原型用 `assignInNamespace` 換掉它 | jaba 提供後端註冊掛鉤，例如 `register_laplace_backend(name, fun)` | 是，新增匯出函數 |
| 模式欄位 `model$idx`、`model$ir$values`、`model$ir$layer$transform`、`model$layers`、`model$make_unit_f`、`model$sr_units` | 內部結構 | 穩定下來並寫文件，或提供存取函數 | 視做法 |
| `model$obj`（RTMB 物件） | 原型用它取起點的聯合眾數和內層 Hessian | jaba.torch 自己在 torch 上求起點，就不必建 RTMB 物件（N 2000 × J 20 建物件要 19 秒、1.6 GB） | 否，是 jaba.torch 的工作 |

jaba 那邊的改動要在 jaba 的對話做，而且凡是動到匯出介面或預設值的，都要使用者先同意。

## 5. 使用者介面（要使用者決定）

三種做法：

| 做法 | 使用者怎麼用 | jaba 要改的 | 優缺點 |
|---|---|---|---|
| A. jaba 的 control 加一個值 | `jaba(model, control = list(laplace_engine = "torch"))`，jaba.torch 載入時向 jaba 註冊 | 註冊掛鉤，`laplace_engine` 多一個可選值 | 使用者只學一個介面。jaba 要知道有外部後端 |
| B. jaba.torch 自己的函數 | `jaba.torch::jaba_ml_torch(model)` | 開放第 4 節的存取函數 | jaba 幾乎不用改。但 ELGM、模組化的入口要在 jaba.torch 再包一次 |
| C. 兩者都有 | A 為主，B 給進階使用者 | 同 A | 最完整，維護最多 |

Claude 的建議是 A。理由：jaba 已經有 `control$laplace_engine`（"auto"、"tmb"、"louis"），多一個 "torch" 最自然，而且 ELGM、模組化、SE 自動跟著用。原型的 `jt_install()` 就是 A 的雛形。

模式 torch 算不了時（分類見 `torch-limits.md`）：
- 選項一：使用者明確指定 "torch" 卻算不了，報錯並說明原因。
- 選項二：退回 RTMB，並用 message 提示。
- 原型兩種都有：`options(jt.strict = TRUE)` 報錯，否則退回。
- Claude 的建議：明確指定時報錯，"auto" 永遠不自動選 torch。這樣使用者不會在不知情的情況下換了引擎。

torch 放在 jaba.torch 的 Imports。jaba 本身不依賴 torch。

### 5.1 θ 層節點數的介面（使用者授權 Claude 決定名稱，要求預設自動選；2026-12-17，TD191；尚未實作）

- 不新增參數。沿用既有的 `points`：`jaba_fit()`、`jaba_torch_cut()`、`as_objective()` 的 `points` 管估計；`jaba_ranef()`、`jaba_scores()`、`jaba_log_lik()` 等計分函數本來就有自己的 `points`，就當計分用的 K。這樣不用 `K`、`K_score` 兩個新名字，也不動匯出。
- `points = NULL`（預設）依 θ 維度 d 與單位數 N 自動選：
  - d ≤ 4：乘積 GH，每維 points 點（1、2 維 10，3、4 維 7，照現行）。
  - d ≥ 5：每單位 RQMC，t6 提議。估計用 K = 2^ceil(log2(10√N))，下限 256、上限 4096；計分用估計 K 的 4 倍，下限 1024。依據是命題 7（K ≫ √N）與 TE170。
- 使用者給整數時：d ≤ 4 解讀為每維 GH 點數，d ≥ 5 解讀為每單位 RQMC 總點數 K。文件要寫清楚這個雙重意義。
- 現行 5、6 維用乘積 GH 4 點的預設，會被 RQMC 取代（TE170：6 維 GH 5 點誤差 −0.24，比 RQMC 1024 差）。這是預設行為的改變，實作時要再跑 golden 對照。

## 6. 測試

- golden 雙後端：同一個模式、同一個點，fn 相對差 1e-10、gr 絕對差 1e-8 以內。jaba 的 `bench/golden/` 有凍結值可以直接用。
- 逐列對照（oracle）也可以拿來驗 torch 版的列函數。
- jaba.torch 的測試照 rtmb-testing 的分層：L1 結構、L2 導數、L3 積分與層次、L4 對 jaba RTMB 的參考值、L5 引擎一致。

## 7. 分階段與 kill 門檻

| 階段 | 內容 | kill | 目前 |
|---|---|---|---|
| T1 | torch 版 louis 接到 jaba_ml：TPPCM，再 2PL 隨機題目、GRM 隨機斜率 | fn 相對差超過 1e-10 或 gr 超過 1e-8；N 2000 × J 20 的 ML 比 RTMB 慢；峰值記憶體沒低於 RTMB 的一半 | 見第 8 節 |
| T2 | ELGM 在 torch 上跑（bayes.R 不改），再試外層格點當批次軸 | 後驗動差和 RTMB 版差超過 1e-6；格點批次比逐點快不到 2 倍就不做批次 | 未開始 |
| T3 | casewise 的 torch 版 | score 和 RTMB 版差超過 1e-8 | 未開始 |
| T4 | 基本函數補齊，優先順序：邊際化（LCA、CDM）、多變量常態與序位切點、設限 CDF | 補完仍涵蓋不到 golden 裡有潛在變數模式的 80% | 未開始 |

### 7.1 新順序（使用者採用研究組建議，2026-12-07，TD06）

上表是舊的分期，新順序以這裡為準。各階段的 kill 門檻見 lab/research/review/research_T1.md，還要經工程組回應後才算定案。

| 階段 | 內容 |
|---|---|
| T1a | 修內層 Newton，接到 jaba_ml |
| T1b | Laplace 層改成區塊對角（每人一塊，C1） |
| T2a | ELGM 逐點計算，加 cut ML、SAM（只需要 fn、gr） |
| T2b | 外層格點當批次軸，對照逐點 torch 和 RTMB 4 工作者中較快的那個 |
| T3a | 變換、多維單位、邊際化 |
| T3b | cut 貝氏與 SMI |
| T4 | casewise。涵蓋門檻改用 Mplus 核心 9 類當分母 |

- fn 門檻從 1e-10 放寬，新值等工程組回應。理由是 RTMB 自己重跑就有 7/427 案差 1e-10 到 3.4e-10。
- 外層的 ELGM、cut、SMI、SAM 也一起分叉到 jaba.torch（TD06）。這樣 T2b 改 bayes.R 不必動 jaba。
- T2a 拆成 T2a-1（TPPCM ELGM 逐點，已做，TE13）和 T2a-2（cut、SAM、C1 的 ELGM）（TD12）。
- 現行順序（使用者，2026-12-07，TD22）：T2a-1 → D1 → T1b → T2a-2。
  - D1 是建模時的掛鉤，讓純 Laplace 的模式也能走 torch。
  - D1 提前的理由：cut、SAM 這類 SEM 都是純 Laplace，沒有 D1 就進不了 torch，招牌菜 B 也就沒辦法用在 SEM 上（TE15）。
  - T1b 對 TMB 的門檻不變：時間 ≤ 2 倍，記憶體 ≤ 1.5 倍。
  - 推翻（使用者，2026-12-07，TD38）：T1b 的時間只記錄、不 kill，前提是先做依記憶體自動決定批數。記憶體 ≤ 1.5 倍保留。理由見 prep_T1b.md：CPU 上每次求值有固定開銷，chunks = 1 時合成 SEM 是 TMB 的 2.4 到 4.3 倍。
  - g040 的求積退化解（torch 沒有像 TMB 那樣觸發重配）要在 T1b 之前修好（TD38）。
  - T1b 之前再加兩步（使用者，2026-12-08，TD42）：Z1b → Z6 → Z7 → T1b。
    - Z6（研究組）：數 golden 範圍內第 1 類案例有多少能用單一 ELGM 樣板表達。門檻 80%。
    - Z7（工程組）：R torch（L0）寫 ELGM 樣板，先做 2PL、GRM、CFA。門檻：過 R1，而且每次求值比 D1 一般路徑快 5 倍以上。
    - Z6 結果（TE48）：D1 範圍 87 案中 96.6% 能表達，心理計量子集 203 案中 77.8%。
    - 使用者決定（TD43）：
      - Z7 第一版做 2PL、GRM、CFA，加二項分配和列層級負荷乘數 A [R, d]。其他擴充等第一版過門檻再加。
      - 之後判斷樣板涵蓋率，分母用心理計量子集，門檻仍是 80%。目前 77.8%，還沒過。
    - Z8（工程組，使用者，2026-12-08，TD45）：交叉隨機效果改用 Schur 補數消去的精確 Laplace，不做稀疏 Cholesky。順序變成 Z1b → Z7 → Z8 → T1b。門檻：Z6 判為交叉的 13 案對 TMB 過 R1，記憶體 ≤ 1.5 倍 TMB。
    - 線索總表見 design/leads.md。
    - 需要編譯的 C++ 層只留給 L3（CHOLMOD，交叉隨機效果）。AOTI 和 jit 不當主力（TE45、TE47）。見 libtorch-depth.md。
- 引擎比較的參考值規則（使用者，TD22）：
  - 兩邊都要先過眾數品質閘門。TD29 起的條件：newton_polish 的補步被接受、補步後 decrement ≤ 1e-5、梯度是有限值。conv 只記錄，不用來判斷（原本是 conv = 0 而且 decrement ≤ 1e-5）。
  - 驗證引擎時在同一個眾數上比，門檻 1e-8。
  - ELGM 的參考值用 5028497（TD26，快照在 jaba-golden repo 的 golden/jaba_5028497/，原本在 checks/golden/）。a5f2cd6 留作歷史對照。
  - 可重現性的門檻是 1e-8，前提是兩次都通過眾數閘門。

## 8. T1 目前進度（2026-12-07，子代理做到一半被停）

程式：`lab/jaba_torch/`（`jt_core.R`、`jt_louis.R`、`jt_load.R`、`t1_check.R`、`t1_ml.R`）。這些是子代理寫的，還沒經過審查。

已經做到：
- 從 `jaba(tppcm_random, dat)` 一路算到 torch 的 fn、gr，不用手寫模式。N 2000 × J 20、固定中心：
  - fn 相對差 9.4e-16（p̂）、4.2e-15（p̂ + 0.05）。
  - gr 絕對差 5.9e-11、2.6e-9。
  - 精度過門檻。
- 新點 fn + gr 中位數：8 批 1.55 秒，16 批 2.00 秒，8 批 4 執行緒 1.32 秒。RTMB 是 4.44 秒。
- fn + gr 階段峰值：8 批 3.78 GB，16 批 3.08 GB，含 jaba 建模的 1.6 GB。RTMB 7.9 GB 的一半是 3.95 GB，所以記憶體門檻也過。
- 用 `jt_install()` 換掉 jaba 的 `louis_dispatch()` 後，整個 `jaba(..., method = "ml")` 可以跑完。400 × 10、4 批：
  - nll 4827.7851256237，RTMB 是 4827.7851256232。
  - 收斂，q 檢查 shift_se 1.34e-4。
  - SE 也算得出來。

還沒過的：
- ML 時間：400 × 10 要 190.4 秒，RTMB 43.1 秒。
- 原因看起來是內層 Newton：110 次內層求解共走了 2755 步、2630 次 Hessian，平均每次約 25 步。RTMB 一般 3 步左右。
- 子代理寫了 `dbg_inner.R` 要追，還沒跑。
- N 2000 × J 20 的整個 ML 還沒跑。

下一步建議：先修內層 Newton，再跑 2000 × 20 的 ML，判 T1 的速度門檻。
