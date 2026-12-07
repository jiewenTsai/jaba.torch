# 任務 L：讀書、讀文獻（研究組，2026-12-07）

路線圖草案另見 `roadmap_draft.md`。
標記：
- 「已驗證」：實際跑過，或讀到原文（附檔名與行號）。
- 「推論」：沒有跑、也沒有讀到原文的判斷。

## 0. 結論

1. **28 個書例都不是 cut 或 SAM 模式（已驗證，grep 腳本）。**
   - kp08_lca 裡的 `cut(` 是 base R 的分組函數，不是 jaba 的 cut。
   - 所以 books 層驗不到招牌菜 B、C。B、C 的檢核要另外建（見 roadmap_draft.md §3）。
2. **books 層有獨立價值（推論）。**
   - golden 驗「固定點上的 fn、gr」。
   - books 驗「整條管線的最終估計量」：起點、最佳化、格點、摘要。
   - 書上的數字多是後驗平均。RTMB 報告已經用「書的先驗加 ELGM」重算過一次，並記下每列離書幾個書上 SD（`report/table_book.csv` 的 `rtmb_method`、`diff_in_book_sd`）。torch 版只要對齊這個參照就好，不必重新解釋書和 ML 的差。
3. **資料用不著搬（已驗證，du）。**
   - 腳本實際讀的 16 個資料檔共 2.17 MB。
   - 最大的是 `kaplan_pisa2018.BayesBook.csv`（1.39 MB，gzip 後 354 KB）和 `rethinking_Trolley.csv`（588 KB，gzip 後 52 KB）。
   - 另有 `d07/report/sim_data.rds` 13 KB，以及 26 個 `report/` 資料夾共 427 KB。
   - `kaplan_PIRLS.Canada.csv`（1.8 MB）沒有任何腳本用到。
   - 其餘資料來自 R 套件（lavaan、boot、faraway、mirt、sirt、lme4、MASS），本機都已安裝。
   - 建議先用「路徑加 sha256 清單」引用，不複製（§1.4）。
4. **L2 文獻**（§2）：三個讀者代理讀 Dropbox pdf2md 原文，研究組抽查關鍵行，並用 Crossref 核書目。
   - jaba 的外層已經接近 aghq。
   - 最大缺口是 ψ 層只有 Gaussian 邊際（epilepsy 例偏約 0.75 SD），以及 recentre 版沒有 φ 梯度。
   - 另一個發現：依 Bilodeau 2024 的定理，jaba 在 d = 4–6 用的 k = 3，速率和 Laplace 同級。
   - 優先序見 §2.4 的 X1–X6。

---

## 1. L1：六本書的 28 個例子

來源：
- `checks/golden/jaba_a5f2cd6/bench/books/`：README.md、28 支腳本、32 個 csv。
- `lab20260928_session03/bayes_books_rtmb/<書>/<例>/report/table_book.csv`：書上的值、頁碼與表號，以及 RTMB 對應方法的值。
- 讀書筆記在 `lab20260928_session03/bayes_books_notes/`。研究組這次只讀了 INLA 書的筆記全文和其他筆記的摘要段。其他五本的例子內容以 RTMB 版 README 與腳本為準。

### 1.1 分類表（已驗證：腳本的 `jaba*()` 呼叫與 `latent =` 引數，用 grep 取得）

欄位說明：
- **層**：
  - `Q` = SR 或適應性求積（θ）。
  - `L` = Laplace（ψ）。
  - `M` = 邊際化（離散類別）。
  - `E` = 有跑 ELGM 外層。
  - 三層就是 `Q+L` 再加外層，也就是 T2a-1 掛鉤碰得到的形狀。
- **Mplus**：用 research_T1.md 的 M1–M19 分類。核心 9 類是 M1、M2、M4、M5、M8、M9、M10、M12、M16。
- **書對照**：
  - RTMB 參照（書的先驗、同方法）離書最遠幾個書上 SD。
  - 「≤0.1」表示有幾列在 0.1 SD 以內，取自 table_book.csv。
- **秒**：jaba 原執行 log 裡的估計秒數（`/home/jw/.claude/jobs/0338e0c6/tmp/books/*/*.log`）。

| 例子 | 模式 | 層 | Mplus | 資料 | 書對照（max\|Δ\|/SD；≤0.1 列數） | 秒 | torch 階段 |
|---|---|---|---|---|---|---|---|
| bugs/b06_ordinal | 序位 logit＋捐贈者截距 | L | 其他（序位 GLMM） | 模擬 | 2.03；1/4（模擬資料，書值不可比） | — | T3a（序位） |
| bugs/b10_salm | Poisson 過度分散 | L,E | 其他 | 真 | 0.43；6/10 | — | T2a-2（C1 ELGM） |
| bugs/b10_seeds | 二項隨機截距 | L,E | 其他 | 真 | 0.32；11/12 | — | **T2a-1/T2b** |
| bugs/b10_surgical | 二項階層（Bristol） | Q 或 L,E | 其他 | 真 | 0.55；6/9 | — | T2a-1 |
| depaoli/d03_bsem_crossload | BSEM 小變異交叉負荷 | L | M6 | 模擬 | 無書上可比值 | 21–28 | T3a（dmnorm） |
| depaoli/d05_approx_mi | 近似不變性 | L | M5/M6 | 真（HS1939） | 0.14；20/24 | 5 | T3a |
| depaoli/d07_cfa_3level_cat(_ord) | 三層類別 CFA | Q+L（人 SR，校、國 Laplace） | M14+M2 | 模擬 | 49（書值是真值，不可比） | 1637（ord 版） | **T1b＋T3a（序位）** |
| depaoli/d10_lgmm | 成長混合 | M（+dmnorm） | M13 | 模擬 | 1.88；2/16 | 2 | T3a（邊際化） |
| inla_book/i02_iid_binary | 每筆一個 iid 效果的二元資料 | L,E | 其他 | 模擬（書的程式碼） | 0.054；2/2 | — | **T2a-1（壓力）** |
| inla_book/i05_nitrofen | Poisson＋iid 截距 | L,E | 其他 | 真 | 0.028；13/13 | — | T2a-2 |
| inla_book/i05_ohio | 二元 GLMM（重複量測） | Q,E | 其他 | 真 | 1.52；7/11 | — | **T2a-1** |
| inla_book/i05_ohio_ar1 | 每人 4 維 AR(1) | Q 或 L | M18 類 | 真 | 0.46；2/4 | — | T3a 之後（多維單位、帶狀） |
| irt_extra/x01_verbagg_crossed | 交叉隨機（人×題） | Q+L | M15+M2 | 真（lme4） | 無書值，對 glmer | 57 | D1（E51 改寫形） |
| irt_extra/x02_2pl_item_sweep | 2PL LSAT7 | Q | M2 | 真（mirt） | 1.5e−6；10/10 | 4 | 已在 golden 範圍 |
| irt_extra/x03_few_raters | 評分者效果 | Q+L | M2/M15 | 真（sirt） | 無書值 | 18 | T1b |
| kaplan/kp07_multilevel | 截距斜率為結果 | L,E | M14（二層迴歸） | 真 | 13.2；11/21（書有索引錯誤，重現版 ≤0.05） | 32 | T2a-2 |
| kaplan/kp07_pisa_grm_school(_ord,_sr) | GRM＋學校效果 | Q+L | M2+M14 | 真 | 7.2；0/1（ICC 只有一列） | 12（ord 解析）/ 588（ord 估計）/ 91（sr） | **T1b＋T3a** |
| kaplan/kp08_cfa_grm(_ord,_ord15) | 常態 CFA；二維 GRM | L；Q（2 維） | M1；M2+M4 | 真 | 書值是另一模式（SUBSTITUTE） | 85–268 | T3a（多維單位） |
| kaplan/kp08_lca | 5 題 3 類 LCA | M,E | M8 | 真（ECLS-K） | 1.05；3/16 | 3 | **T3a（邊際化）** |
| kruschke/k09_baseball | 球員在守位內 | Q+L,E | 其他 | 真 | 0.29；2/6 | 7 | T1b |
| kruschke/k09_therapeutic_touch | 二項階層 | Q,E（k = 15） | 其他 | 真 | 書是眾數或區間，無 SD | 1 | T2a-1 |
| kruschke/k17_hier_regression | 階層迴歸（常態或 t） | L,E | 其他 | 真 | 無 SD | 2–4 | T3a（dt） |
| kruschke/k23_ordinal | 序位 probit | — | 其他（M2 類） | 真 | 0.22；0/2 | 0.5 | T3a（log_ndtr） |
| kruschke/k24_poisson | Poisson 指數 ANOVA | Q+L,E | 其他 | 真 | 無 SD | 1 | T1b |
| rethinking/r12_trolley(_ord,_sr) | 序位 logit＋人截距 | L 或 Q+L | 其他（M2 類） | 真 | 0.105；4/5 | 23–198 | T3a（序位） |
| rethinking/r13_chimpanzees | actor（求積）＋block | Q+L,E | 其他 | 真 | 0.78；20/24 | 2 | **T1b/T2a-2** |
| rethinking/r13_reedfrogs | 二項 tank 截距 | Q 或 L,E | 其他 | 真 | 無 SD | 1 | T2a-1 |
| rethinking/r14_social | 社會關係模式（二維 dyad 求積＋家戶 Laplace） | Q(2 維)+L,E | M15 類 | 真 | 2.71；5/20 | 25 | **T3a（多維單位）＋ELGM** |

計數（推論，依上表）：
- 三層（`Q+L`）有 10 個：d07、kp07_grm、x01、x03、k09_baseball、k24、r12_sr、r13_chimp、r14、ohio_ar1。
- 有 ELGM 的 15 個。
- cut 或 SAM 有 0 個。
- d03 與 d05 的 `*_factorscores` 腳本用 `jaba_casewise()`，是 T4 和 local SAM（Croon 式因素分數迴歸）的前置。

Mplus 核心 9 類，books 能補的（推論）：
- 補得到：M1（kp08 常態 CFA）、M2（x02、kp07、kp08、r12、k23）、M4（kp08 二維 GRM、r14 的二維單位）、M5（d05）、M8（kp08_lca）。
- 補不到：M9、M10、M12、M16。這 4 類只能靠 golden 或另外補例。

### 1.2 書值能不能當檢核（已驗證：table_book.csv 與各例 README）

書上的值分三種，books 層的判準要分開：

1. **可重現**：
   - 範圍：真資料、同模式、書報後驗平均，RTMB 用書的先驗跑 ELGM 能貼到 ≤0.1 SD。
   - 例子：seeds 11/12、nitrofen 13/13、i02 2/2、ohio 7/11、d05 20/24、chimpanzees 20/24、kp07 重現版 7/7。
   - 這些列可以直接對書。
2. **可解釋的差**：
   - 原因是書的錯誤或書的資料前處理不同。例如 kp07 的 STAFFSHORT 索引錯誤（`kaplan/kp07_multilevel/README.md` 行 28、行 78–95）。
   - 對策：torch 對 RTMB 參照，不對書。
3. **不可比**：
   - 範圍：模擬資料（d07 的書值是生成真值、b06、d03、d10），或書的模式本來就不同（kp08 標 SUBSTITUTE）。
   - 對策：只對 RTMB 或 jaba 參照。

### 1.3 torch 版最好的端到端驗收案例（推論，依 1.1 與 1.2 排）

挑選原則：
- 資料真、書值可重現。
- 跑得快（≤60 秒），能進每次的檢核。
- 每個 torch 階段至少一案。

| 優先 | 例子 | 驗什麼 | 為什麼 |
|---|---|---|---|
| 1 | b10_seeds | T2a-1／T2b：ELGM 乘積格點 k = 5，後驗平均與 SD 對 RTMB 參照 ≤1e−6，對書 ≤0.1 SD | 經典 INLA 例，golden 也有 Seeds；最小、最快 |
| 2 | i05_ohio | T2a-1：θ 用 SR、ELGM | 固定效果離書都 ≤0.11 SD；離得遠的是二元 GLMM 的 σ（RTMB 對書上 INLA 預設 0.24 SD，對書上另一欄 0.64 SD；已驗證，table_book.csv）——正是 INLA 書與文獻說 INLA 會低估變異成分的地方，適合當 σ 的偏斜測項 |
| 3 | i02_iid_binary | 壓力案例：σ 不可辨識，後驗等於先驗 | 書把它當「INLA 不報錯但答錯」（INLA 書 md 行 1072–1114），但 σ 在概似裡完全沒有資訊（RTMB README §2，已驗證），書上的 σ 分位數 0.0036/0.0084/0.0431 和先驗 logGamma(1, 5e−5) 的分位數幾乎相同（讀者代理換算，推論）。所以**不是 Laplace 失準的證據，不當 kill 門檻**；只當 TD18 在偏斜 φ 上的分位數測項 |
| 4 | r13_chimpanzees | T1b／T2a-2：actor 用求積、block 用 Laplace、ELGM | 三層，書值 20/24 ≤0.1 SD，2 秒 |
| 5 | kp07_pisa_grm_school_ord | T1b＋T3a：GRM 學生層加學校 Laplace（M2＋M14），真資料 | 招牌的心理計量三層；估計 588 秒，放慢層 |
| 6 | kp08_lca | T3a 邊際化（M8）加 ELGM | 3 秒；書表只給兩位小數、SD 0.01，所以「1.05 SD」其實是 ≤0.0125 的捨入差（已驗證：diff_raw 全部 \|·\| < 0.0126）。判準要加捨入容差 |
| 7 | r14_social | T3a 多維單位（二維 dyad）加 ELGM | 25 秒；M4 機制的真資料例 |
| 8 | d05_approx_mi | T3a dmnorm 加 M5 | 5 秒，24 列書值 |
| 9 | d07_cfa_3level_cat_ord | 最終壓力：三層類別 CFA，1637 秒，8 GB | 只在里程碑跑，不進每次的檢核 |

### 1.4 把 bench/books 變成第二層檢核的做法（提案，未決定）

**不複製資料。** 用一份清單 `checks/books/manifest.csv` 引用原位置，每列一個「估計量 × 參照」。

清單的欄位：
- 識別：`example`、`book`、`location`（頁、表號，從 table_book.csv 帶過來）、`parameter`。
- 方法：`method_spec`（例如「ELGM k = 5，書的先驗」）。
- 資料：`data_path`、`data_sha256`、`data_rows`。
- 數值：`book_value`、`book_sd`、`ref_value`、`ref_source`（jaba a5f2cd6 的 csv，或 RTMB 的 table_book）。
- 分類：`class`（1 可重現、2 可解釋、3 不可比，照 §1.2）。
- 門檻：`tol_ref`、`tol_book`。
- 排程：`tier`（fast ≤60 秒、slow、milestone）、`torch_stage`。

每個例子一支 runner：
- 讀 manifest，先核對 sha256 與筆數，不符就 skip 並報錯，不靜默。
- 照 `method_spec` 用 jaba.torch 跑，輸出一列一個估計量。
- 腳本從 bench/books 改寫：把讀資料的路徑換成 manifest 的路徑、把 out_csv 換成 checks 的輸出。jaba 原腳本不動。

判準（事前定，研究組提議）：
- 對參照（同方法的 jaba 或 RTMB）：
  - ML 參數相對差 ≤1e−6，−logLik 絕對差 ≤1e−6。
  - ELGM 後驗平均與 SD 差 ≤1e−6（對齊 design.md 的 T2 門檻）。
  - 這是主判準。
- 對書（只有 class 1）：
  - 條件是 `|torch − book| / book_sd ≤ max(0.1, |ref − book| / book_sd + 0.02)`。也就是 torch 不能比參照離書更遠超過 0.02 SD。
  - 0.1 是書的 MCMC 誤差加上 ELGM 誤差的粗估（推論）。
  - 書的 MCMC 標準誤多半沒報，所以不用更緊的門檻。
  - 再加捨入容差：書表只印到第 m 位小數時，容許 `0.5 × 10^(−m)`（kp08_lca 的 SD 是 0.01、值印兩位，不加這項會誤判）。

資料若以後要讓 repo 自足（推論估計）：
- 只收用到的 16 個檔與 d07 的 rds，gzip 後約 0.45 MB。
- 已量的兩個大檔：PISA 354 KB、Trolley 52 KB。其餘 14 檔原始大小合計約 190 KB，gzip 後估約 50 KB。
- 還沒做，等使用者決定。

和 golden 的分工（推論）：
- golden：凍結點上的 fn 與 gr，量的是實作。
- books：最終估計量，量的是整條管線，對外可以說「書上的表格重現得出來」。
- 兩者失敗的意義不同：
  - golden 過而 books 不過，指向最佳化、格點或摘要。
  - golden 不過，指向密度或積分。

---

## 2. L2：ELGM 與 INLA 文獻

讀法：
- 原文一律讀使用者 Dropbox 的 pdf2md（`/home/jw/Dropbox/02_reading/_clauding_pdf2md/<資料夾>/<資料夾>.md`，本機同步）。下文的「md 行」都指這些檔。
- 三個讀者代理分組讀全文。研究組抽查了關鍵行：B24b 行 217–225、344；B24a 行 1759；演講稿行 378；VBC 行 383、400–409；INLA 書行 4553、4727。抽查的都和代理的轉述一致。
- 書目都用 Crossref 核對過（generic User-Agent），卷期頁以 Crossref 為準。
- PubMed 沒有收這些統計期刊，所以沒有 PMID。

### 2.0 跨篇結論：最值得做的技巧，依優先序（推論，理由見各節）

見 §2.4。一句話：jaba 的外層已經接近 aghq 的做法，**最大的缺口在 ψ 層只有 Gaussian 邊際，以及 recentre 版沒有 φ 梯度**。torch 的批次 autograd 剛好補這兩個。

### 2.1 ELGM 與 AGHQ

**Stringer, Brown & Stafford (2023)**
- 書目：JCGS 32(1):84–98，doi:10.1080/10618600.2022.2099403（Crossref 已核）。
- 做法（已驗證，S23 md）：
  - 推論建在 w（潛在場本身）上，不建在 INLA 的增廣 (η, w) 上。Hessian 是 m × m，和 n 無關（§3.2，行 179–193）。
  - 外層 θ 用 AGHQ，以眾數與 Cholesky 做仿射縮放（式 5，行 121–124）。
  - w 的後驗是常態混合，重用同一組格點（式 6，行 127–133）。抽樣是先按權重抽節點 z，再從該節點抽 w（Algorithm 1，行 214–231）。
  - Theorem 1 只給 TV 的 o_p(1)，沒有速率（行 233–241）。
- jaba 已有：除了下面兩項，其餘做法 jaba 都有，jaba_latent 就是式 6。
- jaba 沒有、torch 有優勢的：
  - 對 ŵ_θ 穿過 θ 微分。原文 §6.3 說這要留給未來（行 514）。torch 用 IFT 加 autograd 可以做到。
  - 似然的格點 × 區塊 × 單位批次。原文是用 16 核平行（行 263）。
- 對 B／C／TD18（推論）：
  - B：Theorem 1 是「所有 ψ 抽樣共用一組外層格點」唯一的理論依據，但只到 o_p(1)。
  - C：沒有直接用處。
  - TD18：Algorithm 1 的「先抽 z、再抽 w」就是 components() 加 conditional()$rsample()。原文也說沒辦法直接從 π̃_LA(θ|y) 抽樣（行 512），這支持 TD18 用 SIR 抽 φ。
- 限制（已驗證）：
  - dim(w) 隨 n 成長時，定理不適用（§4.2，行 245–253）。
  - 在非線性參數上，full Laplace 比 ELGM 更偏離 MCMC（Fig. 3，行 403）。

**Howes 的演講稿（2022-11，Waterloo；和 Stringer 合作；資料夾 15-11-22-seminar_…）**
- 講者是 Adam Howes，不是 Stringer（已驗證，行 10–14、449）。
- 重點（已驗證）：
  - aghq 當時對潛在場用 Gaussian 邊際（行 278–282）。
  - Epilepsy 例的 E[β0]（行 378）：NUTS 1.57；所有 Gaussian 邊際都是 1.63；Laplace 和 simplified Laplace 邊際都是 1.57。後驗 SD 0.08，所以 Gaussian 邊際偏約 0.75 SD（換算，推論）。
- 對 jaba 的意義：**jaba 的 ψ 層也只有 Gaussian 邊際**（jaba_latent 的混合，以及 TD18 的 LaplaceNormal）。這是 ψ 邊際偏誤最直接的數字證據。

**Bilodeau, Stringer & Tang (2024)**
- 書目：JASA 119(545):690–700，doi:10.1080/01621459.2022.2141635（Crossref 已核）。
- 版本：B24a（預印本含附錄）和 B24b（正式版）是同一篇。
- 做法（已驗證，研究組抽查）：
  - Theorem 1：滿足 P(k,p) 的對稱規則，正規化常數的相對誤差是 O_P(n^{−⌊(k+2)/3⌋})，條件是 k ≤ ⌊m/2⌋（B24b 行 217–225）。
  - k = 1 時就是 Laplace 的 n^{−1}（Remark 1）。
  - B24a 行 1759 明寫 k = 3、5、7、11 分別對應 n^{−1}、n^{−2}、n^{−3}、n^{−4}。
  - 邊際的 "correct" 做法（式 8）和重新適應的動差（式 9）保住速率。節點重用的動差不在保證內。分位數也不在保證內（B24b 行 460）。
  - 選 k 是開放問題。作者的策略是逐步加大 k，到推論不再變為止（行 344；例子在 k ≈ 7 穩定）。
- **對 jaba 的新發現（研究組由定理推論）：**
  - jaba 在 d = 4–6 用 k = 3，**理論速率和 Laplace（k = 1）同一級**。
  - k = 4 是 n^{−2}，和 k = 5 同級但點數少：d = 3 時 64 對 125。
  - 代價：d = 4–6 從 k = 3 改成 k = 4，點數從 81–729 變成 256–4096（3.2 到 5.6 倍）。讀者代理報告寫「d = 3 只多 1.0 倍」是算錯的，27 → 64 是 2.4 倍，已更正。
  - 這正是 torch 批次的用武之地：點數多 5 倍，批次後的 wall time 未必多 5 倍。
  - 速率是漸近的，常數未知。k = 3 在有限 n 未必比 k = 1 差不多。所以這只是可以驗證的預測，不是結論（見 roadmap X2）。
- jaba 沒有、torch 有優勢的：
  - 按 r(k) 選 k。
  - 自動比較 k 與 k + 3 的穩定檢查：兩組格點可以一次批次算。
  - 式 9 的重新適應動差：取代 skew 預設的節點重用動差，對 π·g 做批次 Newton，Hessian 用 autograd。
  - 式 8 的邊際：所有 ψ0 × 座標一起批次，從鄰點暖啟動。jaba 現在要 (d + 1) 倍成本，還會在尾巴失敗。
- 對 B／C／TD18（推論）：
  - B：外層格點誤差有 n^{−r(k)} 的上界。
  - C：η 會把有效樣本縮成 ηn。η 小時格點誤差變大，所以 SMI 路徑要隨 η 重新適應格點，不能沿用 η = 1 的格點。
  - TD18：marginal()$log_prob 用式 8；icdf 用 log 邊際插值，不用 SIR 原子。
- 限制（已驗證）：
  - Milky Way 例（n = 70）k > 5 時，節點落到約束外（B24b 行 394）。
  - 假設 5 要求先驗在眾數附近有正的上下界，邊界眾數會違反。

**Stringer (2025)**
- 書目：Statistics and Computing 35(1)，doi:10.1007/s11222-024-10536-z（Crossref 已核；Crossref 沒有給頁碼）。
- 做法（已驗證，S25 md）：
  - 對每單位 d 維 AQ 的近似對數似然，求精確梯度。分三部分（行 172–178）：
    - 固定 (û, L) 的偏微分。
    - 經 û(θ) 的部分：IFT，Ĥ ∂û/∂θ = −∂²_{θu}，用現成的 Cholesky 解（行 191–197）。
    - 經 L 的部分：Cholesky 反向 AD，需要三階導數（行 201–207）。
  - Hessian 用精確梯度做一次差分，再走一步 Newton（行 221–239）。
  - 比有限差分梯度快 2–4 倍（行 365、401）。
- **這正是 jaba recentre 版缺的東西**：recentre.R 的註解自己寫「不提供梯度，偏導數離全導數可以很遠」。
- torch 的做法（推論）：
  - 先在 no_grad 下把 û 解到收斂，再帶計算圖走一步 Newton。那一步的導數就等於 IFT 的導數。這和任務 K 驗過的「帶梯度的 Newton 步」是同一個招式（distributions.md §4，相對誤差 1.3e−11）。
  - Hessian 用 create_graph 建，三階導數就自動有。
  - 單位的維度小，可以批次。
- 對 B／C／TD18（推論）：
  - B：給出 cut 變異數 E Var + J Σ₁₁ Jᵀ 所需的精確 J。
  - C：可以求 d log p̃/dη，得到路徑的敏感度。
  - TD18：conditional(phi) 在重新置中後仍然可微。
- 限制（已驗證）：
  - 只適用單一分組因子，交叉效果不適用（行 445–453）。
  - 實際資料要到 k ≥ 17 才穩定（行 421、437）。jaba 的內層預設點數要以這個為警訊。

**Bilodeau, Stringer & Tang (2026)**
- 書目：Bernoulli 32(4):2594–2618，doi:10.3150/25-bej1884（Crossref 已核）。
- 做法（已驗證，B26 md）：
  - 非適應求積在似然集中時不一致（Theorem 1，行 107）。
  - GLMM（Cor. 2，行 382）：(β0, σ) 的誤差項是 m^{1/2} n^{−(r+1)/2}；和組內共變項共用的 β 是 m^{1/2} n^{−r/2}。這裡 m 是單位數，n 是每單位的觀測數。
- 可以變成門檻（推論）：
  - 定義 R = √m · n^{−(r(k)+1)/2}。
  - Laplace（r = 1）、m = 2000、n = 20 時，R ≈ 2.2；k = 7（r = 3）時 R ≈ 0.11。
  - 常數未知，所以配實測：內層 k 與 k + 3 的估計差 > 0.1 SE 就提高 k。
  - 這和 jaba 已有的「q 檢查、2q」同一精神，可以把它的門檻改用 R 排序。
- 其他（已驗證）：引 Tang & Reid，Laplace 誤差是 O(q³ log n / n)（行 431）。可以當作中層 Laplace 區塊維度 q 的警戒（推論）。

### 2.2 INLA 本體

記號對照（推論）：
- INLA 的 θ（超參數）對應 jaba 的 φ。
- INLA 的潛在場 x 對應 jaba 的 ψ。
- jaba 內層逐單位的 θ 在 INLA 沒有獨立一層，會和 x 一起被 Laplace 掉。

**Rue, Martino & Chopin (2009)**
- 書目：JRSSB 71(2):319–392，doi:10.1111/j.1467-9868.2008.00700.x（Crossref 已核）。md 是預印本，節號、式號依預印本。
- 做法（已驗證，md 行號）：
  - **φ 的格點探索**（§3.1，行 207–231）：
    - 以 Hessian 的特徵分解換到 z 尺度。
    - 沿各軸用步長 δ_z 往外走，直到 log 密度降 δ_π（例 2.5）才停，再補上仍滿足條件的組合點。
    - jaba 的 GHe 格點是對稱、k 固定，沒有這個依密度停止的規則。
  - **ψ_i 的三種條件邊際**：
    - Gaussian。
    - full Laplace（式 12–17）：只分解「關注區」，在 GH 橫標上評估，用常態 × exp(三次樣條) 表示。
    - simplified Laplace（SLA，§3.2.3，式 18–23）：位置修正 γ⁽¹⁾、偏度修正 γ⁽³⁾，用三階導數配 skew-normal（附錄 B 式 31–32）。
  - **CCD**（§6.5，行 695–715）：
    - 分式因子點放在半徑 √m 的球面上，加 2m 個軸上點和中心點。m = 5 共 27 點。
    - 權重 Δ = [(n_p − 1)(f0² − 1){1 + exp(−m f0²/2)}]⁻¹，中心點權重是 1 − (n_p − 1)Δ（研究組抽查行 707–713）。
  - **誤差診斷**（§4）：
    - 有效參數數 p_D（式 24，行 378）。
    - 剩餘項 r 的抽樣分位數（行 391–397）。
    - G → SLA → LA 的對稱 KLD 序列（行 399）。
    - SKLD > 0.25 的節點才算 full Laplace（行 599）。
- **CCD 權重的正負（研究組驗算）**：
  - 中心權重 ≥ 0 的條件是 (f0² − 1)(1 + exp(−m f0²/2)) ≥ 1，大約是 f0² ≥ 2。
  - m = 5、f0 = 1.1 時，中心權重是 −3.54；f0² = 2 時是正的。
  - 讀者代理的疑問「中心權重是負的」不是 OCR 問題，是 f0 小時的真實性質。
  - 所以 CCD 要取 f0² ≥ 2，才能讓 TD18 的 components() 直接用節點。
- jaba 沒有、torch 有優勢的：
  - SLA 的非對角推廣（讀者代理的推導，推論）：沿條件平均線 v_i = Σ_{·i}/√Σ_ii 取三階方向導數。用 autograd 的二次 backward，或 H(ψ̂ ± h v_i) 的中心差分（2 d_ψ 個 Hessian × 所有 φ 節點，一次批次）。
  - CCD 取代 d ≥ 7 的 Smolyak nHe：m = 7 是 79 點，m = 10 是 149 點。
  - p_D 與 r 的分位數。jaba 的 laplace_is 估的正是 log E_G[exp r]，但只在 2d + 1 點估再配二次式（推論）。
- 數字（已驗證）：
  - t₃ 最差節點的 SKLD(G, SLA) 是 0.20；Bernoulli 是 0.05（行 423）。
  - Epil 的 β0 是 0.23，主要是平均的修正（行 441）。
  - p_D 與 r/n_d：Epil 121.1、[−0.01, 0.024]；LGCP 1714、[0.004, 0.01]（行 443、639）。
- 限制（已驗證）：
  - x 各分量獨立（沒有平滑借力）時，π̃(θ|y) 的誤差是 O(1)（行 373）。這正是 jaba 內層 θ 用 AGHQ 的理由。ψ 若含「每群一個」的效果，同樣的風險會落到 ψ 層（推論）。
  - φ 後驗多峰而沒有偵測到時，整個方法失敗（行 661）。
  - 格點在 m = 6–12 不可行（行 695）。

**Martins, Simpson, Lindgren & Rue (2013)**
- 書目：CSDA 67:68–83，doi:10.1016/j.csda.2013.04.014（Crossref 已核）。
- 做法（已驗證）：
  - θ_j 邊際的 Laplace 版被否決：每個值都要做一次 m − 1 維最佳化，而且 Hessian 不一定正定（行 190–193）。
  - **免積分的兩片常態邊際**（§3.2.2，式 10，行 229–247）：
    - 沿條件平均線評估聯合密度。
    - 每軸每方向 3 點，算出 σ_{j+} 和 σ_{j−}。
    - 這是 R-INLA 的預設。
  - 線性組合 v = Bx 的邊際：N(Bμ*, BQ*⁻¹Bᵀ) 再混合（行 478–486）。
- jaba 對照（推論）：
  - jaba 的 skew 用 Cornish–Fisher，分位數不保證單調；marginal 要 (d + 1) 倍成本，而且在尾巴會失敗。
  - 兩片常態介於兩者之間：多約 4d 點，cdf 與 icdf 有封閉式且單調，可以批次評估。這些點遠離眾數，要用 recentre。
- 限制（已驗證）：
  - 比細格點失準，但「幾乎不花時間」（行 247）。
  - md 沒有可以當門檻的數字。

**Rue, Riebler, Sørbye, Illian, Simpson & Lindgren (2017)**
- 書目：Annual Review of Statistics and Its Application 4:395–421，doi:10.1146/annurev-statistics-060116-054045（Crossref 已核；md 是 arXiv 版）。
- 做法（已驗證）：
  - Laplace 的精度看「離常態多遠」。低計數 Poisson、小 m 的二項比較難（行 188–194）。
  - 二元玩具（式 8，行 196–206）：ρ = 0.4、0.8，c = 10 時誤差最大。
  - 實用上限：每維 5 點，k = 4 是 625 點；維度 > 2 預設用 CCD（行 326）。
  - 潛在場預設用 SLA 的 skew-normal 混合（行 328–336）。
- **已知失敗**（已驗證，行 304，研究組抽查）：η_i = μ + β z_i + u_i，u 是 iid 隨機效果、二元概似、沒有重複時，π̃(θ|y)「有點偏」。Ferkingstad & Rue 2015 給了修正，md 只有引用。
- 對 jaba（推論）：內層若是「每人題數少的二元資料」，jaba 用 AGHQ 精確積分，正好避開這個失敗區。ψ 層若含每群一個的二元效果，就會落入。books 的 ohio σ 就是這一型（§2.3）。

**Wood (2019/2020)「Simplified integrated nested Laplace approximation」**
- 書目：Biometrika，doi:10.1093/biomet/asz044（Crossref 已核 DOI；卷頁 107(1):223–230 取自 md 行 15–19，Crossref 沒給）。
- 做法（已驗證）：
  - 條件眾數用固定 Hessian 的 Newton 求精確值（行 89）。
  - (H_{−i,−i})⁻¹ 不必重新分解，可以由 H⁻¹ 更新得到（行 123）。
  - logdet 隨 β_i 的變化，用一步 BFGS 秩 2 更新近似（行 97–123）。整個做法只需要梯度。
  - Rue 2009 §5.1 的 t₃ AR(1) 例，1000 份資料，對 JAGS 的 log 平均 χ²（研究組抽查行 165）：

    | 方法 | log 平均 χ² |
    |---|---|
    | Gaussian | 21.38 |
    | SLA | 5.31 |
    | Rue 的 LA | 4.80 |
    | 新法 | 4.51 |
    | 理想值 | 3.91 |

- 和 jaba 的關係（推論）：
  - Wood 鎖定的是 dense、p 中等的 Hessian，**正好是 jaba 稠密 louis 區塊的情境**。
  - torch 沒有 Cholesky downdate 的原語，但行 123 的公式不需要它。
  - 每個（i、β_i 格點、φ 節點）只要幾步 Newton，每步一次 backward，三軸可以一起批次。
- 限制（已驗證）：只比較了一個例子，而且那個例子對 SLA 不利（行 165）。

### 2.3 INLA 後來的改進、教科書、IRT 應用

**van Niekerk, Krainski, Rustand & Rue (2023)「A new avenue for Bayesian inference with INLA」**
- 書目：md 是 arXiv 2204.06797v1。正式版由 Crossref 查到：Computational Statistics & Data Analysis 181:107692，doi:10.1016/j.csda.2023.107692。研究組讀的是 arXiv 版。
- 做法（已驗證，md）：
  - 拿掉增廣，η = Ax，A 是稀疏矩陣（§2.1，行 111–123）。
  - 潛在場邊際只用 Gaussian 策略，偏態只來自對 θ 的混合（式 11–12，行 158–167）。
  - 線性組合的變異數用選擇逆矩陣算：Var(η_j) = Σ A_ji A_jl C_il（式 14–15，行 191–219）。
  - 條件平均用 VBC 低秩修正（式 16–17，行 236–260）。
- jaba 沒有、torch 有優勢的：ψ 導出量（η、ICC 類）的決定性邊際，也就是 diag(AΣAᵀ)。dense 區塊上用批次 Cholesky，也可以跨 φ 節點批次（推論）。
- 限制（已驗證）：
  - 作者承認不修正的 Gaussian 條件邊際誤差會累積到 η（行 101、454）。
  - IRT 例只報時間，沒有準確度（行 369–388）。

**van Niekerk & Rue「Low-rank Variational Bayes correction to the Laplace method」（md 標日期 2023-11-15）**
- 書目：md 沒有期刊、沒有 DOI。Crossref 用題名查不到正式出版版本。研究組只能說它是預印本。
- 另外一條線索（只核了 Crossref 元資料，沒讀）：JCGS 35:1491–1506（2026），doi:10.1080/10618600.2026.2628274，〈Scalable Skewed Bayesian Inference for Latent Gaussian Models Using INLA and Var…〉。看題名是偏態方向的後續，不在 Dropbox。
- 做法（已驗證，md）：
  - 只修正平均，精確度 Q0 固定（式 7–9，行 82–104）。
  - ψ1 = ψ0 + Q0⁻¹_{·I} λ，I 是 p 個選定的分量（式 10–13，行 129–160）。
  - 期望靠每筆 η_i 一維 GH，再在 λ = 0 做二階展開（式 14–18，行 194–245）。所以 λ 是一步 Newton，不需要新的 Hessian，也不需要三階導數（推論）。
  - 選的分量是固定效果，以及連到很多資料的效果（行 182）。
  - **VBC 不改超參數後驗**：式 28（行 383）的 π̃(θ|y) 仍用 ψ0 的 Laplace 比值（研究組抽查過）。
- 準確度（已驗證）：
  - Tokyo 例：相對 INLA 的平均絕對誤差，GA 0.0358，VBC 0.0009（行 439）。
  - 表 2（行 400–409）的 β0 一列：GA 與 VBC 同為 −0.972，INLA −0.664，MCMC −0.934。這和正文說的「VBC 改善」矛盾（研究組抽查證實數字如此），不能當證據。
- jaba 的對應：
  - **VBC 和 laplace_is 互補，不是取代**。laplace_is 修正 log p(y|φ) 的 Laplace 常數，也就是 φ 的後驗；VBC 修正 E[ψ|φ,y]。
  - 障礙（推論）：jaba ψ 層的概似是逐單位對 θ 做 SR 積分，非線性依賴好幾個 ψ。所以原文「η = Aψ、一維 GH」的簡化不成立。
  - torch 的兩條替代路（推論）：
    - ① 直接以 autograd 最小化 E_q[−ℓ(ψ0 + Mλ + L⁻ᵀz)] + KLD，z 用固定的 QMC 點。
    - ② 漸近等價的 δ ≈ −½ H⁻¹ ∇ log det H，靠三階 AD。若概似用到 igamma 的形狀參數或 betainc，R torch 不可微，這條就做不了。
- 對 B／C／TD18（推論）：
  - TD18：conditional(phi)$rsample() 的平均改用 ψ0 + δ(φ)。
  - B：模組 1 的 ψ 抽樣用修正後的平均。δ(φ) 可微，J 照樣可以用 autograd 算。
  - C：目標函數換成 η 加權的概似，在 η 格點上批次解 λ。
  - 診斷用途：|δ|/sd 可以篩選哪些節點值得做 IS。

**Wang, Yue & Faraway (2018)《Bayesian Regression Modeling with INLA》**
- 書目：Chapman & Hall/CRC，ISBN 978-1-4987-2725-9。沒有 DOI。讀書筆記與 md 的行號對應。
- books 用得上的（已驗證，md 行號）：
  - **ohio 二元 GLMM 的 σ**：
    - glmer(nAGQ = 25) 給 2.16（行 4491、4496）。
    - INLA 預設給 1.9256（行 4553，研究組抽查）。
    - INLA 開 correct = TRUE 給 2.0618（行 4727，研究組抽查）。
    - 書建議所有 GLMM 都開 correct（行 4709、4730）。
    - 推論：INLA 低估 σ 約 11%，修正後仍低約 5%。u_i 是一維，每人 4 筆，落在 jaba 的 θ 層（SR 精確積分），jaba 應該重現 glmer 的 2.16。這是 books 層最乾淨的「三方對照」：ML、INLA、INLA 修正。
  - nitrofen（Poisson）：glmer 0.302、INLA 0.29399（行 4178、4212），幾乎沒有落差。可以當對照組。
  - iid 二元：見 §1.3，是後驗等於先驗，不當 kill 門檻。
  - **Ch 10 Framingham 的測量誤差**（行 9152–9373）：
    - 聯合估計 β_x = 1.9574（95% 1.0182–2.8986），天真估計 1.7728。
    - 這是天然的兩模組（測量 → 結果）例子，cut 夾在兩者之間。可以給 B 和 C 一個有書值的端點（推論）。
    - 全書沒有 cut、兩階段的討論（grep 無結果）。
    - 資料不在 bayes_books_rtmb/data。要先查來源（R1 之外的新項）。
- 書的「INLA 最準設定」：strategy = "laplace"、int.strategy = "grid"、dz = 0.1、diff.logdens = 20（行 1057–1062）。

**Lin, Zhang, Tang & Li (2024)、Lin & Tang (2025)：Gibbs-INLA、PG-INLA 的 IRT**
- 書目（Crossref 已核）：
  - Lin 等：BJMSP 77(1):169–195，doi:10.1111/bmsp.12321。
  - Lin & Tang：Statistical Theory and Related Fields 9(1):84–100，doi:10.1080/24754269.2024.2442174。
- 做法（已驗證）：θ 用 Gibbs（Albert–Chib 或 Pólya-Gamma）抽，再把 θ̂ 當已知共變項，逐題用 R-INLA 估。INLA 從頭到尾不積分潛在特質。
- 結果（已驗證，表格數字）：
  - Lin 2024 表 9（行 593–595）：RMSE(a) 在 K = 1/2/5 時，Gibbs-INLA 是 .095／.101／.133，MH-RM 是 .096／.057／.047。
  - Lin 2025 表 2：PG-INLA 在 RMSE(d) 和時間上都最差。
  - 兩篇的正文結論都比表格樂觀。
- 對 jaba：沒有可以借的技巧。它們間接說明 INLA 不能原生處理 a_j·θ_i，這支持 jaba「θ 用 SR、題目參數放外層或 ψ」的定位（推論）。

### 2.4 跨篇綜合：jaba 還沒有、torch 有優勢的技巧，依優先序（推論）

| # | 技巧 | 來源 | jaba 現狀 | torch 的優勢 | 證據的量 | 用在 |
|---|---|---|---|---|---|---|
| X1 | **ψ 層的非 Gaussian 邊際與平均修正**。先做 Wood 法（只需梯度），再做一般式 SLA（skew-normal）；VBC 只修平均 | Wood 2019；Rue 2009 §3.2；VBC | 只有每個 φ 節點一個 Laplace 常態（jaba_latent、TD18 的 LaplaceNormal） | （i、格點、φ 節點）三軸批次，每點一次 backward | Epilepsy 的 Gaussian 邊際偏約 0.75 SD（演講稿行 378）；t₃ 的 χ² 從 SLA 5.31 降到新法 4.51（Wood 行 165） | TD18 的 marginal()；B 的 ψ 抽樣平均 |
| X2 | **外層精確梯度穿過 recentre 的內層 AQ**（IFT 加 Cholesky 反向） | Stringer 2025 | recentre 版不給梯度（recentre.R 開頭的註解） | 帶圖的一步 Newton 等於 IFT 導數，任務 K 已驗證這個招式 | 比有限差分梯度快 2–4 倍（S25 行 365、401） | B 的 J（cut 變異數）、C 的 d/dη、EB |
| X3 | **依 r(k) = ⌊(k+2)/3⌋ 選 k，加上 k 對 k + 3 的自動穩定檢查** | Bilodeau 2024；2026 | d ≤ 3 用 k = 5，d ≤ 6 用 k = 3（d = 4–6 的速率和 Laplace 同級） | 兩組格點一次批次；k = 4 的點數多 2.4–5.6 倍，批次可以吸收 | 定理（B24b 行 217–225）；例子在 k ≈ 7 穩定（行 344）；實際資料內層要到 k ≥ 17（S25 行 421、437） | 所有 ELGM；C 的每個 η 要重新適應格點 |
| X4 | **φ 邊際：兩片常態或重新適應的動差（式 9），取代 Cornish–Fisher** | Martins 2013；Bilodeau 2024 式 8–9 | skew（CF，分位數不保證單調）；marginal 成本 (d + 1) 倍，尾巴會失敗 | 約 4d 點一次批次 | 原文只有定性結果 | TD18 的 marginal()／icdf()；當 SIR 的提案 |
| X5 | **d ≥ 7 用 CCD（f0² ≥ 2，權重全正）取代 Smolyak nHe** | Rue 2009 §6.5；Rue 2017 | 稀疏格點有負權重，分位數給 NA，cancel 比要另外診斷 | 沒有特別優勢（點數少） | 原文只說「幾乎不變」（行 715） | TD18 的 components() 可以直接用節點 |
| X6 | **診斷三件組**：p_D(φ)、r 的分位數（laplace_is 從 2d + 1 點擴到全部節點）、SKLD(G, 修正版) > 0.25 就標記 | Rue 2009 §4 | 有 laplace_is 和 IS 版 log p(y)，沒有 p_D 和逐分量的 SKLD | 小矩陣的 trace、節點批次 | 原文的門檻：SKLD 0.25、\|r/n_d\| ≈ 0.02 | X1 的開關；books 的 ohio σ |

**對招牌菜與 TD18 的總結（推論）**
- **B**：
  - Rue 式 5 的巢狀形式說明，「抽 50 個 ψ」可以換成 ψ 在 z 尺度上的格點或 CCD 節點。這就是決定性 cut 的另一種寫法，和 P-J1-5 的節點分量版是同一件事。
  - X2 給精確的 J，X1 修 ψ 平均。
  - 理論只有 Stringer 2023 Theorem 1 的 o_p(1)。
- **C**：
  - η 把有效樣本縮成 ηn。格點誤差與 Laplace 誤差都隨 η 改變：資料不具資訊時 p_D = 0，Laplace 誤差為零（Rue 2009 行 375）。
  - 所以每個 η 要重新適應格點（X3），不能沿用 η = 1 的格點。
  - X2 給 d log p̃/dη，當路徑敏感度。
- **TD18**：
  - φ：SIR（已定）。X4 可以當提案和封閉式的 marginal。
  - ψ：Laplace 常態要可以換成 X1 的 skew-normal 或 Wood 格點密度，所以 `components()` 的分量類別要留介面。skew-normal 的 cdf 需要 Owen's T，R torch 沒有，要用一維求積（推論）。

**新的檢核案例（給 roadmap）**
- ohio σ 三方對照（INLA 書）：glmer 2.16、INLA 1.93、INLA 修正 2.06。RTMB 的 ML 2.1648、ELGM 後驗平均 2.1688（已驗證，table_book.csv）——ELGM 比 INLA 修正版高 0.64 個書上 SD，貼近 glmer。
- Rue 2017 式 8 的二元玩具：ρ = 0.4、0.8，c = 10，真值可以算。
- Rue 2009 §5.1 的 t₃ AR(1)：Wood 和 Rue 都有原文數字。
- Framingham 測量誤差：給 B、C 用的兩模組例，有聯合估計和天真估計兩個書值。資料來源待查。
