# Phase 1 前置：Z8（交叉隨機效果 Schur 補數精確 Laplace）事前準備與 Z7-2 對抗評析

研究組，2026-12-08。

**工作依據與腳本（唯讀，未修改 `R/`）**：
- Z8 結構盤點腳本：`lab/research/review/taskZ8/inspect_z8.R`，輸出：`z8_inventory.csv`、`z8_details.txt`、`inspect_z8.log`（於本機單執行緒 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch_set_num_threads(1L)` 實跑完成，29/29 案 100% 建模成功）。
- Z7-2 時間剖析腳本：`lab/research/review/taskZ8/profile_z7.R`，輸出：`profile_z7.log`（單行程獨占 CPU 實跑完成）。
- 對照文獻與歷史盤點：Dropbox `/03_writing/00_clauding/jaba 外層引擎讀書筆記/R7_laplace_structure_audit.md`、Z6 判定檔 `lab/research/review/taskZ6/z6_verdicts.csv` 與 `audit_Z6_elgm_coverage.md` §4、Z7 實驗檔 `lab/jaba_torch/z7_synth_time.csv`、`z7_time.csv`、`z7_r1.log`、`eng_Z7.md`、以及 `R/torch_elgm.R` 與 `R/torch_laplace.R`。

---

## 0. 工程組動工前的獨立預測與 kill 門檻（事前鎖定，事後不改）

**先吹哨（範圍口徑前置釐清）**：實測盤點揭露 Z6 的 13 個交叉案中，**僅有 2 案（`g330`, `g338`）是原生純 Laplace 交叉**，其餘 **11 案（`g039`, `g100`, `x001`–`x009`）是「`theta` 在 `sr` 求積層、`b` 在 `laplace` 層」的三層交叉模式**（詳見 §1）。Z8（Schur 補數精確 Laplace）若只做純 Laplace 二部圖消去，無法直接對後 11 案的真實三層目標函數過 R1（因為那 11 案的真實 TMB 目標對 `theta` 做求積而非 Laplace，兩者本就相差數個 nats）。因此下方事前預測與 kill 門檻嚴格區分「純 Laplace 交叉（Z8 核心）」與「三層求積＋中層稠密塊（須銜接 T1b／`torch_louis`）」。

### 0.1 獨立預測
1. **原生純 Laplace 交叉（2 案：`g330`, `g338`）**：
   - 兩案皆為 VerbAgg（$|p| = 316, d_p = 1$；`g338` $|i| = 24, d_i = 1$，`g330` $|i| = 24, d_i = 2$，$N_{\text{obs}} = 7{,}584$，Bernoulli logit）。
   - **最大實作地雷預測**：`g330` 含有非線性參數負荷 `u_slope <- s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])`，違反 `torch_elgm.R` 第一版 `probe_linear()`「每列最多依賴單一 $\phi$ 且成比例」的限制。若工程組直接套用 `torch_elgm_build()`，`g330` 會在建模階段直接失敗，必須改走一般求值器或支援參數向量表達式傳入負荷張量。
   - **精度與效能預測**：以正定檢驗＋Schur 補數精確求解（§4），`g330` 與 `g338` 都能通過 R1（$c_1 \le 10^{-10}, c_2 \le 10^{-6}$，預期實際落在 $10^{-12}\text{–}10^{-10}$），且峰值記憶體在結構化梯度下可壓在 TMB 的 $1.0\text{–}1.3\times$。
2. **11 個 `sr + laplace` 交叉案（`g039`, `g100`, `x001`–`x009`）**：
   - 在**「全轉純 Laplace（`theta` 暫移 `laplace`）」或「聯合找眾數初始化」口徑**下，11 案皆為最簡單的 $d_p = 1, d_i = 1$（$|p| \in \{20, 60, 80, 150\}, |i| \in \{5, 6\}$），Schur 消去應全部通過 R1（對「兩側皆放 `random` 的 TMB 物件」比對），但 `x001`–`x009` 含 `a * (theta - b)` 或 `a[item] * (theta - b)`（其中 `a` 有 log 變換），一樣必須支援對數變換參數或直接走求值器。
   - 在**「真實三層目標函數（`theta` 保留 `sr` 求積、`b` 放 `laplace`）」口徑**下，積掉 `theta` 後中層其實只有單一 $5\times 5$ 或 $6\times 6$ 的稠密塊 $H_{bb}$，**不需要 Schur 消去**；它需要的是「內層逐人求積（AGHQ/GH）→ 彙總為中層 $J\times J$ 稠密 Laplace」（屬於 T1b 範疇）。
3. **擴張合成交叉基準（樣本外必測）**：
   - 在合成 $N_p = 2{,}000, N_i = 50$（$d_p = 1, d_i = 2$，含 30% 隨機缺失作答）與「反向高題數」$N_p = 40, N_i = 400$ 上，若工程組走**樸素 autograd 穿過 Schur 補數**，記憶體會在 $N_p = 2{,}000, M = 100$ 以上明顯膨脹，可能突破 $1.5\times$ TMB 門檻；走 **§4.4 的結構化解析反向（$V_p, V_i$ 寫法）**則可穩定守住 $\le 1.3\times$ TMB。
4. **Z8b（兩層巢套 16 案）**：
   - 16 案中僅 **1 案（`g223`）是原生純 Laplace 兩層巢套**（20 校 × 每校 3 生），另有 2 案純求積（`g157`, `g158`，不適用）、13 案為 `sr + laplace` 三層巢套。把單一全域 $S$ 泛化為批次 `[G, d_top, d_top]` 箭頭 Schur 消去，對 `g223` 以及任意「每校 30–100 生」的純 Laplace 兩層巢套皆應輕鬆過 R1，且結構更簡單。

### 0.2 事前 kill 門檻（對應 TD45 並補足樣本外反例）
1. **R1 精度（硬門檻）**：
   - 原生純 Laplace 交叉 2 案（`g330`, `g338`）＋其餘 11 案之純 Laplace 交叉版本（與 TMB 同把 `theta` 及 `b` 設為 `random` 比對），全部 13 案在內層容忍度 $10^{-12}$ 下必須通過 R1：$c_1 \le 10^{-10}$ 且 $c_2 \le 10^{-6}$；任何一案超標或建不起來即 **kill**。
   - 若 Z8 範圍定義包含 11 案之「真實三層目標（`sr` + `laplace`）」，則對這 11 案的真實 TMB 目標亦須過 R1（否則應於動工前明確將這 11 案的三層目標切歸 T1b，不混算在純 Laplace Z8 內）。
2. **記憶體（TD45 硬門檻）**：
   - 在 `g330`、`g338` 以及合成大案（$N_p = 2{,}000, N_i = 50, d_p = 1, d_i = 2$，Bernoulli logit，50% 作答）上，峰值 RSS（或張量增量記憶體）須 $\le 1.5\times$ TMB；超過即 **kill**（應改採 §4.4 結構化解析反向）。
3. **雙邊自動選擇與反例閘門（研究組外加門檻）**：
   - 反向尺寸合成案（$N_p = 30, N_i = 300$）必須自動消去較大邊（題目側），時間與記憶體不得退化成 $O(300^3)$；
   - 近共線／無錨點交叉案（如 `theta[p] + b[i]` 配極寬先驗 $\sigma_p = \sigma_i = 50$）不得靜默回傳非正定或阻尼後假 $\log\det H$（須符合眾數閘門：收斂處 $\tau = 0$ 必為真 $H \succ 0$，否則拒收）。

---

## 1. 13 個交叉案的完整實測結構表（已驗證）

全部 13 案取自 `z6_verdicts.csv` 中 `reason == "交叉隨機效果（題目 × 人）"`，經 `inspect_z8.R` 實際重播建出 `jaba` 模式並檢查 `layers`、`model_structure()` 與 `obj$env$spHess(random = TRUE)`。

| ID | 來源測試檔 | 分配族 | $N_{\text{obs}}$ | 外層 $d_\phi$ | 實際分層（`torch_layers`） | 求積層 `sr` | Laplace 層 `random` | TMB `spHess` 維度 / 連通結構 | 兩側維度（$|p|\times d_p$ vs $|i|\times d_i$） | Z8 適用歸類 |
|---|---|---|---|---:|---|---|---|---|---|---|
| **`g330`** | `test-l4-dsl-extensions.R` | `dbern_logit` + `dnorm` | 7,584 | 7 | **`laplace`（純）** | 無 | `theta[316]`, `z[24×2=48]` | 364 維，全連通二部圖；$D_p$: 316 塊 (1×1)；$D_i$: **24 塊 (2×2)**；$B$: 滿密度 1.000 | $316\times 1$ vs $24\times 2$ ($M=48$) | **原生純 Laplace 交叉（含非線性參數 `sqrt(1-r^2)`）** |
| **`g338`** | `test-l4-dsl-psychometric.R` | `dbern_logit` + `dnorm` | 7,584 | 5 | **`laplace`（純）** | 無 | `theta[316]`, `b[24]` | 340 維，全連通二部圖；$D_p$: 316 塊 (1×1)；$D_i$: 24 塊 (1×1)；$B$: 滿密度 1.000 | $316\times 1$ vs $24\times 1$ ($M=24$) | **原生純 Laplace 交叉（最標準標竿）** |
| `g039` | `test-l1-model-structure.R` | `dbern_logit` + `dnorm` | 300 | 3 | `laplace+quad` | `theta[60]`（適應 $q=10$） | `b[5]` | 建構期 65 維二部圖（$b\times\theta$ 滿密度）；估計期積掉 $\theta$ 後為 5×5 稠密塊 | $60\times 1$（`sr`） vs $5\times 1$ | **三層混合**（求積積掉 $\theta$；僅找眾數期為二部圖） |
| `g100` | `test-l1-structure.R` | `dbern_logit` + `dnorm` | 100 | 1 | `laplace+quad` | `theta[20]`（固定 `grid`） | `b[5]` | **5 維單一稠密塊**（`nnz=25, dens=1.000`；SR 磁帶已積掉 $\theta$） | $20\times 1$（`sr`） vs $5\times 1$ | **三層混合**（固定格點已積掉 $\theta$，中層純 C2 稠密塊） |
| `x001` | `test-l3-louis.R` | `dbern_logit` + `dnorm` + `dlnorm` + `dunif` | 480 | 3 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 建構期 86 維二部圖；估計期 6×6 稠密塊（共用斜率 `a` 經 log 變換） | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（2PL 交叉，共用 `a`） |
| `x002` | `test-l3-louis.R` | 同上 | 480 | 8 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 同 `x001`（各題斜率 `a[6]` 經 log 變換） | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（2PL 交叉，`a[item]` 在外層） |
| `x003` | `test-l3-louis.R` | 同上 | 900 | 8 | `laplace+quad` | `theta[150]`（適應 $q=10$） | `b[6]` | 建構期 156 維二部圖；估計期 6×6 稠密塊 | $150\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x002`，人數 150） |
| `x004` | `test-l3-louis.R` | 同上 | 480 | 8 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 同 `x002` | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x002`） |
| `x005` | `test-l3-louis.R` | 同上 | 480 | 8 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 同 `x002` | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x002`） |
| `x006` | `test-l3-louis.R` | 同上 | 480 | 8 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 同 `x002` | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x002`） |
| `x007` | `test-l3-louis.R` | 同上 | 900 | 8 | `laplace+quad` | `theta[150]`（適應 $q=10$） | `b[6]` | 同 `x003` | $150\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x003`） |
| `x008` | `test-l3-louis.R` | 同上 | 900 | 8 | `laplace+quad` | `theta[150]`（適應 $q=10$） | `b[6]` | 同 `x003` | $150\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x003`） |
| `x009` | `test-l3-louis.R` | 同上 | 480 | 8 | `laplace+quad` | `theta[80]`（適應 $q=10$） | `b[6]` | 同 `x002` | $80\times 1$（`sr`） vs $6\times 1$ | **三層混合**（同 `x002`） |

> **註記**：`inspect_z8.log` 中 `comp_stats` 於 `g330`/`g338`/`x001` 印出 `n_comp = 316` 或 `6` 係因 `H_sym = H + t(H)` 來自 `obj$env$spHess(random = TRUE)` 的下三角與 `as(..., "TsparseMatrix")` 索引順序造成圖邊方向遺漏（實已由 `b x theta: nnz = 7584 (dens = 1.000)` 與 `nnz = 15168 (dens = 1.000)` 確認兩側之間為 100% 滿連通二部圖，即單一 340 維／364 維連通元件，與 R7 稽核報告的「一個 340 塊 / 一個 364 塊」完全一致）。

### 實測關鍵觀察
1. **13 案裡只有 3 個不重複的模式結構族**：
   - 族 1（純 Laplace）：VerbAgg 交叉隨機截距（`g338`）與隨機截距＋斜率（`g330`）；
   - 族 2（三層 Rasch 交叉）：`g039`（適應性 `theta`）與 `g100`（固定格點 `theta`）；
   - 族 3（三層 2PL 交叉）：`x001`（共用 `a`）與 `x002`–`x009`（各題 `a[item]`）。
2. **`g330` 的 $D_i$ 是 2×2 區塊，且含非線性參數 `r`**：
   - `z ~ laplace(normal(0, 1, dim = c(n_item, 2)))`，每題 2 個元素在觀測式裡同時出現於 `u_int = s_int * z[item, 1]` 與 `u_slope = s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])`，所以 $D_i$ 是 24 個 $2\times 2$ 區塊（$M = 48$），**且 `r` 以非線性 $\sqrt{1 - r^2}$ 進入線性預測子係數**。
3. **這 11 個 `laplace+quad` 案揭露了 Z8 與 T1b 的銜接面**：
   - 為什麼 Z8 的 Schur 消去對這 11 案仍有直接價值？因為 `jaba` 在做適應性求積（`quadrature()`）的第一步，必須先把 `theta` 與 `b` 一起放進聯合 Laplace 找眾數 $(\hat\theta, \hat b)$ 與曲率來定求積中心與尺度——這一步正是二部圖 Schur 消去！
   - 但**後續真正評估三層邊際概似時**，內層是求積積掉 `theta`，只剩中層 $J\times J$ 稠密塊 `b`（不再需要 Schur 消去），因此 Z8 的 Schur 引擎與 T1b 的三層求積引擎必須職責分明。

---

## 2. 16 個兩層巢套案盤點（Z8b 適用性評估）

從 `z6_verdicts.csv` 抽出全部 16 個 `reason == "兩層巢套（學校 → 人）"`，經 `inspect_z8.R` 全部 16 案建模檢驗（`g234`, `g242` 為 `cut()` 兩階段模式）：

| 類別 | 案數 | 案例 ID | 分層與結構 | 是否適用 Z8b 箭頭 Schur 消去 |
|---|---:|---|---|---|
| **純 Laplace 兩層巢套** | **1** | `g223` | `u[20]`（20 校 × 1 維）＋ `t[60]`（60 生 × 1 維，每校 3 生），常態反應。$H$ 為 **20 個獨立的 4×4 星狀箭頭**（`u` 為中心、`t` 為葉節點）。 | **直接適用（Z8b 核心）**。小每校人數（$n_s \le 7$）D1 也能算；每校人數大（$n_s = 20\text{–}100$，超出 `max_dim = 8`）時 Z8b 的分組箭頭 Schur 消去將 $O(G n_s^3)$ 降為 $O(G n_s)$！ |
| **三層混合（`theta` 在 `sr`，`u` 在 `laplace`）** | **13** | `g040`（6 校×10 生）、`g189`/`g190`（25 校×2 生）、`g232`/`g233`/`g234`（cut）/`g240`/`g241`/`g242`（cut）/`g300`/`g339`/`g340`（30 校×20 生）、`g359`（10 校×6 生） | 建構期聯合 `spHess` 為 $G$ 個獨立箭頭（如 30 個 21×21 塊）；**真實估計期**積掉 `theta` 後，`u[G]` 只是 $G$ 個**完全獨立的 $1\times 1$ 區塊對角**（見 `g234 stage2`、`g242 stage2`：`u(n=30, nblk=30, blksz=1)`）。 | **真實目標屬 T1b（三層求積＋1×1 區塊 Laplace）**；Z8b 箭頭 Schur 消去可服務於：① 全 Laplace 對照版（兩層皆放 `laplace`）；② 適應性求積的**聯合找眾數初始化**（取代 TMB `spHess`）。 |
| **兩層皆為 `sr` 求積** | **2** | `g157`, `g158` | `u[10]` 與 `theta[40]` 全在 `sr` 層，無 Laplace 層。 | **不適用**（沒有 Laplace 層）。 |

**Z8b 的設計紅利**：
把 Z8 的二部圖 Schur 消去推廣成支援「$G$ 個獨立連通元件（$G=1$ 為交叉，$G>1$ 為兩層巢套）」幾乎是免費的——只需把 $S$ 從 `[M, M]` 升成 `[G, d_top, d_top]`（每個頂層群組 $g$ 各自做 $S_g = D_{\text{top},g} - \sum_{i\in g} B_i^\top D_{\text{low},i}^{-1} B_i$ 與批次 Cholesky），即可一次統一「全 Laplace 交叉」與「任意每校人數的全 Laplace 兩層巢套」，完全涵蓋 R7 附註提到「學校＋學生都在 Laplace 時，每塊 = 1 + 每校學生數，學生多時變為 1 個中心的箭頭」的擴展需求。

---

## 3. 與歷史盤點 `R7_laplace_structure_audit.md` 的對照

將本次 29 案實測與 Dropbox `R7_laplace_structure_audit.md`（2026-12-07）交叉核對，結果高度一致且相互補強：

1. **心理計量 C3 只有兩個案子，正好就是 `g338` 與 `g330`**：R7 表中列 354（VerbAgg 316+24=340 維，nnz 15,508，AMD 8,200，fill 僅 3.5%）與列 345（VerbAgg 316+48=364 維，nnz 30,748，AMD 16,660，fill 僅 7.1%）完全對應本次的 `g338` 與 `g330`。R7 當時即指出：「實際上是箭頭：刪掉 24 個題目（或 48 個元素）就全成單點，用消去人、留下題目稠密塊的箭頭解法就夠。」
2. **三層寫法把 C3 降為 C2**：R7 列 472（`x01_verbagg_crossed`）把 $\theta$ 用求積積掉後，中層變為 $48\times 48$ 的單一稠密塊（C2）；本次的 `g039`, `g100`, `x001`–`x009` 全是同一結構（中層 $5\times 5$ 或 $6\times 6$ 稠密塊）。
3. **修正先前討論中容易混淆的一點**：TD45 把「Z6 判為交叉的 13 案」一併列為 Z8 的 R1 目標，但 R7 與本次實測都證實：**13 案裡 11 案其實是 C2（求積＋小稠密塊），只有 2 案是真正的二部圖 C3（Schur 補數）**。這讓工程組在動工 Z8 前能先跟協調者確認範圍口徑，避免白做或跑錯對照對象。

---

## 4. Schur 補數精確 Laplace 的數學規格與 6 大數值風險

### 4.1 分塊結構與精確 Newton / 行列式
將所有 Laplace 元素自動依耦合圖二分（或依變數分組）成大側 $p$（$N_p$ 個獨立區塊，最大維度 $d_p$）與小側 $i$（$N_i$ 個區塊，總維度 $M = \sum_{b=1}^{N_i} d_{i,b}$，且自動確保 $M \le \sum_a d_{p,a}$）：
$$H = \begin{pmatrix} D_p & B \\ B^\top & D_i \end{pmatrix},\qquad D_p = \operatorname{blockdiag}(D_{p,1},\dots,D_{p,N_p}),\qquad S = D_i - B^\top D_p^{-1} B \in \mathbb R^{M\times M}.$$
1. **分解與 $\log\det H$**：
   - 批次 Cholesky：$D_{p,a} = L_{p,a} L_{p,a}^\top$（$a=1,\dots,N_p$），成本 $O(N_p d_p^3)$；
   - 解 $W_a = L_{p,a}^{-1} B_a$（$d_p \times M$），組裝 $S = D_i - \sum_{a=1}^{N_p} W_a^\top W_a$，強制對稱化 $S \leftarrow \frac{1}{2}(S + S^\top)$；
   - 稠密 Cholesky：$S = L_S L_S^\top$，成本 $O(M^3)$；
   - 精確半對數行列式：$\frac{1}{2}\log\det H = \sum_{a,r} \log (L_{p,a})_{rr} + \sum_{c=1}^M \log (L_S)_{cc}$。
2. **精確 Newton 步**（解 $H \Delta = g$）：
   - $y_p = D_p^{-1} g_p$（批次 `cholesky_solve`）；
   - $r_i = g_i - B^\top y_p$；
   - $\Delta_i = S^{-1} r_i$（稠密 `cholesky_solve`）；
   - $\Delta_p = y_p - D_p^{-1}(B \Delta_i)$。

### 4.2 消去方向與記憶體複雜度
- **自動選邊（不可寫死消人留題）**：比較兩側的「預估 Schur 稠密塊維度 $M$」。若某模式是小樣本長測驗（例如 30 人 × 500 題），必須自動交換角色改消題目留人（$M = 30$ 而非 $500$）。
- **稀疏矩陣組裝 $B$ 的記憶體控制**：若直接把 $B$ 存成稠密張量 $[N_p, d_p, M]$，當 $N_p = 5{,}000, d_p = 2, M = 100$ 時僅需 $5{,}000 \times 2 \times 100 \times 8 = 8\text{ MB}$，仍在 R torch 輕鬆範圍；當 $M > 500$ 或 $N_p M > 5\times 10^6$ 時才需要分批累加 $S = D_i - \sum_{\text{chunk}} W_{\text{chunk}}^\top W_{\text{chunk}}$（避免一次展開整個 $W$，記憶體壓在 $O(B_{\text{chunk}} d_p M + M^2)$）。

### 4.3 阻尼策略與 $S$ 非正定風險
1. **不可只對 $S$ 加阻尼**：當 $H$ 在遠離眾數處不定、或遇非對數凹模式（如 3PL）、或雙側截距近共線時，必須對**完整 $H$ 雙側同時加對角阻尼**：
   $$D_p^{(\tau)} = D_p + \tau\,\mathrm{diag}(s_p),\qquad D_i^{(\tau)} = D_i + \tau\,\mathrm{diag}(s_i),\qquad s = \max(|H_{\text{diag}}|, 1),$$
   再重算 $L_p^{(\tau)}$ 與 $S^{(\tau)}$，同時檢查 `info_p == 0`、`info_S == 0` 及 $g^\top \Delta > 0$。
2. **眾數閘門不可妥協**：收斂判停後（$\max |g| \le \text{tol}$），必須以 $\tau = 0$ 重算真 $H$ 的 $L_p$ 與 $L_S$ 確認正定，絕不可回傳帶阻尼的假 $\log\det H$。
3. **共線減法消去誤差（Catastrophic Cancellation）**：在 `theta[p] + b[i]`（雙方皆無中心約束或先驗方差極大）時，$D_i$ 與 $W^\top W$ 幾乎相等，可能出現 $S$ 輕微不對稱或單步殘差未達機器精度。實作須加兩道防線：① 固定執行 $S \leftarrow \frac{1}{2}(S + S^\top)$；② 若 Newton 停在浮點底或最後一步 $\|H\Delta - g\|_\infty > 10^{-8}\|g\|_\infty$，自動加做一步迭代精修（iterative refinement）。

### 4.4 外層梯度：結構化解析反向（吸收 Z4 ADELIA 洞見，避開樸素 autograd 爆記憶體）
對比兩條梯度路線：
- **路線 A（樸素 autograd 穿過 Schur）**：沿用 D1 風格，對 $L_p, W, S, L_S$ 建完整高階計算圖，再由 `autograd_grad(half_ld, z)` 求 $a$、解 $Hv = a$、再對 $S_{\text{impl}} = f + \frac{1}{2}\log\det H - v^\top g$ 反傳到 $\phi$。優點是對任意表達式（包含 `g330` 的 `sqrt(1 - r^2)`）都能立刻跑通；**風險**是在大 $N_p \times M$ 時計算圖會留存多份 $B, W$ 中間張量，可能爆過 $1.5\times$ TMB 記憶體門檻（與 ADELIA 表 II 的 `AD-Loop` 同理）。
- **路線 B（結構化解析反向，零 Cholesky 計算圖）**：
  記 $P = D_p^{-1} B$（形狀 $[N_p, d_p, M]$），利用 $L_S$（其中 $S = L_S L_S^\top$）一次算得：
  $$V_p = L_S^{-1} P^\top \in \mathbb R^{M \times (N_p d_p)},\qquad V_i = L_S^{-1} \in \mathbb R^{M \times M}.$$
  對任一觀測列 $r$（只連結人 $p_r$ 與題目 $i_r$，列對兩側潛在變數之係數向量為 $G_{r,p} \in \mathbb R^{d_p}$、$G_{r,i} \in \mathbb R^{d_i}$），精確反矩陣二次型 $q_r = G_r^\top H^{-1} G_r$ 有嚴格非負的分解式（已代數核對，見推導）：
  $$q_r = \big\|L_{p,p_r}^{-1} G_{r,p}\big\|_2^2 + \big\|V_p[:, p_r]\,G_{r,p} - V_i[:, i_r]\,G_{r,i}\big\|_2^2.$$
  由此直接在 `with_no_grad` 下組出 $a = \partial_z(\frac{1}{2}\log\det H)$（對線性預測子模式即 $a = \sum_r (-\frac{1}{2}\ell_r''' q_r) G_r$），解**一次**既有 Schur 系統 $H v = a$ 得到伴隨向量 $v$（並免費附贈 Chok 三階平均修正 $\delta_{\mathrm{TMC}} = -v$！），最後只針對列層級純量目標
  $$\tilde S(\phi) = \sum_r \Big[-\ell_r - \frac{1}{2}\ell_r'' q_r^{\text{const}} + \ell_r' (v^{\text{const}}\cdot G_r)\Big] + \text{prior}(\phi, \hat z)$$
  做**一次**低階 autograd（只穿過 $s_r(\phi, \hat z)$ 與 $G_r(\phi)$，**完全不穿過任何 Cholesky 或 Schur 矩陣**！）。
  - **最妙之處**：這個混合寫法對 `g330` 的 `sqrt(1 - r^2)` 完全相容（因為 $\tilde S(\phi)$ 對 $\phi$ 仍可走一般 autograd 傳過 `s_r` 與 `G_r`），同時把 Cholesky／Schur 徹底移出計算圖，記憶體與速度雙贏！
  - **建議策略**：工程組可先以路線 A 寫出極簡原型過 `g330`/`g338` 的 R1（作對照基準），若大案（$N_p = 2{,}000, M = 100$）記憶體超標，立即切路線 B 並以路線 A 核對梯度到 $10^{-12}$。

### 4.5 兩個容易遺漏的架構地雷
1. **`g330` 的非線性參數負荷**：`u_slope <- s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])` 讓 $G_r(\phi)$ 同時非線性依賴 `(s_slope, r)`，不能假設 `G_r = G0 + A * phi[idx]`。Z8 的結構偵測與求值介面必須保留 D1 求值器（或允許一般可微函數產生 $G_r(\phi)$）。
2. **含 `sr` 的 11 案必須明確分流**：不要讓 Z8 的純 Laplace Schur 消去「靜默接管」標記了 `quadrature()` 的變數；只有在變數皆位於 `laplace` 層（或顯式要求做聯合找眾數初始化）時才啟用 Schur 消去。

---

## 5. 附錄：Z7-2 雙 kill 的研究組對抗評析（實測拆解與路線建議）

### 5.1 事實回顧（已驗證數字）
任務 Z7-2 設定了兩項速度 kill 門檻（`eng_Z7.md` §3）：① golden D1 範圍 89 模組的中位加速倍數 $< 5\times$；② 三個合成 $N=10{,}000$ 模式（SEM 2 維、2PL、GRM $K=5$）任一 $< 5\times$。實際結果**雙雙觸發 kill**：
- Golden 89 模組（`z7_time.csv` / `z7_r1.log`）：中位加速 **1.50×**（範圍 1.16×–1.81×；D1 中位 18 ms vs ELGM 12 ms）。
- 合成 $N = 10{,}000$（`z7_synth_time.csv`）：`sem_10k` **1.70×**（39 ms vs 23 ms）、`twopl_10k` **1.64×**（23 ms vs 14 ms）、**`grm_k5_10k` 0.95×（84 ms vs 88 ms，倒退！）**。

### 5.2 獨立剖析實測（`lab/research/review/taskZ8/profile_z7.R` / `profile_z7.log`）
單執行緒獨占 CPU 下，將三個合成 $N=10{,}000$（$R = 60{,}000$ 列）模式的 `fn` 與 `gr` 時間及 Newton 步數拆解如下：

| 模式 | D1 `fn` (s) | D1 `gr` (s) | D1 總計 (s) | D1 Newton 步 / `n_sub` | ELGM `fn` (s) | ELGM `gr` (s) | ELGM 總計 (s) | ELGM Newton 步 | `fn` 加速 | `gr` 加速 | 總加速 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `sem_10k` | 0.0280 | 0.0180 | 0.0460 | 1.0 / 0.0 | 0.0160 | 0.0110 | 0.0260 | 1.0 | 1.75× | 1.64× | **1.77×** |
| `twopl_10k` | 0.0170 | 0.0090 | 0.0260 | 1.0 / 0.0 | 0.0100 | 0.0060 | 0.0160 | 1.0 | 1.70× | 1.50× | **1.63×** |
| `grm_k5_10k` | 0.0530 | 0.0390 | 0.0920 | 1.0 / 0.0 | 0.0420 | **0.0560** | 0.1000 | 1.0 | 1.26× | **0.70×** | **0.92×** |
| `grm_k5_10k`（改關 `grad_closed` 跑 `autograd gr`） | — | — | — | — | 0.0420 | **0.0430** | 0.0850 | 1.0 | 1.26× | 0.91× | 1.08× |

此外，於記憶體中（不改 `R/`）微基準測試 $R = 60{,}000, K = 5$ 的累積 logit 序位密度與導數：
- 現行 `elgm_ordlogit_ll` 兩層 autograd（`d1 + d2`）：**0.0200 s**；三層 autograd（`d1 + d2 + d3`）：**0.0260 s**。
- 閉式累積 logit（利用 $a - b = c_k - c_{k-1}$ 與 $s$ 無關，得 $d_1 = p_a + p_b - 1$、$d_2 = -q_a - q_b$、$d_3 = q_a(1-2p_a) + q_b(1-2p_b)$，其中 $q = p(1-p)$）：**0.0070 s**（一次全出 `ll, d1, d2, d3`），與 autograd 最大誤差 `dll=0`, `dd1=1.42e-14`, `dd2=1.53e-16`, `dd3=1.51e-16`，比兩層 autograd 快 **2.9×**、比三層 autograd 快 **3.7×**！

### 5.3 四大結構性成因診斷
1. **為何 GRM 是 0.95×（甚至慢於 D1）？——`grad_closed()` 重複建了兩次三階計算圖＋內層仍在跑兩階 autograd**：
   - 在 `R/torch_elgm.R` 第 413–423 行，序位區塊沒有閉式導數，每輪 Newton 的 `acc_fgh()` 對 60,000 列跑 2 層 autograd（一次 20 ms；暖啟動 1 步 Newton 呼叫兩次 `acc_fgh`，光是這裡就吃掉 40 ms！）。
   - 更糟的是在 `grad_closed()` 裡，第 682–688 行建一次 3 階 autograd 算 `d3`，接著第 719–726 行**把完全一樣的 `ll → l1 → l2` 3 階計算圖又重跑一次**來算 `dcut`！結果所謂的「閉式梯度 `grad_closed`」（0.0560 s）竟然比關掉它直接走 `implicit_s` autograd（0.0430 s）還慢 30%，也比 D1 的 `gr`（0.0390 s）慢（`sp_gr = 0.70x`）！
2. **為何 SEM（1.70×）與 2PL（1.64×）在 $N=10{,}000$ 也到不了 5×？——基準 D1 已經夠快＋R↔libtorch 橋接底噪＋長格式張量散射成本**：
   - 經過 Z1b 修正後，D1 在暖啟動（只需 1 步 Newton）上已經很精簡：2PL 整個 `fn+gr` 只要 26 ms、SEM 只要 46 ms。
   - 在 golden 小案（$U = 6\text{–}50$，`z7_time.csv`）上，ELGM 仍要 11–13 ms（D1 16–19 ms），顯示**光是 R 層每輪呼叫數十個 torch wrapper 的固定開銷就有 ~10 ms**，在 R L0 層對 18 ms 的 D1 不可能壓出 5×（那需要 3.6 ms）。
   - 在 $N = 10{,}000$（$R = 60{,}000$）上，D1 與 ELGM 都要對 60,000 列做 `index_select`、`index_add`（CPU 上 `index_add` 吃記憶體頻寬）與 10,000 次 Cholesky；ELGM 省下的僅是 1–2 次 autograd 錄帶開銷（約 10–20 ms），因此在 R L0 層的真實天花板就是 **1.6×–2.0×**（這與先前 TE45/TE47 連 AOTI C++ 編譯都只快 1.5×–2.0× 完全吻合，當初 5× 的預測高估了 D1 的 autograd 佔比）。
3. **藏在程式碼裡的隱藏地雷（大步長／冷啟動還沒暴露）**：
   - `eng_Z7.md` §1.3 聲稱內層 Newton「只算還沒收斂的單位（遮罩）」，但 `R/torch_elgm.R` 第 535、550 行僅把 `step` 乘上 `active` 遮罩，**`acc_fgh()` 每輪依然對全部 $U$ 個單位、$R$ 列全量重算**！在本次 $10^{-4}$ 微小步長（1 步收斂）下沒出事，但遇到冷啟動或優化初期需要 6–10 步 Newton、只有少數極端單位未收斂時，D1 有 Z1b 的 `sub_chunk()` 真正縮減張量，ELGM 沒有，這時 ELGM 的速度劣勢會進一步擴大。
4. **建立時間反而更慢（`build_elgm` 0.36–0.65 s vs `build_d1` 0.15–0.36 s）**：
   - 因為 `torch_elgm_build()` 透過逐參數微擾 `probe_linear` / `probe_scale` 反覆呼叫 D1 求值器探測結構（$O((P + d) \cdot \text{blocks})$ 次），外層參數一多，建立開銷反而高於 D1。

### 5.4 研究組建議：ELGM 樣板接下來該扮演什麼角色？
**核心結論：停止把 ELGM 樣板當成「比 D1 快 5× 的純 Laplace 加速器」來優化——這個目標在 L0 R torch 下物理上就不成立（即使補完閉式 GRM 導數，GRM 預估只到 ~3.3×，SEM/2PL 仍在 1.7×–2.0×）。**

具體建議（三點）：
1. **重新定位 ELGM 樣板（保留，但改以「功能載體」而非「Laplace 5× 加速」為價值主張）**：
   - 樣板在 Z7-1（87/87 過 R1）與 Z7-3（**內層 AGHQ $Q > 1$＋每單位分數參數複製法 `scores()`**）全部過關，這兩項才是 D1 **完全沒有**、且對後驗物件、三明治／MD SE、以及招牌菜 B+C 不可或缺的核心能力！
   - 此外，樣板結構乾淨（模式結構已張量化），未來做**外層格點批次化（$G \ge 100$ 個 $\phi$ 點同時評估）**或消費級 GPU 混合精度試驗時，ELGM 樣板是最好的載體（遠比 D1 一般求值器適合加一個批次維度）。
2. **只補「低成本、高收益」的閉式 GRM 導數（約 25 行 R 碼），不為了追 5× 去過度複雜化樣板**：
   - 我們已驗證累積 logit 序位的閉式 $d_1, d_2, d_3$ 只需取該列左右兩切點 $c_{y-1}, c_y$ 做兩次 `sigmoid`（$d_1 = p_a + p_b - 1$，$d_2 = -q_a - q_b$，$d_3 = q_a(1-2p_a) + q_b(1-2p_b)$），對切點的偏導同樣有極簡閉式（只有 $c_{y-1}$ 與 $c_y$ 兩項非零！），25 行即可把 GRM 的 0.95× 翻轉到 ~3× 以上、徹底消滅 GRM 倒退的難看數字，且不引入任何新依賴。
   - 若未來有大步長冷啟動需求，再補「當 `active` 比例 $\le 0.5$ 時只對 active 列做 `acc_fgh`」的真 active set 縮減；目前不急於進 Z8 之前做。
3. **資源立即轉進真正決定涵蓋率與招牌菜的關鍵路徑**：
   - 不要卡在 Z7-2 追逐無法達成的 L0 5× 速度門檻；補完 GRM 閉式（選配，半天內可畢）後，立刻把工程能量投入 **Z8（交叉 Schur 補數精確 Laplace）→ T1b（三層求積＋中層 Laplace）→ 後驗物件（含 Z4 免費三階平均修正 $\delta_{\mathrm{TMC}} = -v$）→ 招牌菜 B+C**。
