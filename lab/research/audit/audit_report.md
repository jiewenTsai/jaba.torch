# jaba Laplace 層結構稽核（快照 02d8fbf，2026-12-07）

## 問題

心理計量模式的 Laplace 層，多常需要一般稀疏線性代數（稀疏 Cholesky、fill-reducing ordering）？
還是小稠密區塊、區塊對角、箭頭（arrowhead）結構就夠？
否決門檻：心理計量模式中 C3 超過 10%，就否決「一般稀疏 Laplace 對 jaba 心理計量線不重要」。

## 做法

- 只用凍結快照 `/home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba.torch/lab/snap`（`pkgload::load_all`）。
- 測試組：照 `bench/golden/golden.R` 的方式包住 `jaba()`，跑全部測試檔（單一行程，393 秒），每個建出的模式都量一次。
  L5 測試（`JABA_TEST_LEVEL >= 5`）被跳過，沒有量到（Seeds、PoliticalDemocracy SEM）。
- 書的例子：`bench/books/*/*.R` 逐式求值。`jaba()` 只建模，估計函數換成只建模的替身，不擬合，不寫檔。
  依賴擬合結果的後續式子會失敗，迴圈裡第二個以後的模式沒建（例如 x02 的題數掃描）；結構和已建的同型。
- 量法（`probe.R`）：在起始值取 TMB 的內層 Hessian 稀疏樣式（`eng_inner_hessian()` = `obj$env$spHess(random = TRUE)`）。
  - 適應性求積（`quadrature()`）的模式：建好的 obj 裡 θ 也在 random 中。先把 θ 元素併成求積單位（`sr_unit_info()`），
    再取 Schur 補數的樣式：H_bb 加上「連到同一個求積單位的兩個 Laplace 元素相連」。這和 `eng_dense_block()` 的想法相同，但以單位而非元素相併。
  - 固定格點（`grid()`）的模式：TMB 的 SR 磁帶已積掉 θ，`spHess` 直接給積分後的樣式。
  - 只有 Laplace：直接用 H_bb。
- 每個模式記：Laplace 元素數、連通區塊（大小 × 個數）、nnz、最大區塊的密度、
  稀疏 Cholesky 的 nnz(L)（AMD 與自然順序）、貪婪分隔集大小 n_sep（反覆刪最大度數節點直到每塊 ≤ 20）。
- 分類：C0 無 Laplace；C1 最大區塊 ≤ 20；C2 最大區塊 ≤ 500 且稠密（密度 > 0.5），或 n_sep ≤ 20 的箭頭；
  其餘為稀疏，再依題目的定義人工判定（人與題目交叉都在 Laplace、長 AR 鏈 → C3）。
- 去重：程式碼文字＋分層＋Laplace 元素數＋bayes 相同視為同一模式。主要數字用去重後的模式。
- 心理計量標記：程式碼有「人 × 題目」的索引（或因素、潛在類別）時標 yes，再逐一人工檢查改正。
  r12 trolley（人 × 情境的序位模式）標 borderline。

## 結果

建模 525 次，去重後 316 個模式（測試組 255、書 61）。

| 範圍 | C0 | C1 | C2 | C3 | 未分類 |
|---|---|---|---|---|---|
| 全部（去重） | 224 | 86 | 2 | 3 | 1 |
| 心理計量 yes（去重） | 67 | 49 | 1 | 2 | 1 |
| 非心理計量（去重） | 156 | 34 | 1 | 1 | 0 |
| borderline（去重） | 1 | 3 | 0 | 0 | 0 |
| 心理計量 yes（全部建模次數） | 100 | 126 | 2 | 2 | 1 |

- 心理計量 C3 比例：去重 2 / 119 = 1.7%；含 borderline 2 / 123 = 1.6%；只算有 Laplace 層的心理計量模式 2 / 50 = 4.0%；
  以建模次數計 2 / 230 = 0.9%。
- 判定：低於 10%，否決條件沒有觸發。「一般稀疏 Laplace 對心理計量線不重要」在這批模式上成立。

### θ 在 laplace() 的心理計量模式

22 個（去重）。其中 20 個是 C1：題目參數在外層，θ 的 Hessian 是每人一塊（1 維，或因素數 2–3 維，例如 HS CFA 3 × 301、EFA 2 × 301）。
只有題目也放進 Laplace 時才變 C3（下面兩個）。

### C2（稠密區塊）

| 列 | 來源 | Laplace 元素 | 結構 | 心理計量 |
|---|---|---|---|---|
| 472 | irt_extra/x01_verbagg_crossed（`latent = "z"`） | b 24 + delta 24 = 48 | θ 用求積積掉後一個 48 × 48 稠密塊，nnz 2304，AMD 無 fill | 是 |
| 525 | rethinking/r14_social | gr 50（25 戶 × 2） | dyad 用求積積掉後一個 50 × 50 稠密塊 | 否（社會網絡） |

### C3（需要稀疏結構，依題目定義）

| 列 | 來源 | Laplace 元素 | 結構 | 理由 |
|---|---|---|---|---|
| 354 | test-l4-dsl-psychometric：crossed persons and items with DIF（VerbAgg，glmer 對照） | theta 316 + b 24 = 340 | 一個 340 塊，密度 0.134，nnz 15508；L：AMD 8200、自然順序 8200，tril 7924 | 人與題目都在 laplace()（二部圖）。實際上是箭頭：刪掉 24 個題目就全成單點（n_sep = 24） |
| 345 | test-l4-dsl-extensions：random item slope in a CCREM（VerbAgg） | theta 316 + z 48 = 364 | 一個 364 塊，密度 0.232，nnz 30748；L：AMD 16660，tril 15556 | 同上；箭頭邊界 48 |
| 10 | test-l1-dsl：ar1() with measurement error（ARMA(1,1)） | x 150 | 三對角，nnz 448，L 無 fill（299 = tril） | 長 AR 鏈；帶狀，非心理計量 |

兩個心理計量 C3 都是 glmer 式的交叉隨機效果寫法。同一筆 VerbAgg 資料，jaba 的三層寫法（θ 用求積、題目用 Laplace，列 472）就是 C2 的 48 × 48 稠密塊。
所以這兩個 C3 有現成的 C2 替代寫法。它們的 fill 也很小（AMD 增加 3.5% 與 7.1%），用「消去人、留下題目稠密塊」的箭頭解法就夠。

### 未分類與推斷

- 列 289（test-l4-cut：cut(method = "bayes")）：回傳的不是模式物件，沒量。它的兩階段模式（列 247/248/288）都是 C1。
- 列 455（depaoli/d07_cfa_3level_cat_sr）、列 484（kaplan/kp07_pisa_grm_school_sr）：固定格點 SR 磁帶的 `spHess` 在 14 GB 上限下 `std::bad_alloc`。
  分層和列 454/456、483/485 相同，推斷為 C1（標 INFERRED）。
- kaplan/kp08_cfa_grm_srgrid：建模本身 `std::bad_alloc`（二維固定格點），沒有紀錄。分層只有 sr（z1, z2），推斷為 C0，不計入表。
- L5 測試兩個（Seeds、PoliticalDemocracy SEM）沒跑；Seeds 同型在 b10_seeds（C0）與 test-l1-dsl（C1）已量到。

## 限制

- 樣本是測試組與書的例子，不是使用者模式的隨機樣本。測試多為功能測試，資料小；C0 佔多數，因為 jaba 預設把 θ 放進求積。
  所以「只算有 Laplace 層的心理計量模式」的 4.0% 比較能代表 Laplace 層本身。
- 區塊大小是在測試的資料量下量的。下列結構會隨資料長大（推斷，未實測）：
  - C2 的稠密塊大小 = 進 Laplace 的題目元素數（隨題數長，不隨人數長）；r14 隨戶數長。
  - 列 229（學校 + 學生都在 Laplace）：每塊 = 1 + 每校學生數，學生多時變成「1 個中心的箭頭」，仍非一般稀疏。
  - C3 的二部圖隨人數長；長 AR 鏈隨序列長。
- 背景提到的 TPPCM 隨機題目（60 個元素稠密）不在快照的測試組與書例中（列 343 TPPCM 的題目在外層，C0）；它屬 C2。
- 樣式是結構非零（含明確的 0）；θ 併成單位後的 Schur 樣式是上界（任何連到同一單位的兩個元素都算相連）。

## 檔案

- `audit.csv`：每次建模一列（525 列），含 `unique_of`、`psych`、`theta_in_laplace`、區塊、nnz、fill、`class_auto`、`class_final`、`note`。
- `counts.txt`：表格的原始輸出。
- `probe.R`（量法）、`golden_audit.R`（測試組）、`books_audit.R`＋`run_books.sh`（書例）、`collect.R`、`label.R`、`finalize.R`。
- `golden_audit.log`、`books_log/`：執行紀錄。`dump_unique.txt`、`label_review.txt`：每個去重模式的分層與程式碼摘要。
