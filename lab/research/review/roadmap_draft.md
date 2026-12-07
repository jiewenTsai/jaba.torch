# 路線圖草案：從 T2a-1 到招牌菜 B、C 與 Mplus 核心 9 類（研究組，2026-12-07）

**這是草案，給使用者看，沒有任何一項已經決定。**
- 排序、門檻、工作量都是研究組的提議。
- 已採用的決定（TD06、TD11、TD12、TD14、TD18）照原文引用，其他都是建議。
- 根據：
  - design.md §7.1
  - plan_R_migration.md §7
  - prep_T1b_T2a.md、positioning.md、distributions.md
  - 本次的 reading_L.md（books 分類與文獻）

符號：
- **檢核組**：
  - `golden`：checks/golden 的固定點 fn 與 gr。
  - `ml_ref`：研究組 436 案的 ML 參考值。
  - `books`：reading_L.md §1.4 提議的書例層。
- **工作量**：
  - 小 = 一次工程任務內完成（改 1–2 個檔、≤10 個測項）。
  - 中 = 2–3 次任務。
  - 大 = 4 次以上，或要新的資料結構。
  - 這是研究組的粗估，工程組可以改。
- **誰先動**：
  - 研 = 研究組現在就能做（預測、參照值、文獻），不必等。
  - 工 = 要等工程組交件。

---

## 1. 總覽

```
T2a-1（進行中）
  └─ T1b 區塊 Laplace ── D1 純 Laplace 掛鉤 ── T2a-2 cut ML／SAM／C1 ELGM
                                                  ├─ PO 後驗物件（TD18）── T2b 格點批次 ── B 確定性 cut 後驗 ── C SMI η 路徑
                                                  └─ T3a 變換、多維單位、邊際化、密度庫 ── T4 casewise ＋ 核心 9 類涵蓋
                                                                                   （L2 改進項 X1–X6：X2 在 B 之前；X1、X4 在 PO 之後；見 §3）
```

關鍵路徑（推論）：T1b → D1 → T2a-2 → PO → B → C。
- T3a 和 PO、B 可以平行，因為依賴不同的零件。
- T4 的涵蓋門檻要 T3a 先完成。

---

## 2. 各步驟

### S0　T2a-1：ELGM 逐點走稠密 louis 路徑（進行中，工）

| 項目 | 內容 |
|---|---|
| 依賴 | T1a（已收尾，TE07） |
| 檢核組 | golden 層 A（P-T2-1、P-T2-1b、P-T2-2、P-T2-3）與層 C（P-T2a-9）；ELGM 參考表（prep_T1b_T2a.md §2.2，tppcm400 −4844.580964330649） |
| books | 先不納入。研究組要先確認哪些書例走得到 louis 掛鉤（見 R1） |
| kill（已定） | 後驗平均、SD、log p(y) 對 RTMB louis 的差 > 1e-6；浮點極限停止 > 0 次 |
| 工作量 | 進行中 |
| 研究組先做 | **R1**：用 a5f2cd6 對 28 個書例各跑一次 `is_louis()` 和引擎偵測，列出每例實際走 TMB、louis 還是純 SR，只算數值。今天的分類表（reading_L.md §1.1）是從腳本讀出來的，不是實測 |

### S1　T1b：區塊對角 Laplace（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S0 |
| 檢核組 | golden：prep §1.1 的 11 案加 2 個合成案；ml_ref：C1 145 案中的抽樣 |
| books | `Q+L` 型：r13_chimpanzees（2 秒）、k09_baseball（7 秒）、k24_poisson（1 秒）、x03_few_raters（18 秒）；慢層加 kp07_pisa_grm_school_sr（91 秒） |
| kill（已定，TD12） | 時間 > 2 倍 TMB，或記憶體 > 1.5 倍，就 kill，C1 留在 TMB |
| kill（研究組提議） | P-T1b-1 到 P-T1b-8（prep_T1b_T2a.md §1.5） |
| 工作量 | 中到大（新的 [n_blk, c, c] 資料結構，同一求積單位的區塊要合併） |
| 研究組先做 | 已完成（任務 G）；books 的參照值已在 jaba 的 csv |

### S2　D1：純 Laplace 模式的建模掛鉤（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S1 |
| 檢核組 | golden：g238 等純 Laplace 案；ml_ref |
| books | `L,E` 型：b10_seeds、b10_salm、i05_nitrofen、kp07_multilevel（都是純 Laplace 加 ELGM，書值多數 ≤0.1 SD） |
| kill（研究組提議） | 固定點 fn 相對差 > 1e-8（門檻同 P-T1b-1）；`torch_needs_quadrature()` 的拒絕改寫後，原本拒絕的模式不能默默改走 RTMB 又報成 torch |
| 工作量 | 小到中（掛鉤點在建模時，見 plan_R_migration.md §7 的 2b） |
| 研究組先做 | 從 R1 的結果列出純 Laplace 的 books 與 golden 名單 |

### S3　T2a-2：cut ML、global SAM、C1 的 ELGM（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S1、S2 |
| 檢核組 | golden：g242、g234、g301（cut ML）、g238（SAM，含 lavaan）、GLMM、g393、g025（C1 ELGM）；ml_ref |
| books | b10_seeds（ELGM k = 5）、i05_nitrofen、b10_salm（同 S2，這次驗 ELGM 的後驗平均與 SD） |
| kill（研究組提議） | P-M1、P-M3、P-M2（g289 要報錯）、P-T2a-9（prep_T1b_T2a.md §3） |
| 工作量 | 中 |
| 研究組先做 | books 判準的事前凍結：把 seeds、salm、nitrofen 的 class 1 列與 tol 寫進 manifest（R2） |

### S4　PO：後驗物件（TD18，工；排在 T2a-2 之後、B 之前，已定）

| 項目 | 內容 |
|---|---|
| 依賴 | S3（要有 ELGM 的節點與 Laplace 眾數才能包） |
| 檢核組 | golden 的乘積格點 ELGM 案（eight、g025、g393、g400、tppcm400）；`test-l4-cut.R:148` 的常態玩具 |
| books | i02_iid_binary（σ 不可辨識、φ 高度偏斜，分位數最容易錯）；i05_ohio 的 σ（二元 GLMM 的變異成分） |
| kill（已定） | P-J1-1 到 P-J1-6、P-K-1 到 P-K-4（distributions.md） |
| kill（研究組新提議） | books 的 i02：`icdf(c(.025, .5, .975))` 的 log σ 對 RTMB ELGM 的 SIR 分位數差 ≤ 2 MCSE |
| 工作量 | 中（R6 繼承、SignedMixture、S3 包裝、as_draws） |
| 研究組先做 | 已完成介面草案（任務 J、K）；R3：i02 與 ohio 的 SIR 參考分位數（n = 4000，三個種子） |

### S5　T2b：外層格點當批次軸（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S3。PO 不必先完成，但 B 需要兩者都完成 |
| 檢核組 | golden ELGM 案；ELGM 參考表 |
| books | b10_seeds（k = 5，d = 2–3）、i05_ohio、r13_chimpanzees |
| kill（已定，design §7） | 後驗動差對 RTMB 差 > 1e-6；格點批次比逐點快不到 2 倍，就不做批次 |
| 工作量 | 中（bayes.R:389 的分叉版改寫；記憶體要沿節點分段） |
| 研究組先做 | 每案節點數 × 區塊數 × c² 的記憶體估算表，事前標出哪些案要分段 |

### S6　T3a：變換、多維單位、邊際化、密度庫（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S1（多維單位要和區塊合併相容）；與 S4、S5 平行 |
| 檢核組 | golden：distributions.md §2 的 P1–P4 優先表；ml_ref |
| books | kp08_lca（M8）、kp08_cfa_grm_ord15（M2＋M4，二維）、r14_social（二維 dyad）、d05_approx_mi（M5，dmnorm）、k23_ordinal（probit 要 log_ndtr）、r12_trolley_ord（序位）；慢層：kp07_pisa_grm_school_ord（M2＋M14，588 秒）；里程碑：d07_cfa_3level_cat_ord（1637 秒） |
| kill（研究組提議，research_T1.md §338） | 核心 9 類（M1、M2、M4、M5、M8、M9、M10、M12、M16）中，有至少一個 golden 或 books 案在 torch 上 fn 相對差 ≤ 1e-10 的少於 8 類，就重新評估範圍 |
| 工作量 | 大（分 T3a-1 變換、T3a-2 多維單位、T3a-3 邊際化、T3a-4 密度庫，各中） |
| 研究組先做 | 已完成密度對照表（任務 J2）。**R4**：books 補不到 M9、M10、M12、M16，要從 golden 或另找書例補，先列候選 |

### S7　B：確定性 cut 後驗（招牌菜，已採用 TD14；工，研究組可先做參照）

| 項目 | 內容 |
|---|---|
| 依賴 | S3、S4、S5（ψ 抽樣 × 格點 × Laplace 區塊三重批次） |
| 檢核組 | `test-l4-cut.R:148` 常態玩具（精確 cut 後驗 β 平均 0.52171、SD 0.15970）；`test-l4-cut.R:41` 的多層 Rasch cut |
| books | 沒有。28 個書例都不是 cut（reading_L.md §0） |
| kill（研究組提議） | P-H2-B（精度：對 RTMB cut bayes 同 seed，> 1e-4 就 kill；速度：M = 50 時 > RTMB 的 1/2 就 kill）、P-J1-5（節點分量版）、P-K-3（梯度版 cut 變異數） |
| 工作量 | 中到大 |
| 研究組先做 | **R5**：一個非線性的 cut 參照。以多層 Rasch cut 為例，用巢狀 MCMC 或大 M 的 jaba cut bayes 算出 β 的後驗平均與 SD，給 B 一個玩具之外的金標準。只用核 6、7，可以現在跑 |

### S8　C：SMI 的 η 路徑（招牌菜，已採用 TD14；工，研究組可先做預測）

| 項目 | 內容 |
|---|---|
| 依賴 | S7 |
| 檢核組 | 線性高斯玩具（SMI 後驗有解析式，推論） |
| books | 沒有 |
| kill（研究組提議） | P-H2-C（錯設時 β 在 η 路徑上的變動 < 0.2 SD 就 kill；11 個 η 點 > 單次 ELGM 的 8 倍時間就 kill） |
| 工作量 | 中 |
| 研究組先做 | **R6**：讀 Carmona & Nicholls 2020 全文 §2–3（positioning.md §2.3 標的待核對），寫下 SMI 的精確定義；在線性高斯玩具上算出解析的 η 路徑當參照；先跑 P-H2-C 的模擬設計（CFA 加迴歸，n = 300，交叉負荷 0.3） |

### S9　T4：casewise 與核心 9 類涵蓋（工）

| 項目 | 內容 |
|---|---|
| 依賴 | S6 |
| 檢核組 | golden casewise 案；ml_ref |
| books | d03_bsem_crossload_factorscores、d05 的 factorscores（`jaba_casewise()`，也是 local SAM 的前置） |
| kill（design §7，研究組沿用） | score 對 RTMB 版差 > 1e-8；涵蓋：核心 9 類中至少 8 類（分母已改成核心 9 類，TD 見 design.md §7.1） |
| 工作量 | 中 |
| 研究組先做 | 無，等 S6 |

---

## 3. 文獻帶來的改進項 X1–X6（研究組提議，全部未決定）

依據 reading_L.md §2.4。每一項都先由研究組在 jaba a5f2cd6 上用純 R 做「值不值得做」的事前量測。量到的效果小於門檻，就不進工程。

| 代號 | 內容 | 依賴 | 檢核組 | 事前 kill 門檻（研究組提議） | 工作量 | 研究組先做 |
|---|---|---|---|---|---|---|
| X2 | 外層精確梯度穿過 recentre 的內層 AQ（IFT + Cholesky 反向） | S1（T1b）；B 的前提 | golden 的 SR + Laplace 案；TPPCM | autograd 對中央差分的相對誤差 > 1e−6 就 kill；若 k ≥ 3 的 stop-gradient 近似對完整梯度的相對差 < 1e−3，就只做近似版 | 中 | 量 stop-gradient 和完整梯度的差（jaba 的 RTMB 版做得到差分） |
| X3 | 依 r(k) 選 k，加上 k 對 k + 3 的自動穩定檢查 | S5（T2b 批次） | golden ELGM 案（eight、glmm、g025、g393、g400、tppcm400）；books：seeds、ohio、chimpanzees | **研究組的預測**：d = 4–6 的案，k = 4 對 k = 3 的後驗平均差 ≥ 0.02 SD 至少一案。全部 < 0.01 SD 就 kill（理論速率在實務上無感，維持 k = 3）；批次後 k = 4 的時間 > k = 3 的 2 倍也 kill | 小 | 現在就能在 jaba 跑 k = 3、4、6 對照，核 6、7 |
| X1 | ψ 層的非 Gaussian 邊際（Wood 法 → 一般式 SLA）與平均修正（VBC） | S4（PO 的分量介面）；X2（要梯度） | books：ohio（每人 4 筆二元）、chimpanzees；Rue 2017 式 8 二元玩具；Rue 2009 t₃ AR(1)；參照用 jaba_mcmc | 在 C1 的 ELGM 案與 books 上，所有節點、所有分量的修正量 \|δ\|/sd < 0.05，就只留診斷、不進摘要；修正後對 MCMC 的誤差沒有降到 Gaussian 的一半以下，就 kill | 中到大 | 用 jaba_mcmc 當參照，量 Gaussian 邊際在 ohio、chimpanzees 的偏差有多大（epilepsy 的 0.75 SD 是否在 jaba 的案子重現） |
| X4 | φ 邊際：兩片常態（Martins）或重新適應的動差（Bilodeau 式 9），取代 Cornish–Fisher | S4 | golden 乘積格點案；books i02（偏斜） | 對 aghq 的 "correct" 邊際分位數，誤差不比 Cornish–Fisher 小，就 kill | 小 | 純 R 原型：用 jaba 已有的節點讀出 σ±，對照 CF 和 aghq correct |
| X5 | d ≥ 7 用 CCD（f0² ≥ 2）取代稀疏 nHe | S4 | 2PL d = 16 的 bench/elgm；golden 的 d ≥ 7 案 | log p(y) 與後驗平均對大 level 稀疏格點或 MCMC 的誤差 > 現在 nHe level 4 的 2 倍，就 kill | 小 | 先在 jaba 上用 R 寫 CCD 節點，比 cancel 比與誤差 |
| X6 | 診斷：p_D(φ)、全節點的 r 分位數、SKLD 標記 | X1 | 同 X1 | 只是診斷，不設 kill；但要事前凍結門檻（SKLD 0.25、\|r/n_d\| 0.02，取自 Rue 2009） | 小 | 無 |

插入位置（推論）：
- X3 和 X5 不改介面，可以在 T2b 後任何時候做。
- X2 是 B 的前提。B 的 cut 變異數要 J，所以它應排在 B 之前，放在 S5 和 S7 之間。
- X1 和 X4 改的是後驗物件的分量，要在 PO 之後；X1 最好在 B 之前，否則 B 的 ψ 抽樣平均可能帶偏。
- 如果 X1 的事前量測顯示偏差小，B 就照 TD18 的 Laplace 常態做，不必等。

修改後的關鍵路徑（推論）：T1b → D1 → T2a-2 → PO → T2b → **X2** →（X1 視量測結果而定）→ B → C。

新增的檢核案例：
- 二元玩具（Rue 2017 式 8）：真值可以算，研究組可以先做。
- t₃ AR(1)（Rue 2009 §5.1；Wood 有 JAGS 對照的數字）。
- ohio σ 三方對照（glmer 2.16、INLA 1.93、INLA 修正 2.06；RTMB ELGM 2.1688）。
- Framingham 測量誤差（給 B、C 的兩模組書例；資料來源待查，R7）。

---

## 4. 研究組可以現在做、不必等工程組的工作

| 代號 | 工作 | 給哪一步 | 估計 |
|---|---|---|---|
| R1 | 28 書例的實際引擎路徑（TMB、louis、純 SR） | S0–S3 的 books 名單 | 小；只算數值，核 6、7 |
| R2 | books manifest 草稿與 sha256 清單，凍結 class 與 tol | S2 以後全部 | 小 |
| R3 | i02、ohio σ 的 SIR 參考分位數 | S4 | 小 |
| R4 | M9、M10、M12、M16 的補例候選 | S6、S9 | 小 |
| R5 | 非線性 cut 的金標準（巢狀 MCMC 或大 M） | S7 | 中；長跑，核 6、7 |
| R6 | SMI 全文、解析 η 路徑、P-H2-C 模擬設計 | S8 | 中 |
| R7 | Framingham（INLA 書 Ch 10）的資料來源，以及能不能做成 B、C 的書例 | S7、S8 | 小 |
| R8 | X1–X5 的事前量測（見 §3 表的最後一欄），尤其是 X3 的 k = 3 對 k = 4 和 X1 的 Gaussian 邊際偏差 | §3 | 中；只算數值，核 6、7 |

## 5. 要等工程組的

- S0 的結果：T2a-1 交件後研究組審查，這項優先。
- S1 的時間與記憶體：決定 C1 走 torch 還是留在 TMB。這一項決定 B 有沒有速度優勢（P-H2-B）。
- S5 的批次加速比：< 2 倍就不做批次，B 的三重批次也要重估。
