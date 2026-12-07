# jaba.torch 的定位：模組化估計與 factored regression，以及招牌方法候選

研究組，任務 H，2026-12-07。

- 標記：
  - 「已驗證」指實際跑過、讀過原始碼，或讀過原文或摘要（附 DOI 或 PMID）。
  - 「推論」指沒有實證。
- 文獻查核方式：
  - 心理計量與生統期刊先查 PubMed。
  - 統計、計算期刊與 arXiv 用 Crossref 或 arXiv API 核對書目。
  - 只讀了摘要的，寫「讀摘要」；沒讀到全文的細節不引用。
- jaba 的程式碼一律讀 `checks/golden/jaba_a5f2cd6` 快照，沒有動 `lab/jaba_torch/`。

## 0. 先講結論

1. **H1：協調者的看法大致對，但有兩處要修正。**
   - 對的部分：factored regression 是「怎麼把聯合分配寫出來」，模組化推論是「估計時資訊怎麼流」，兩者正交，可以疊在一起用。
   - 修正一：兩者不是完全無關。factored regression 用連鎖律把聯合分配拆成一串條件分配，每一個條件分配天然就是候選的「模組」。所以 factored 的寫法替 cut 劃好了邊界。
   - 修正二：cut 切在「共變項模式」和「分析模式」之間時，在 MAR 下可能有偏誤（§1.4，推論，附預測）。cut 不是在任何兩個因子之間都安全。
2. **jaba 的語法今天就能寫「factored regression 加上因子之間的 cut」**（已驗證，讀碼與測試）。
   - jaba.torch 要等 T1b，因為 cut 與 SAM 的 golden 案都是 C1（見 prep_T1b_T2a.md §0）。
   - 缺 SMI：`cut()` 只接受 se、draws、feedback、seed 四個引數，沒有影響力參數 η。
3. **前人**：
   - 有人把 cut 用在傾向分數（McCandless et al. 2010）。
   - 有人比較過 Bayesian 和 SAM（Cox & Kelcey 2025），但沒有用 cut 後驗。
   - 我**沒找到**「factored regression 或測量模式加上 cut、SMI」的文獻。搜尋有限，只能說「沒找到」，不能說「沒有人做過」。
4. **H2：三個候選裡，我推 B 加 C，不推 A。**
   - **B**：確定性 cut 後驗。把 ψ 抽樣與 ELGM 格點當成兩條張量軸，免去巢狀 MCMC。
   - **C**：SMI 的 η 路徑。從 cut 到完整貝氏，一次算出一條結構參數的曲線，當作測量與結構衝突的診斷。
   - **A**：逐人小批次的隨機逼近。在這台機器上（沒有 GPU）贏不了全批次，排最後。
5. **sTiles**：
   - 「同一個樣式一次分解多個超參數點」和 B 在計算層是同一個想法，INLA 本來就這樣做。所以 B 不能宣稱「格點批次化」是新的。
   - 我們的差別在統計層：模組化、心理計量的區塊結構、自動微分。
   - C3 不建議依賴 sTiles。原因是授權、不能微分，而且 C3 案很少（§2.4）。

## 1. H1：factored regression 與 cut、SMI、SAM

### 1.1 兩邊各是什麼（已驗證，讀摘要）

**Factored regression，也叫 sequential specification。**

- Lüdtke, Robitzsch & West (2020)：用「sequential modeling」處理含非線性效果且有缺失的迴歸，以貝氏估計。
  - 出處：Psychol Methods 25(2):157–181，PMID 31478719，doi:10.1037/met0000233。
- Keller & Enders (2023)：多層、有跨層交互作用的情境。把聯合分配拆成「分析模式」和「不完整預測變項的模式」兩部分。
  - 出處：Multivariate Behav Res 58(5):938–963，PMID 36602079，doi:10.1080/00273171.2022.2147049。
- Enders & Keller (2026)：FSEM。
  - 出處：Psychol Methods 31(4):724–748，PMID 41910544，doi:10.1037/met0000826。
  - 依摘要，FSEM 把觀察變項與潛在變項的聯合分配重寫成一組單變量、多變量的子模式，每個子模式用迴歸式寫。
  - 摘要明說它與機率連鎖律的關係。
  - 潛在變項當成缺失資料，用貝氏資料擴增（MCMC）插補。
- 同一條線的還有：
  - Enders, Du & Keller (2020)：Psychol Methods 25(1):88–112，doi:10.1037/met0000228。只核對了書目。
  - Grund, Lüdtke & Robitzsch (2021)：PMID 34027594，doi:10.3758/s13428-020-01530-0。
  - Erler et al. (2016)：PMID 27042954，doi:10.1002/sim.6944。
  - Erler et al. (2019)：PMID 29069967，doi:10.1177/0962280217730851。
  - Du et al. (2022)：PMID 33529056，doi:10.1080/00273171.2021.1874259。

**模組化推論。**

- Plummer (2015)：cut 分配。
  - 出處：Stat Comput 25(1):37–43，doi:10.1007/s11222-014-9503-z，Crossref 核對。
  - jaba 的 cut.R 引用的是它的式 2 與式 4。
- Carmona & Nicholls (2020)：SMI。
  - 出處：AISTATS，PMLR 108:4226–4235，讀 PMLR 摘要頁。
  - SMI 是以影響力參數為索引的一族推論，標準貝氏和 cut 是它的兩端。
  - 原文：「SMI allows tunable and directed information flow between modules」。
- Liu & Goudie (2022)：SACut，cut 後驗的隨機逼近演算法。
  - 出處：Stat Comput 32:7，PMID 35125678，doi:10.1007/s11222-021-10070-2。
- Yu, Nott & Smith (2023)：用變分推論算 cut 後驗。
  - 出處：Stat Sci 38:490–509，doi:10.1214/23-sts886。只核對了書目，沒讀內容。
- Frazier & Nott (2025, 2026)：
  - Bayesian Anal 20(4):1647–1675，doi:10.1214/24-ba1448。
  - JASA 121:1588–1600，doi:10.1080/01621459.2025.2580690。
  - 只核對了書目。

**SAM 與兩步估計。**

- Rosseel & Loh (2024)：
  - 出處：Psychol Methods 29(3):561–588，PMID 36355708，doi:10.1037/met0000503。
  - 依摘要：先估測量部分，再估結構部分。
  - local SAM 把潛在變項的平均與共變異寫成觀察摘要統計量和測量參數的函數。
  - global SAM 固定測量參數，再估結構參數。
  - 附兩步修正的 SE。
  - 摘要明說 SAM「是估計策略，不應視為建模工具」。
- Bakk & Kuha (2018)：潛在類別版的兩步法，第一步只估測量模式，第二步固定它。
  - 出處：Psychometrika 83(4):871–892，PMID 29150817，doi:10.1007/s11336-017-9592-7。
- Croon 校正的因素分數迴歸：
  - Devlieger, Mayer & Rosseel (2016)：EPM 76(5):741–770，PMID 29795886，doi:10.1177/0013164415607618。
  - Devlieger, Talloen & Rosseel (2019)：EPM 79(6):1017–1037，PMID 31619838，doi:10.1177/0013164419844552。
- Bogaert, Loh & Rosseel (2026)：「Consistent Factor Score Regression」，把 FSR 與 SAM 接起來。
  - 出處：EPM，PMID 41509553，doi:10.1177/00131644251399588。
- Vieira, Slupphaug & Rosseel (2026)：LSAM 的非線性延伸與兩步 SE。
  - 出處：Psychol Methods，PMID 42423714，doi:10.1037/met0000851。
- Cox & Kelcey (2025)：在多層與部分巢套的潛在交互作用 SEM 中比較 Bayesian 與 SAM。依摘要，SAM 較穩，Bayesian 在跨層潛在交互作用時有困難。
  - 出處：Behav Res Methods 57(11):320，PMID 41125847，doi:10.3758/s13428-025-02840-x。

### 1.2 協調者的初步看法：哪裡對，哪裡要改

| 協調者的說法 | 判定 | 根據 |
|---|---|---|
| factored regression 是「寫聯合模式的框架」 | 對（已驗證） | Enders & Keller 2026 摘要：用連鎖律把聯合分配拆成子模式 |
| 模組化推論是「管資訊流向」 | 對（已驗證） | Carmona & Nicholls 2020 摘要：「directed information flow between modules」 |
| 兩者互補 | 對，但要補一句（推論） | 連鎖律的每個因子就是一個候選模組。factored 寫法決定**能在哪裡切**，cut 或 SMI 決定**切了以後資訊怎麼流**。兩者不是完全獨立的兩件事：寫法不同（例如 x 對 y 與 y 對 x 的順序），能切的地方也不同 |
| SAM 和校正的因素分數迴歸有關 | 對，但要說精確（讀摘要） | global SAM 就是 cut 的 ML 版：固定 ψ̂，第二步估 β，加兩步修正 SE。jaba cut.R 的註解（第 9–12 行）也這麼寫，並註明省略兩步分數的交叉項，與 `lavaan::sam(se = "twostep")` 相同。和「Croon 校正的 FSR」對應的是 local SAM：兩者都用測量參數去校正潛在變項的動差。Bogaert et al. 2026 的標題就是 consistent FSR。我沒讀到全文，所以「local SAM 等於某一種 FSR」只算推論 |
| （協調者沒提）factored regression 預設用 MCMC，cut 在貝氏與 ML 都有版本 | 補充 | Blimp 的 FSEM 用 MCMC 資料擴增（摘要）；jaba 的 cut 有 ML 兩步與確定性貝氏兩種（§1.3） |

### 1.3 jaba 的語法今天能做到什麼（已驗證，讀碼與測試）

**Factored regression 的寫法：已經有。**

- `test-l4-missing.R:1–27`：
  - 寫 `x[i] ~ dnorm(mx, sd = sx)`，再寫 `y[i] ~ dnorm(b0 + b1 * x[i], sd = s)`，這就是 Lüdtke 2020 式的兩個因子：共變項模式與分析模式。
  - x 缺的元素自動變成潛在變項，放在 random（Laplace）或 sr（求積）層積分掉。
  - 對 lavaan FIML 的 log-likelihood，容忍 1e-4。
- `frontend.R:90–91`：資料裡有 NA 的變項，系統給的理由字串是「its missing values are integrated out」。
- 部分觀察的二元、類別預測變項用加總積分：`test-l4-missing-discrete.R:36`、`:59`。
- 和 Blimp 的差別：
  - jaba 用 ML 或 ELGM 積分掉缺失，不做 MCMC 插補。
  - 潛在變項也一樣，放在求積或 Laplace 層。

**cut 的寫法：已經有，作用在參數上。**

- 語法：`b ~ normal(...) |> cut()`（`cut.R:1–3`，`cut_split()` 在 `:24`）。
  - 被 cut 的 ψ 只由測量模組決定。模組由同一份模式碼依規則切出來（`cut.R:3`）。
- method = "ml"：兩步 ML，SE 有 corrected、sandwich、md、naive 四種（`cut.R:4–6`）。
- method = "bayes"：
  - 第一步用 ELGM 抽 M 組 ψ，預設 M = 50（`cut.R:277`）。
  - 每一組 ψ 放進 data，第二步再跑一次 ELGM。
  - 等權合併（`cut.R:739–743`，對應 Plummer 2015 式 2、式 4）。
  - **第二步是確定性的求積，不用巢狀 MCMC**（`cut.R:743` 的註解）。
- `feedback = TRUE`：另外估一次完整模式，逐個比較 β 的平均差與 SD 比（`cut.R:744–752`）。
  - 註解記錄了原本想用重要性權重回收完整後驗，實測 ESS 太低（16.5/50 到 25.3/40），已放棄。
- 測試：
  - cut 等於 lavaan global SAM：`test-l4-cut.R:67`，HolzingerSwineford1939。
  - cut bayes 等於常態模式的精確 cut 後驗：`:148`。
  - 不能切的地方報錯：`:96`。

**「在因子之間 cut」：可以寫。**

- 共變項模式的參數（例如 mx、sx）可以寫 `|> cut()`。
- 測量模式的參數（負荷、截距）也可以，這就是 SAM 的情形。
- 但有兩件事 jaba 沒做：
  1. **SMI**：`cut_args <- c("se", "draws", "feedback", "seed")`（`cut.R:14`），沒有 η。
  2. **cut 的位置對不對，jaba 不檢查。** 見 §1.4 的 MAR 陷阱。

**jaba.torch。**

- cut 與 SAM 的 golden 都是 C1，要等 T1b（prep_T1b_T2a.md §0 第 2 點，已驗證）。
- 語法層 jaba.torch 不用改，因為語法是 jaba 的，jaba.torch 只換計算引擎。

### 1.4 一個要寫進文件的陷阱：在共變項模式上 cut（推論，附預測）

- 情境：x 部分缺失，缺失機制依賴完整觀察的 y（MAR on y）。
- 完整模式（joint ML 或 FIML）在 MAR 下可以忽略缺失機制。
- 若對共變項模式的參數 ψ = (mx, sx) 下 cut，第一步只用 p(x_obs | ψ)。這時 x_obs 不是 x 的隨機樣本，因為哪些人缺 x 取決於 y。
  - 推論：ψ̂ 有偏誤，而且會經由第二步的 b1 傳下去。
- 反過來，對測量模式下 cut（SAM）沒有這個問題，因為指標通常沒有依 y 決定的缺失。
- **預測 P-H1-1**：
  - 資料：n = 2000，x ~ N(0, 1)，y = 0.5x + e（e 的 SD 1），y 大於中位數的人有 40% 缺 x。
  - 預測：cut ML 的 mx 偏誤 > 0.1，b1 偏誤 > 0.02（200 次複製的平均）。完整 FIML 的 mx 偏誤 < 0.01。
  - kill：cut 的 mx 偏誤 < 0.03。那樣這個陷阱不值得寫。
  - 我沒跑。這是給工程組或下一輪研究組的事前預測。
- 如果成立，jaba 應該在 cut 的模組裡有缺失資料、且缺失可能依賴第二模組的變項時給警告。
- **任務 I 的結果見 §3**：mx 的偏誤成立（−0.091）；b1 的偏誤比預測小（−0.009），但不隨 n 縮小；SAM 的 β 沒事。

### 1.5 前人做過沒有

| 組合 | 找到的 | 結論 |
|---|---|---|
| cut 用在迴歸調整與傾向分數 | McCandless et al. 2010，Int J Biostat 6(2)，PMID 21972431，doi:10.2202/1557-4679.1205 | 有，但不是潛在變項 |
| 兩步或 SAM 的 ML 版 | Rosseel & Loh 2024；Bakk & Kuha 2018 | 有，頻率學派 |
| Bayesian 對 SAM 的比較 | Cox & Kelcey 2025 | 比的是完整 Bayesian 對 SAM，沒有 cut 後驗 |
| factored regression 加上 cut 或 SMI | PubMed 搜「cut + missing/imputation/measurement error」298 篇，題名掃過，沒有相關的；Crossref 搜「modularized Bayesian + missing data imputation + cut」與「cutting feedback + latent variable measurement」都沒有 | **沒找到** |
| 心理計量的測量—結構模式用 cut 後驗（Bayesian SAM） | Crossref 搜「Bayesian structural after measurement」只找到 Cox & Kelcey 2025 和 Vieira et al. 2026，兩篇都不是 cut | **沒找到** |

- 限制：PubMed 收錄心理學方法期刊不完整，Psychometrika、SEM 期刊、JEBS 的部分文章不在 PubMed。Crossref 的關鍵字搜尋又不精確。
- 下一步：用 Consensus 或 OpenAlex 從 Rosseel & Loh 2024、Plummer 2015 往後追引用文獻，看兩邊有沒有交集。這一輪沒做。

## 2. H2：招牌方法候選

- 先說 mirt 的 MHRM 為什麼成為招牌：
  - 它解決高維潛在變項（維度多，求積爆掉）的 MML。
  - 方法是用 MH 抽潛在變項，再做 Robbins–Monro 隨機逼近。
  - 出處：Cai 2010 Psychometrika 75(1):33–57，doi:10.1007/s11336-009-9136-x；JEBS 35(3):307–335，doi:10.3102/1076998609353115，都經 Crossref 核對。
  - 隨機逼近的源頭：Robbins & Monro 1951，doi:10.1214/aoms/1177729586；Gu & Kong 1998 PNAS 95:7270，doi:10.1073/pnas.95.13.7270；Delyon, Lavielle & Moulines 1999 Ann Stat 27:94–128，doi:10.1214/aos/1018031103。
- 招牌要符合三個條件：
  1. 一個別人做得到但很痛的問題。
  2. jaba.torch 因為三層結構與 torch 而特別適合做。
  3. 一個能被數字推翻的主張。

### 2.1 候選 A：逐人小批次的隨機逼近三層 Laplace

- **解決什麼、對誰**：
  - 問題：N 很大（10⁵ 以上）的 IRT 與潛在變項模式的 MML。
  - 對手：
    - mirt MHRM。
    - Zhang, Chen & Liu 2018 的改良隨機 EM：BJMSP 73(1):44–71，doi:10.1111/bmsp.12153，Crossref 核對。
    - Urban & Bauer 2021 的 IWAE：Psychometrika 86(1):1–29，PMID 33528784，doi:10.1007/s11336-021-09748-3。依摘要，它比 MH-RM 快，結果相近。
- **為什麼 torch 和三層結構可行**：
  - 外層參數固定時，人與人獨立，所以每人的邊際對數概似可以各自算，再對外層取梯度。
  - 和 MHRM 的差別：MHRM 用 MH 抽 θ，內層有 MCMC 雜訊。我們內層用求積或 Laplace，**內層是確定性的**，隨機性只來自抽人。
  - 推論：梯度變異數較小，步長較好調。
- **我為什麼不推**（已驗證的部分）：
  - 我在 prepG/batch_chol.log 量過：20000 塊 × 6 維的批次 Cholesky 加反傳只要 0.036 秒。
  - 所以 N = 2 萬以內，全批次一次梯度很便宜，小批次只在 N 遠大於此時才有優勢。
  - 這台機器沒有 GPU（已驗證，`nvidia-smi` 不存在）。
  - SE 還是要全資料過一次。
  - IWAE 已經在大 N 加多維度占了位置。
- **預測 P-H2-A**：
  - 設定：N = 10⁵，20 題 2PL 加 testlet（每人 4 個 testlet 效果在 Laplace）。
  - 預測：小批次 SA 在 wall time 上比全批次 L-BFGS 快 **不到** 2 倍，兩者都收斂到 |Δpar| ≤ 0.1 SE。
  - kill（我的預測被推翻）：SA 快 3 倍以上。那時 A 應該重新列為招牌。

### 2.2 候選 B：確定性 cut 後驗，ψ 抽樣與 ELGM 格點當兩條張量軸

- **解決什麼、對誰**：
  - 問題：測量—結構模式的 cut 後驗，也就是 Bayesian 版的 global SAM。
  - 對手各自的現況：
    - Plummer 2015 的巢狀 MCMC：每個 ψ 抽樣都要跑一條內 MCMC 鏈，理論上要內鏈收斂。
    - Liu & Goudie 2022 的 SACut：隨機逼近，仍是 MCMC。
    - Yu, Nott & Smith 2023：變分。
    - lavaan sam：頻率學派，沒有後驗。
    - Blimp：只有完整貝氏，沒有 cut。依 FSEM 摘要，沒提模組化。
  - jaba 已經有確定性 cut（§1.3），但在 RTMB 上是 M 次獨立的 ELGM。
- **成本（已驗證加推論）**：
  - prep_T1b_T2a.md §2.2 量到 TPPCM 400 × 10 的一次 ELGM 在 RTMB 要 679 秒（729 個格點，單核）。
  - 推論：第二步大小相近時，M = 50 的 cut bayes 要 50 × 679 秒，約 9.4 小時。
  - 小模式（g-案，ELGM < 2 秒）則不痛。
- **為什麼 torch 和三層可行**：
  - 第二步的計算是 [M 個 ψ] × [K 個格點] × [B 個 Laplace 塊] 的三重批次。
  - C1 的 Laplace 層每單位一塊，批次 Cholesky 的 batch 維就是 M × K × B（prep_T1b_T2a.md §1.3：`linalg_cholesky_ex` 逐塊回報 info）。
  - 記憶體是限制。推論：要存 M × K × B × c² 個 double。假設 M = 50、K = 729、B = 400、c = 4，約 1.9 GB。所以要沿 M 分段，不能一次全展開。
  - 注意：TPPCM 400 × 10 的 Laplace 層是題目參數（log_a、b），不是每人一塊，θ 在求積層。所以它不是 C1 的例子，只拿來說明 ELGM 的成本量級。
- **和 sTiles 的關係**：見 §2.4。
- **預測 P-H2-B**：
  - 精度：torch 的批次 cut bayes 對 RTMB 的 cut bayes（同 seed、同 ψ 抽樣），β 的後驗平均與 SD 相對差 < 1e-6。kill：> 1e-4。
  - 速度：用 `test-l4-cut.R:41` 的多層 Rasch cut，人數放大到第二步單次 ELGM 在 RTMB 要 ≥ 60 秒。M = 50 時 torch 的 wall time ≤ RTMB 的 1/5。kill：> 1/2。
    - 這個數字我沒把握，理由是 T1a 時 torch 的 Laplace 比 TMB 慢（N200 測試是 34 秒對 5.5 秒）。
    - 所以 B 成不成，要看 T1b 能不能把每點成本壓到 TMB 的 2 倍以內（prep P-T1b-1）。
  - 依賴：T1b 加 T2a-2。

### 2.3 候選 C（研究組提）：SMI 的 η 路徑，當作測量與結構衝突的診斷

- **解決什麼、對誰**：
  - 問題：使用者在「完整 SEM」和「SAM」之間怎麼選。
  - Rosseel & Loh 2024 主張 SAM 對局部錯設較穩（摘要）。Cox & Kelcey 2025 發現兩者在不同情境各有勝負（摘要）。
  - 現在的做法是兩個都跑，比結果，但兩點之間發生什麼看不到。
  - SMI 提供 η ∈ [0, 1] 的連續路徑：η = 0 是 cut，η = 1 是完整貝氏（Carmona & Nicholls 2020，讀摘要）。
  - 對手：
    - Carmona & Nicholls 的 SMI 實作用 MCMC，每個 η 一條鏈。
    - Blimp 和 lavaan 都沒有 SMI。
- **為什麼 torch 和三層可行**：
  - η 是第四條批次軸。
  - 每個 η 下，第一步的 ψ 後驗要重算，因為模組 2 的概似以 η 加權。
  - 推論：每個 η 是一次 ELGM，格點相同、權重不同，Laplace 層的眾數要重解。
  - 用暖啟動，相鄰 η 的眾數很近，牛頓步數應該很少。
  - jaba 現在的 `feedback = TRUE` 只比兩端，η 路徑是它的自然延伸。
- **待核對**：SMI 的精確定義（輔助參數 θ̃ 的角色）我只讀了摘要，沒讀全文。實作前要讀 PMLR 108:4226 的全文 §2–3。
- **預測 P-H2-C**：
  - 正確設定時（模擬，CFA 加一條迴歸，n = 300）：β 的後驗平均在 η 路徑上的變動 < 0.1 個後驗 SD。
  - 有一個測量錯設時（一個交叉負荷 0.3 沒放進模式）：變動 > 0.5 個後驗 SD，而且單調。
  - kill：錯設時變動 < 0.2 SD。那 η 路徑看不出衝突，C 沒有診斷價值。
  - 計算預測：11 個 η 點、暖啟動，總時間 ≤ 單次 ELGM 的 4 倍。kill：> 8 倍。

### 2.4 sTiles（協調者的補充問題）

**核對（已驗證）**

- Abdul Fattah, Ltaief, Rue & Keyes, arXiv 2501.02483（2025-01-05）。
  - Crossref 有 ISC High Performance 2025 的版本，doi:10.23919/isc.2025.11017730。
  - 摘要：GPU 加速的 tile 稀疏 Cholesky，針對箭頭結構。在 A100 上比 32 核 EPYC 快 5 倍。
- 同作者，arXiv 2504.19171（2025-04-27）：GPU 版 selected inversion。
- 同作者，arXiv 2609.29765（2026-09-24）：structure-adaptive tile Cholesky。
  - 摘要原文：「one sparsity pattern factorized thousands of times with different values, so the one-time analysis cost is amortized」，並說明這是為 INLA 設計。
- CRAN 上的 sTiles 2026.10.19（已下載原始碼讀過）：
  - R 套件本身是 MIT。
  - 但 NOTICE 寫明求解器 `libstiles` 是**另一個元件，不在套件裡，不受 MIT 涵蓋**，依 sTiles 專案自己的條款散布。要另外用 `sTiles_install_library()` 從 GitHub release 下載。
  - 協調者讀到的「研究與學術使用免費」應該就是指這個元件。
  - 匯出的函數：`sTiles_analyze`、`sTiles_factorize`、`sTiles_update`、`sTiles_logdet`、`sTiles_selinv`、`sTiles_selinv_diag`、`sTiles_selinv_elm`、`sTiles_selinv_row`、`sTiles_selinv_matrix`、`sTiles_solve`、`sTiles_ordering`。
  - 輸入是 Matrix 的稀疏矩陣。
  - **沒有任何導數函數。**
- 我沒有安裝 libstiles，也沒有實測。原因：它是授權不明的外部二進位檔，而且這台機器沒有 GPU。

**(1) 和候選 B 是不是同一個想法？**

- **計算層：是同一個想法**，而且 INLA 一直這樣做：超參數格點上，同一個稀疏樣式反覆分解，符號分析只做一次。
  - 所以 B 不能宣稱「把格點批次化」是新貢獻。這一點要誠實寫。
- 差別在四處：

| 面向 | sTiles / INLA | jaba.torch 的 B |
|---|---|---|
| 結構 | 一般稀疏 SPD，重點是箭頭與帶狀的 fill-in 與排程 | C1 是每人一塊、塊間無耦合。沒有 fill-in，不需要符號分析，批次稠密小 Cholesky 就夠（prep §1.3）。C2 是箭頭，用 Schur 消去人、留題目稠密塊 |
| 微分 | 只給數值：logdet、solve、selinv | torch 自動微分穿過 Cholesky，已驗證二階反傳可用（prep §1.3） |
| GPU | 論文有 GPU，CRAN 版用 CPU | torch 原生支援 GPU，但這台機器沒有 GPU，**現在無法驗證** |
| 統計層 | 線性代數引擎，不管模組 | 模組化（cut、SMI）是上一層的事，和線性代數引擎無關 |

- 結論：B 的新意只能在統計層，計算層是借來的。

**(2) C3 能不能用 sTiles 補 torch 沒有稀疏 Cholesky 的缺口？**

- 授權：
  - libstiles 不是開源授權，不能放進 jaba.torch 的 Imports。
  - 頂多放 Suggests，當作使用者自己安裝的可選後端。
- 微分：
  - 可以手寫 `autograd_function`：前向呼叫 `sTiles_logdet`，反向用 selected inverse。
  - 原理：d log det Q = tr(Q⁻¹ dQ)，而 dQ 只在 Q 的稀疏樣式上非零，所以只需要 Q⁻¹ 在樣式上的元素，這正是 selinv 給的。
  - 推論：一階梯度可行。
  - 二階（外層 Hessian 求 SE）不行，只能像現在一樣對梯度做中央差分。
  - 每次呼叫要在 torch 張量和 dgCMatrix 之間複製。
- R 介面：有，CRAN 套件吃 Matrix 物件，`sTiles_update()` 換值重分解。
- **需求有多大**：
  - audit_report 的 C3 只有三案（已驗證，讀 audit_report.md）：
    - 兩個心理計量案是 VerbAgg 的 glmer 式交叉寫法，都有現成的 C2 三層寫法（θ 求積、題目 Laplace，48 × 48 稠密塊）。
    - 第三案是 ARMA 長鏈，屬帶狀結構，不是心理計量。
  - 兩個心理計量 C3 的 fill-in 也小：AMD 排序後只比下三角多 3.5% 與 7.1%。
- **建議**：
  - 不依賴 sTiles。
  - 箭頭用 Schur 消去自己寫，在 torch 裡可微，沒有外部依賴。
  - sTiles 留給「非心理計量的大型空間或時間模式」，那不是 jaba.torch 的主場。

**(3) 招牌能不能定成「心理計量結構的批次區塊分解 + ELGM 格點批次 + 模組化」？**

- 三個部件各自都有前人：
  - 批次區塊分解：每個 EM 式 IRT 都逐人獨立算後驗。
  - 格點批次：INLA、sTiles。ELGM 本身見 Stringer, Brown & Stafford 2023 JCGS 32:84–98，doi:10.1080/10618600.2022.2099403，Crossref 核對。
  - 模組化：Plummer、Carmona & Nicholls、Liu & Goudie、Yu, Nott & Smith。
- **組合**，也就是「用確定性求積算潛在變項模式的 cut 或 SMI 後驗」，我沒找到前例（§1.5）。
- 建議把招牌的標題改成統計層的主張，不要把線性代數放在標題：
  - 「測量—結構模式的確定性模組化貝氏：cut 到完整貝氏的整條 SMI 路徑，不用巢狀 MCMC」。
  - 批次區塊分解和格點批次是讓它跑得動的工程，放在方法節，不放在標題。
- 這個招牌成立的前提有三個，都可以被推翻：
  1. P-T1b-1：T1b 的每點成本 ≤ TMB 的 2 倍。不成立的話 B 沒有速度優勢。
  2. P-H2-B 的精度對得上。
  3. P-H2-C 的 η 路徑看得出錯設。看不出來的話，招牌只剩「比較快的 cut」，分量不夠。

## 3. 任務 I：P-H1-1 的模擬（2026-12-07）

### 3.1 事前預測（跑之前寫，寫完不改）

**設計**

- 資料：n = 1000，x ~ N(0, 1)，y = 0.5x + e（e 的 SD 1）。200 次複製，種子 1..200。
- MAR on y：y 大於樣本中位數的人，每人以 0.4 的機率缺 x。y 小於中位數的人不缺。期望缺失率 20%。
- 條件：

| 代號 | 估計 | 資料 |
|---|---|---|
| F1 | 完整 ML（不 cut） | MAR on y |
| A1 | 共變項模式 cut：(mx, sx) 只由 x 的觀察值決定，第二步固定 | MAR on y |
| A0 | 同 A1 | MCAR，20% |
| B0 | SAM：三個指標 x1..x3 量 η，(ν, λ, σ) cut；y = 0.5η + e | 指標全部觀察 |
| B1 | 同 B0 | x1 缺失依賴 y，規則同上 |

- 有一件事要先查：jaba 的 cut 會拒絕「被 cut 的參數用在另一個未知量的分配裡」（`test-l4-cut.R:115–120` 的 `m_prior`）。
  - A1 裡缺的 x 是潛在的，mx、sx 正是它的分配參數，所以 jaba 可能直接拒絕 A1。
  - 如果拒絕，我就用 jaba 自己手做兩步：第一步 mx、sx 取 x 觀察值的 ML，第二步用 `fix()` 固定 mx、sx。這和 cut ML 的點估計是同一個估計式。
  - 同時記下「jaba 已經擋掉這個陷阱」。

**手算的期望值（跑之前算）**

- ρ = cor(x, y) = 0.5 / √1.25 = 0.447。E[x | y 在上半] = ρ × E[z | z > 0] = 0.447 × 0.798 = 0.357。
- 觀察到 x 的人裡，下半的權重 0.5、上半 0.3，所以 mean(x_obs) → (0.5 × (−0.357) + 0.3 × 0.357) / 0.8 = **−0.089**。
- var(x_obs) → 組內 0.8 + 0.2 × (1 − 2/π) = 0.873，組間 0.625 × 0.375 × 0.714² = 0.120，合計 0.992。所以 sx → 0.996，偏誤很小。
- 這表示 §1.4 原本寫的「mx 偏誤 > 0.1」是沒算就寫的。手算的極限值是 0.089，原預測**大概會被推翻**。下面的門檻改用手算值，但保留原句作紀錄。

**預測（P-H1-1 細分）**

| 編號 | 預測 | kill |
|---|---|---|
| a | A1 的 mx 偏誤 = −0.089 ± 0.01 | 偏誤絕對值 < 0.03（原 kill，陷阱不值得寫） |
| b | A1 的 b1 偏誤絕對值 ≥ 0.02，方向我沒有把握 | b1 偏誤絕對值 < 0.01：陷阱只污染沒人看的共變項參數，文件只需註腳 |
| c | F1、A0、B0 的 b1（或 β）偏誤絕對值 < 0.01（MCSE 約 0.002 到 0.003） | 任一 ≥ 0.02 |
| d | B1：x1 的截距 ν1 有偏誤（絕對值 > 0.03），β 偏誤 ≥ 0.01。這是對我自己 §1.4「SAM 沒問題」的反面測試：陷阱的條件應該是「被 cut 的模組有缺失，而且缺失依賴模組外的變項」，不是「共變項或測量」 | ν1 偏誤絕對值 < 0.01（SAM 在這種缺失下也安全，§1.4 的說法反而對） |

### 3.2 結果（已驗證，`taskI/`，jaba a5f2cd6 的 RTMB 版，核 6、7 只算數值）

**I-1：TPPCM 的 ELGM 參考值走哪個引擎。**
- auto 和強制 louis 都是 louis（`taskI/engine_check.R`、`.log`）。
- 方法：對 `louis_dispatch` 加 trace，兩種設定都呼叫 2 次、都回傳 louis 物件。`freeze_adaptive()` 與 `jaba_elgm(k = 1)` 結果上的 `is_louis()` 都是 TRUE。
- 所以 prep_T1b_T2a.md §2.2 的 TPPCM 參考值（log p(y) −4844.580964330649）是 louis 的值，工程組的 T2a-1 可以直接對。
- k = 1 時兩種設定差 6.3e-8，729 點時逐位相同。差異的來源沒有追。

**I-2 前置：jaba 會不會擋掉共變項模式的 cut？不會。**
- BUGS 碼寫 `x[i] ~ dnorm(cut(mx), sd = cut(sx))`，x 有 NA，加 `latent = list(laplace = "x")`，jaba 照樣估（`taskI/cut_try2.R`）。
- 結果和手做兩步相同到 1e-7：第一步取 x 觀察值的 ML，第二步固定 mx、sx。所以使用者確實會掉進這個情境。
- 順帶找到一個小錯（已驗證）：ψ 沒有先驗宣告時（BUGS 碼裡沒寫 `mx ~ dnorm(...)`），`cut_modules()` 在 `if (any(is_latent_marked[psi]))` 拿到 NA，報的是 R 內部錯誤「missing value where TRUE/FALSE needed」，看不出原因（`taskI/cut_try.R`）。應該改成明確的訊息，要求先宣告 ψ 的分配。

**I-2 主結果：200 次複製，n = 1000（`sim_summary.log`）**

| 條件 | 參數 | 偏誤 | MCSE | 經驗 SD |
|---|---|---|---|---|
| F1 完整 ML，MAR on y | b1 | +0.0018 | 0.0026 | 0.036 |
| | mx | −0.0011 | 0.0025 | 0.035 |
| A1 共變項 cut，MAR on y | b1 | **−0.0094** | 0.0026 | 0.036 |
| | b0 | +0.0122 | 0.0023 | 0.033 |
| | mx | **−0.0913** | 0.0025 | 0.035 |
| | sx | −0.0050 | 0.0020 | 0.028 |
| A0 共變項 cut，MCAR | b1 | +0.0025 | 0.0026 | 0.036 |
| | mx | −0.0008 | 0.0025 | 0.035 |
| B0 SAM，指標完整 | b1 | +0.0004 | 0.0027 | 0.038 |
| | ν1 | +0.0016 | 0.0022 | 0.032 |
| B1 SAM，x1 依 y 缺 | b1 | −0.0016 | 0.0027 | 0.038 |
| | ν1 | **−0.0212** | 0.0024 | 0.033 |
| | λ1 | −0.0035 | 0.0025 | 0.036 |
| B1F 完整 SEM，x1 依 y 缺 | b1 | +0.0011 | 0.0027 | 0.038 |
| | ν1 | +0.0004 | 0.0023 | 0.033 |

**補充：A1 與 F1 在 n = 5000，100 次複製（`sim_n5000.log`）**
- A1：b1 偏誤 −0.0121（MCSE 0.0017），等於 0.70 個經驗 SD。mx 偏誤 −0.0870。
- F1：b1 偏誤 −0.0010，等於 0.06 個 SD。
- 偏誤不隨 n 縮小，SE 卻縮小。所以 n = 1000 時 b1 偏誤只有 0.26 SD，n = 5000 時已經 0.70 SD。推論：大樣本下信賴區間的涵蓋率會明顯低於名目值。

### 3.3 對照事前預測

| 編號 | 預測 | 結果 | 判定 |
|---|---|---|---|
| a | A1 的 mx 偏誤 −0.089 ± 0.01 | −0.0913（n = 5000：−0.0870） | **成立**。§1.4 原句「> 0.1」沒算就寫，被推翻 |
| b | A1 的 b1 偏誤絕對值 ≥ 0.02 | −0.0094（n = 5000：−0.0121） | **預測被推翻**。n = 1000 時偏誤 < 0.01，照字面也觸發了 kill。但這個偏誤是真的（3.7 MCSE；n = 5000 時 7 MCSE），而且不隨 n 縮小。所以 kill 的理由「陷阱只污染共變項參數」只對了一半 |
| c | F1、A0、B0 偏誤 < 0.01 | 最大的是 F1 b0 的 0.0035 | **成立** |
| d | B1：ν1 偏誤絕對值 > 0.03，β 偏誤 ≥ 0.01 | ν1 −0.0212，β −0.0016 | **大致被推翻**。ν1 確實有偏誤，沒觸發 kill（> 0.01），但比預測小；β 沒有偏誤。§1.4「SAM 沒問題」對 β 而言成立，只是理由和我寫的不同 |

### 3.4 解讀

- 陷阱的條件，比 §1.4 寫的更精確（推論，由 A1 與 B1 的對比得到）：**被 cut 的模組有缺失，缺失依賴模組外的變項，而且模組內沒有其他變項能補回那份資訊。**
  - A1 的共變項模組只有 x 自己，缺失由 y 決定，模組內沒有替代資訊，所以 mx 吃下全部偏誤（−0.091，和手算 −0.089 相符）。
  - B1 的測量模組裡，x2、x3 完整，而且和 η 相關。缺 x1 的人，η 仍由 x2、x3 決定。所以 ν1 的偏誤只剩手算上限的約三成：上限是 λ1 × (−0.089) = −0.071，實際 −0.021。β 幾乎不受影響。
- 對「模組化 + factored regression」當賣點的意義：
  - 顧慮成立，但量不大：n = 1000 時，結構參數偏誤約 1/4 SE。
  - 危險在大樣本：偏誤不縮，SE 縮，n = 5000 時已到 0.7 SE。
  - SAM 在常見設定（多指標、指標完整或缺失可由其他指標補回）下沒事。
- 建議（給文件與預設值）：
  1. `cut()` 的模組 1 裡若有缺失資料，jaba 給一個 message：「模組 1 有缺失；若缺失可能依賴模組外的變項，cut 的估計會有偏誤，完整模式沒有」。用 message 就好，不必擋，因為 MCAR（A0）時沒有偏誤。
  2. 文件舉 A1 這個例子，並附上「偏誤不隨 n 縮小」的數字。
  3. 共變項模式通常不需要 cut。它是為了讓缺失 x 被積分掉才寫的，切掉回饋沒有穩健性上的好處。可以在文件裡直接建議「共變項模式不要加 cut()」。
  4. 修掉 ψ 沒有先驗宣告時的 NA 錯誤訊息。

## 4. 這一輪沒做、留給下一輪的

- 用引用追蹤確認「factored regression + cut」真的沒有前例（§1.5）。
- 讀 Carmona & Nicholls 2020 全文，寫下 SMI 的精確定義與 jaba 語法的對應（§2.3）。
- ~~P-H1-1 的模擬~~：任務 I 已做，見 §3。
- ~~TPPCM 的 ELGM 參考值走哪個引擎~~：任務 I 已確認是 louis，見 §3.2。twopl3000 已停掉。
- k = 1 時 auto 與強制 louis 差 6.3e-8 的來源。


