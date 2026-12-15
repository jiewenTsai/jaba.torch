# auto-decoder 入門與對照（給 jaba.torch 的「embedding-decoding」定位）

2026-12-15，科學組。書目都用 OpenAlex 或 Crossref 核對過（DOI 或 arXiv 編號見第 6 節）。
有些內容我只核對了書目和摘要，沒有逐頁讀內文，這些地方標「內文憑記憶」。

## 1. 一句話
- **auto-encoder**：每筆資料 x 先過一個 encoder 網路得到碼 z = e(x)，再用 decoder 還原 x。訓練時 encoder 和 decoder 一起學。
- **auto-decoder**：沒有 encoder。每一筆資料（每個單位）各有一列碼 z_i，存在一張表裡，用 ID 查出來。訓練時把碼表當成參數，和 decoder 一起最佳化。目標是重建誤差加上碼的先驗懲罰，例如 ‖z_i‖²/σ²，等於 z_i ~ N(0, σ²) 下的 MAP。

## 2. 和 auto-encoder 的差別（淺白版）

| | auto-encoder | auto-decoder |
|---|---|---|
| 碼從哪來 | encoder 一次前向就算出來 | 對每個單位各自最佳化（梯度下降） |
| 攤銷（amortization） | 有：一個 encoder 服務所有單位，等於學一個「從資料猜碼」的函數 | 沒有：每個單位的碼各自算 |
| 新樣本（推論時） | 丟進 encoder 就好，很快 | 固定 decoder，對新樣本的碼再做一次最佳化，比較慢但精確 |
| 誤差來源 | 攤銷落差：encoder 給的碼不等於這筆資料的最佳碼（Cremer 等 2018 稱 amortization gap） | 沒有攤銷落差，只有最佳化本身的誤差 |
| 資料有缺漏 | encoder 要另外處理缺值 | 概似只加總觀測到的部分，缺值自然處理（VAD 的主打） |

**攤銷落差**：在變分推論裡，推論誤差可以拆成兩項。一項是「近似分布族本身不夠好」；另一項是「encoder 沒有為每筆資料找到該族裡最好的那一個」。後者就是攤銷落差，auto-decoder 沒有這一項。

## 3. 代表文獻與脈絡（每篇一句：做了什麼；和我們的關係）

### 源頭：矩陣分解、非攤銷推論
- **Mnih & Salakhutdinov (2007), Probabilistic Matrix Factorization, NIPS**
  - 做了什麼：使用者與物品各一列高斯先驗的潛在向量，評分 ≈ 內積，用 MAP 估。
  - 關係：結構上就是「人碼 × 題碼」的 auto-decoder。我們的 θ、b 對應它的使用者向量與物品向量。
- **Salakhutdinov & Mnih (2008), Bayesian PMF using MCMC, ICML**（doi:10.1145/1390156.1390267）
  - 做了什麼：把碼的先驗超參數也給先驗，用 Gibbs 把碼與超參數一起抽，不調正則化參數。
  - 關係：最接近我們的「碼有不確定性、先驗尺度由資料決定」。差別是它全用 MCMC，我們用求積、Laplace 加 ELGM。
- **Hoffman, Blei, Wang & Paisley, Stochastic Variational Inference**
  - 版本：OpenAlex 對到的是 arXiv:1206.7051（2012）。JMLR 2013 的期刊版未核對。
  - 做了什麼：每個單位一組局部變分參數（非攤銷），對全域參數做隨機梯度。
  - 關係：非攤銷的變分版 auto-decoder。
- **Gershman & Goodman (2014), Amortized Inference in Probabilistic Reasoning, CogSci**
  - 做了什麼：提出並命名「攤銷推論」：把重複的推論學成一個可重用的映射。
  - 關係：我們 12-15 決定「不攤銷」時，要對照的就是這個概念。

### 攤銷的代價與折衷
- **Kingma & Welling, Auto-Encoding Variational Bayes**（arXiv:1312.6114）與 **Rezende, Mohamed & Wierstra (2014), ICML**（arXiv:1401.4082）
  - 做了什麼：VAE，攤銷變分推論的標準做法。
  - 關係：auto-encoder 這一側的代表。
- **Cremer, Li & Duvenaud (2018), Inference Suboptimality in VAEs, ICML**（arXiv:1801.03558）
  - 做了什麼：把 VAE 的推論誤差拆成「近似族的落差」與「攤銷落差」，指出後者常常不小。
  - 關係：支持「不攤銷」的理由。
- **Krishnan, Liang & Hoffman (2018), AISTATS**（arXiv:1710.06085）
  - 做了什麼：在稀疏高維資料上，先用 encoder 初始化，再對每筆資料做幾步最佳化。
  - 關係：屬於「先攤銷、再逐筆修」一類，和我們的稀疏作答矩陣相關（關係是我的推論）。
- **Kim 等 (2018), Semi-Amortized VAE, ICML**（arXiv:1802.02550）
  - 做了什麼：encoder 給起點，再做幾步 SVI 修正，梯度穿過這些步驟。
  - 關係：介於兩者之間。如果以後要做「快速初步計分」，這是可以參考的折衷。
- **Marino, Yue & Mandt (2018), Iterative Amortized Inference, ICML**（arXiv:1807.09356）
  - 做了什麼：把「推論時的最佳化步驟」本身學成一個網路。

### auto-decoder 這個名字
- **Bojanowski, Joulin, Lopez-Paz & Szlam, GLO（Optimizing the Latent Space of Generative Networks）**
  - 書目：ICML 2018（PMLR v80），arXiv:1707.05776，已核對。
  - 做了什麼：拿掉 GAN 的判別器，也不用 encoder，直接對每張訓練影像的碼和生成器一起最佳化。內文憑記憶：碼被限制在單位球上。
  - 關係：「每單位一列碼、用最佳化學」的代表作。
- **Park, Florence, Straub, Newcombe & Lovegrove (2019), DeepSDF, CVPR**（doi:10.1109/cvpr.2019.00025）
  - 做了什麼：以 auto-decoder 學一類 3D 形狀的連續 SDF。
  - 內文憑記憶：碼有零平均高斯先驗，訓練是 MAP；新形狀的碼由固定 decoder、只最佳化碼求得，可以從部分觀測補完。
  - 關係：「新受試者計分」與它的「推論時最佳化碼」是同一件事。
- **Zadeh, Lim, Liang & Morency (2019), Variational Auto-Decoder**（arXiv:1903.00840，預印本）
  - 做了什麼：把 auto-decoder 機率化，碼有後驗；用變分貝氏與 MCMC，主打缺漏資料。
  - 關係：「碼要有不確定性，不只點估計」的 ML 先例。
- **之後的延伸**：Meta-Auto-Decoder（NeurIPS 2022，用於參數化 PDE）、Auto-decoding Graphs（arXiv:2006.02879）等，把 auto-decoder 套到其他領域。和我們只有概念上的關係。
- 「先學 decoder、之後才補一個 encoder」的專門文獻，我沒有找到可以核對的代表作，不列。

## 4. 對照表

| 欄位 | auto-encoder（VAE） | auto-decoder（DeepSDF／GLO） | Bayesian PMF | jaba.torch θ 層（人） | jaba.torch ψ 層（場次、題目、評分者） | jaba.torch φ 層 |
|---|---|---|---|---|---|---|
| 碼怎麼得到 | encoder | 每單位最佳化（MAP） | MCMC 抽樣 | 求積積掉（自適應 GH） | Laplace 積掉 | 邊際概似最佳化或 ELGM 格點積分 |
| 碼的不確定性 | 有（encoder 給平均與變異） | 沒有（點估計）；VAD 才有 | 有（完整後驗） | 有（後驗以求積節點表示；EAP、PSD） | 有（條件眾數加 Hessian；ELGM 再混合） | 有（ELGM）或沒有（ML、MAP） |
| 先驗強度怎麼定 | 通常固定 N(0, I) | 調參或交叉驗證（σ 是超參數） | 給先驗後抽樣 | 先驗的尺度與相關是 φ，由邊際概似估 | 同左（例如 sd_t） | —（φ 自己的先驗） |
| decoder 形式 | 神經網路 | 神經網路 | 內積（雙線性） | 心理計量模式（2PL、GRM、因素結構），參數可解釋 | 同左 | — |
| 新單位的碼 | 過 encoder | 固定 decoder，最佳化新碼 | 固定其餘，抽新碼 | 固定 φ、ψ，對新人做求積（EAP 計分） | 固定 φ，對新場次或新題做 Laplace | — |
| 攤銷 | 有 | 沒有 | 沒有 | 沒有 | 沒有 | — |

## 5. 對我們的啟發與風險

1. **新受試者計分就是 auto-decoder 的推論**。
   - 固定已估的 decoder（題目參數）與 φ，對新人的碼做計算，這就是心理計量的「計分」。
   - 我們比 DeepSDF 多一步：對碼做積分（EAP 與後驗 SD），不只取眾數。
   - 論文可以說：auto-decoder 的「推論時最佳化」在 IRT 裡早就有，叫 MAP／EAP 計分（這是我的推論，未找到明說的文獻）。
2. **把碼積分掉、用邊際概似估先驗尺度**。
   - ML 的 auto-decoder 多半是聯合 MAP（GLO、DeepSDF），在統計上等於聯合最大概似（JML）加 L2 懲罰。
   - 心理計量早就知道 JML 在人數多、題數少時不一致。邊際概似把碼積掉，才能一致地估先驗尺度。
   - Bayesian PMF 與 VAD 是 ML 這邊「碼有後驗」的先例。用邊際概似估碼的先驗尺度，ML 文獻裡我沒找到明確的代表作（這點未驗證，可能只是沒搜到）。
3. **風險：用語誤會**。
   - 心理計量裡 "embedding IRT in SEM"（Lu, Thomas & Zumbo 2005）的 embedding 意思是「嵌入另一個模型」，不是向量表示，要避開。
   - 「decoder」容易被讀成神經網路。要強調我們的 decoder 是可解釋的測量模式。
4. **風險：攤銷的好處我們放棄了**。
   - 大量新受試者即時計分時，每人一次求積還是很便宜（2 維 10 點只有 100 個節點）。所以放棄攤銷在我們的規模下代價小。這是推論，沒有量。
5. **ELGM 的發現（同日實驗）和這個框架一致**：碼的先驗尺度（sd_t）和「沒有先驗尺度的碼」（gam、b）分到不同層，結果比較準。可以寫成：哪些量是碼（要積分）、哪些是超參數（外層），由模型結構決定。

**論文定位一句話（草稿）**：jaba.torch 把 IRT、交叉隨機效果寫成一個「機率 auto-decoder」：每個單位一列碼，用 ID 查表並給先驗；decoder 是可解釋的測量模式；碼不是點估計，而是依層積分（人用求積、場次用 Laplace），碼的先驗尺度用邊際概似或 ELGM 估。這等於 Bayesian PMF 的確定性近似版，也沒有攤銷落差。

## 6. 心理計量或統計文獻中已經把 IRT 講成 embedding 或 auto-decoder 的

找到的（書目已核對）：
- **Bergner, Halpin & Vie (2022), Multidimensional IRT in the Style of Collaborative Filtering, Psychometrika**（doi:10.1007/s11336-021-09788-9）
  - 把 MIRT 寫成協同過濾的潛在因素模型，用懲罰 JML 加交叉驗證。
  - 這是最接近「IRT = 矩陣分解型 auto-decoder」的心理計量文獻。差別：它用 JML 與交叉驗證定先驗強度，我們用邊際概似。
- **Molenaar & Jeon (2026), Regularized JML of Latent Space Item Response Models, Psychometrika**（doi:10.1017/psy.2025.10068）
  - 人與題目嵌入同一個低維空間，用正則化 JML 估。
- **Sharpnack & Lo (2026), Learning Item Embeddings and Hyperparameters for IRT Calibration via Monte Carlo EM**（arXiv:2607.06905，預印本）
  - 題目嵌入加超參數，用 Monte Carlo EM 學。依摘要，主題是 CAT 的新題校準。內文未讀。
  - 和我們「碼的先驗尺度用邊際概似」最接近，值得細讀。
- **Wu, Davis, Domingue, Piech & Goodman (2020), Variational IRT**（arXiv:2002.00276，預印本）
  - 用攤銷變分推論（VAE 式 encoder）做 IRT。這是 auto-encoder 這一側的 IRT 代表。
- **Urban & Bauer (2021), Psychometrika**（doi:10.1007/s11336-021-09748-3）與 **Curi 等 (2019), IJCNN**（doi:10.1109/ijcnn.2019.8852333）
  - 都是用 VAE 或攤銷推論做項目因素分析。
- 另有 LLM 評測用的 IRT 嵌入，例如 JE-IRT（TMLR 2026，doi:10.48550/arxiv.2509.22888）。

沒找到的：明確使用「auto-decoder」一詞來描述 IRT 或隨機效果模型的文獻（OpenAlex 標題與關鍵字搜尋都沒有）。

## 7. 核對紀錄

| 書目 | 核對來源 | 識別碼 |
|---|---|---|
| DeepSDF | Crossref ＋ OpenAlex | 10.1109/cvpr.2019.00025 |
| GLO | OpenAlex（ICML 2018） | arXiv:1707.05776 |
| PMF | OpenAlex（NIPS 2007） | 無 DOI |
| Bayesian PMF | Crossref | 10.1145/1390156.1390267 |
| Hinton & Salakhutdinov 2006（本文未用） | Crossref | 10.1126/science.1127647 |
| SVI | OpenAlex | arXiv:1206.7051 |
| Gershman & Goodman | OpenAlex（CogSci 2014） | — |
| VAE | OpenAlex | arXiv:1312.6114 |
| Rezende 等 | OpenAlex | arXiv:1401.4082 |
| Cremer 等 | OpenAlex | arXiv:1801.03558 |
| Krishnan 等 | OpenAlex | arXiv:1710.06085 |
| SA-VAE | OpenAlex | arXiv:1802.02550 |
| Iterative amortized inference | OpenAlex | arXiv:1807.09356 |
| VAD | OpenAlex | arXiv:1903.00840 |
| Variational IRT | OpenAlex | arXiv:2002.00276 |
| Bergner 等 | Crossref ＋ OpenAlex | 10.1007/s11336-021-09788-9 |
| Urban & Bauer | Crossref | 10.1007/s11336-021-09748-3 |
| Curi 等 | Crossref | 10.1109/ijcnn.2019.8852333 |
| Molenaar & Jeon | OpenAlex | 10.1017/psy.2025.10068 |
| Sharpnack & Lo | OpenAlex | arXiv:2607.06905 |
| Meta-Auto-Decoder | OpenAlex | 10.52202/068431-1702 |
| Auto-decoding Graphs | OpenAlex | arXiv:2006.02879 |

PubMed 沒有查（ML 文獻，依指示改用 OpenAlex）。
