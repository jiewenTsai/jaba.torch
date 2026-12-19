# jaba.torch 估計框架 SEAD：盤點、評估與理論（草稿，2026-12-17）

這份是 Claude 依 lab-log（到 TE164、TD168）整理的草稿，還沒經使用者確認。標「已驗證」的有實驗編號；標「推論」或「憑記憶」的還沒查證。

## 0. 目標與門檻（使用者，2026-12-17，TD167、TD168）

- jaba.torch 以 torch 和 MADL（Chaudhury《Math and Architectures of Deep Learning》）當計算後端和理論依據。
- 找出一種簡單可行、適配 torch 與 MADL 特性的估計框架，能估計 jaba golden 的心理計量模式。
  - golden 共 436 案，心理計量 203 案（jaba-golden/golden/registry.csv）。
  - 203 案的潛在層：laplace 88、quad 70、laplace + quad 24、marg 18、quad + marg 1、無 1。
- 效能與記憶體不能輸給 Stan 的 NUTS，否則不做。
- PyTorch 的零件可以參考；需要的話在 lumos 重建 R 版。
- 主線是頻率 MML 加 SE，θ、ψ 給經驗貝氏後驗；要保留貝氏近似的成分（TD150、TD151）。

## 1. 收斂後的框架（2026-12-17，TD180，草稿待使用者確認）

### 1.0 名稱：SEAD（使用者定案，2026-12-17，TD190）

**SEAD：Solved-Embedding Auto-Decoder**，念「seed」。副標：*SEAD: Solved-Embedding Auto-Decoding for marginal maximum likelihood*。目標是 IWAE 下界，K → ∞ 時就是 MML。

- 統計上的另一個說法：以 Laplace 近似為提議分配的重要性抽樣（Pinheiro & Bates 1995）。主說法用 IWAE bound，兩者並陳（TD186）。
- **引言第一段就要講清楚（TD197 第 12 點）**：SEAD 的 decoder 是參數很少的心理計量模式（例如 2PL 的 a、b），embedding 是每人的 (θ̂_i, H_i⁻¹)，裡面沒有神經網路。用 auto-decoder 這個詞是因為「每筆資料的碼由解出來而非 encoder 給出」這個結構，和 DeepSDF 相同。
- 不用 VAD 這個名稱。VAD（Zadeh 等 2019，arXiv 1903.00840）有優先權，而且它是學出來的碼加 ELBO，和 SEAD 不同。引言要引 VAD 和 DeepSDF（Park 等 2019，CVPR）說明關係。
- 撞名查核（2026-12-17，OpenAlex 與網路搜尋）：在潛變項、auto-decoder、邊際概似這個領域找不到同名方法。同名的有 SeaD（text-to-SQL，NAACL Findings 2022）、SEAD（黑箱強化學習對抗偵測，IEEE DSC 2024）、SEAD-Net（影像分割）。軍事上 SEAD 是「壓制敵方防空」的通用縮寫。結論：在本領域可以用；論文首次出現時要寫全名。

### 1.1 一句話定義

**解出來的 embedding（Newton）＋ 節點規則 ＋ logsumexp，三層共用。**

每一層都做同一件事：

$$\log \hat p = \operatorname{logsumexp}_k\big[\log p(y, u_k) - \log q(u_k) + \log w_k\big],\qquad u_k = \hat u + L\,\varepsilon_k$$

- û、L：解出來的 embedding。Newton 在給定上一層參數時解出眾數，L 來自 Hessian 的 Cholesky。
- (ε_k, w_k)：節點規則。只換這張表，程式不變。
- 1 點規則（ε = 0、w = 1，再加 ½ log det 項）就是 Laplace。

### 1.2 預設組合（每層一個規則）

| 層 | embedding 怎麼解 | 預設規則 | 什麼時候換 |
|---|---|---|---|
| θ（每單位，彼此獨立） | 每人批次 Newton，d × d Cholesky | d ≤ 4：乘積 GH 7 點（AGHQ）；d ≥ 5：RQMC，單一 t6 提議（尺度 1.0，不放大），K ≥ 256，Owen Sobol 基底加每人 digital shift（XOR）、對稱；同時報告 R 組重複打亂的自估誤差、k̂、K × 偏誤（TE169、TE170、TL35） | 離散 θ：列舉（規則 = 全部類別，w = 先驗機率）|
| ψ（交叉表，耦合） | ψ 整張一起 Newton（稠密或稀疏 Hessian） | 1 點（Laplace） | 可選：Laplace 中心的 IS 修正（laplace_is）|
| φ（外層） | BFGS／nlminb 解眾數，Hessian 由 AD | 1 點：MML（或弱先驗 MAP）＋ XPD SE | 傳給 θ、ψ 的後驗：sigma 點規則（2d + 1 點，Kass–Steffey）。貝氏選項（不在主線，全貝氏交給 jaba，TD182、TD190）：φ ≤ 約 15 維用稀疏 GH（ELGM）；更高用 VEB 學到的 q ＋ RQMC 點 ＋ PSIS |

梯度（2026-12-17 核對原始碼後更正，TD197）：
- ψ 層：IFT 精確梯度，含 ½ log det H 的三階項（R/torch_laplace_prog.R）。
- θ 層：不是一步帶圖 Newton，而是**凍結中心**。一次最佳化過程中 û、L 固定（R/torch_quad.R 全部 detach），fn 是 φ 的確定性平滑函數，gr 是它的精確梯度；過程之間 refresh_centers 更新中心直到位移夠小。φ̂ 因此是凍結目標在固定點的最大值，和中心隨 φ 移動的目標相差 ∂f/∂(û, L)·d(û, L)/dφ，積分精確時為 0，所以與求積誤差同階。SE 同理。這和 GLMMadaptive、mirt 這類在外圈更新中心的做法同類。

輸出：φ̂ 與 SE（頻率 MML）；θ、ψ 的經驗貝氏後驗（平均、SD，已含 φ 的不確定性）；計分另用 K ≥ 256。

K 是主要調整旋鈕。它對應 NumPyro 的 `RenyiELBO(alpha = 0, num_particles = K)`，差別是 SEAD 的點固定，所以外層可以用 BFGS。建議估計和計分用不同的 K，預設依 N 自動選，準則是 K ≫ √N（命題 7）。介面已定（使用者授權，TD191）：沿用既有 `points`，預設自動選，計分函數自己的 `points` 當計分用的 K；規則見 design.md §5.1。尚未實作。

golden φ 維度（jaba-golden registry 的 n_par，psych 204 案，TL36）：中位數 8，≤ 15 維 167 案（83%）；bayes 的 43 案全部 ≤ 15 維。所以 φ > 15 維的 VEB + PSIS 路線目前沒有 golden 案例需要。

### 1.3 理論對應（每個元件對到一個既有結果）

書目都已用 OpenAlex 核對存在（TL32、TL33、TL34），但多數只讀摘要或憑記憶理解內容，標在「依據狀態」。

| 元件 | 對應的理論 | 文獻 | 依據狀態 | 本專案證據 |
|---|---|---|---|---|
| 目標 = 邊際概似 | MML；EM 只是最佳化方法之一 | Bock & Aitkin (1981) | 經典 | TE156 對外部軟體 |
| θ 層 GH 規則 | adaptive GH quadrature；1 點時等於 Laplace | Liu & Pierce (1994)；Pinheiro & Bates (1995) | 憑記憶，未讀原文 | TE148：1 到 2 維全過 |
| θ 層 RQMC 規則 | 每人 IS：p_i 不偏，log 偏誤 O(1/K)；期望在 log 裡，是條件 SAA | Hu, Chen & He (2020)；Owen (1997) 打亂網的變異 | 摘要層級 | TE152：87/87；TE155：K 256 14/14 |
| 防禦 t 混合 | 權重有上界，變異有限 | Hesterberg (1995) | 憑記憶 | TE150：純常態 K 256 爆掉 |
| 每人隨機平移 | 誤差跨人獨立，加總時抵銷（RQMC 的獨立重複） | Owen (1997) | 推論 | TE152 消融：60/87 → 87/87 |
| ψ 層 1 點 | Laplace；誤差 O(1/n)，n 是每個 ψ 水準的觀測數；TMB 的作法 | Tierney & Kadane (1986)；Skaug & Fournier (2006)；Kristensen 等 (2016) | 經典 | TE157：ψ 全過 |
| 一步帶圖 Newton | 隱函數定理 | Kristensen 等 (2016) 同理 | 推導 | TE149、TE152 |
| φ 層 1 點 + SE | MLE 一致與漸近常態；資訊恆等式（score 外積 = Fisher 資訊） | 經典 | 經典 | TE152：SE 比 0.98 到 1.10 |
| θ、ψ 的經驗貝氏後驗 | 參數 EB；Kass–Steffey 修正 = 全變異公式 | Morris (1983)；Kass & Steffey (1989) | 經典 | TE161、TE162 |
| sigma 點規則 | 每個特徵方向 3 點 GH（unscented），對二次函數準確 | Julier & Uhlmann (2004) | 推導 | TE161：六模式全過 |
| φ 稀疏 GH（貝氏選項） | ELGM：內層 Laplace、外層 AGHQ | Stringer, Brown & Stafford (2023) | 摘要層級 | TE148：176/178 |
| φ 的 VEB + PSIS（貝氏選項） | 固定點 ELBO = SAA（DADVI）；PSIS 與 k̂ 診斷 | Giordano, Ingram & Broderick (2024)；Vehtari 等 (2024) | 摘要層級 | TE158：63/65；TE159 |

### 1.4 已知限制（這個組合目前還不能保證的事）

1. c 型 ψ 涵蓋率 0.903（sigma 點，TE161），φ 偏態時常態 φ 不夠；flow + PSIS 在 6 份資料 0.949（TE164，未定論）。
2. 時間：GRM 33.8 s 對 NUTS 23 s，輸（§4.1）。
3. 記憶體對 Stan 沒量。
4. 大 N：條件 SAA 的 log 偏誤要 K/√N 夠大，N 1 萬以上沒測。
5. 非凹每人後驗（3PL、SHASH、設限）的 Newton 要阻尼，沒掃。
6. IRT 類別資料的 θ 後驗常偏，SAS 提議（TD174）可能讓 K 降 4 倍，沒測。

### 1.5 定位：SEAD 和既有方法的關係（TD190）

- **encoder 的位置**：內層 Newton 佔 IWAE 的 encoder 位置，但它是隱式層，沒有可學參數。產物 (θ̂_i, H_i⁻¹) 是「解出來、帶不確定性的 embedding」，也就是 MAP 計分加局部曲率。
- **統計原理**：就是 MML，必要時加 EB。演算法不是 EM，而是擬牛頓加 IFT 梯度。兩者收斂到同一個固定點（Fisher 恆等式：邊際 score = 後驗下完整資料 score 的期望）。引言要主動說：貢獻在計算架構，不在統計原理。
- **θ 層現況與目標（TD197、TD198）**：現行 θ 層是「凍結中心的固定點疊代」（交替式，同 GLMMadaptive、mirt 在外圈更新中心），不是隱式層。改成一步帶圖 Newton 後（A 類改動，進行中），θ 層才和 ψ 層一樣是隱式層。論文在實作定案前，θ 層一律寫成「凍結中心的固定點疊代」；定案後才寫「隱式層」。
- **一步帶圖的 Newton**：實作不必手推 IFT，但正確性靠 IFT 證明，而且只保證一階導數精確（Hessian 另由 AD 對完整目標算）。文獻：Bolte、Pauwels 與 Vaiter 2023，One-step differentiation of iterative algorithms（arXiv 2305.13768）；Fung 等 2022，JFB（AAAI，doi 10.1609/aaai.v36i6.20619）。書目以 OpenAlex 核實；「一步 Newton 對 Newton 型迭代給出精確一階導數」是依 Bolte 等的摘要，全文定理編號未核。
- **VAD 與 DeepSDF**：auto-decoder 的碼是學出來的參數（DeepSDF 為點估計，VAD 加 ELBO）。SEAD 的碼由 Newton 解出，目標是 IWAE。TE153 實測：學出來的碼慢 34 倍且較不準。
- **semi-amortized 與 iterative amortized**：Kim、Wiseman、Miller、Sontag 與 Rush 2018（ICML，arXiv 1802.02550）用 encoder 起點再做幾步 SVI；Marino、Yue 與 Mandt 2018（ICML，arXiv 1807.09356）用學出來的更新網路迭代。SEAD 是極端情形：不學 encoder，直接解到眾數。書目以 OpenAlex 核實。
- **最接近的同行（新穎性比對一定要放，TD197 第 11 點）**：
  - GLMMadaptive（Rizopoulos）：每人以眾數為中心的 AGHQ，和 SEAD 的 θ 層 GH 規則同一件事；但只能單一分組，不能做交叉的 ψ 層（a、b、c 型）。
  - mirt 的 QMCEM：文件確認有 `method = "QMCEM"`（mirt 1.47），建議 3 維以上使用。點是否以每人眾數為中心、是否隨機化，未查原始碼。
  - TMB／RTMB：同語法下的 Laplace（θ、ψ 都 Laplace）加 sdreport；TE172 要放進對手。
- **和 TAM 的 QMC 不同**（TAM 4.3-25 原始碼已核對）：`tam_mml_create_nodes()` 在 `QMC = TRUE` 時用 `sfsmisc::QUnif`（Halton 類，`leap = 409`，不隨機化）產生一組點，經 `qnorm` 轉換；`tam_mml_update_stochastic_nodes()` 再用目前的先驗平均與共變異（`beta[1, ]`、`chol(variance)`）縮放。所以 TAM 是**所有人共用、以先驗為中心、確定性**的點。SEAD 是**每人以眾數為中心、各自加 digital shift 的 RQMC**，而且有重複打亂的自估誤差。TE151 已實測：共用點會造成系統偏誤。

### 1.5b GVA 的位置：學習版 embedding 的 SEAD（TD210，使用者同意 2026-12-18）

| | 解出來的（主線） | 學出來的（GVA） |
|---|---|---|
| 每人的 embedding | 眾數 u 與該處的 Hessian | 常態 q 的平均與共變異 |
| 由什麼決定 | 該人的聯合概似 | 該人的 ELBO（變分：在一族分布裡找 q） |
| φ 的目標 | 邊際概似 | ELBO |
| 積分規則 | `gh`、`is` | `gvaq`（每題投影成 1 維 9 點，先驗精確） |
| 用途 | 正式估計與 SE | 快速探索、高維起點 |

- q 不能用 MML 學：log p(y | φ) 和 q 無關，梯度是 0。φ 用 ELBO 是為了把 d 維積分拆成逐題 1 維，代價是 KL。
- 主線不改用學到的 q 當節點中心：權重變異差不多，GH 誤差略小但加點就能補（TE218）。
- 眾數版 ELBO（不學 q）不採用：偏離是 GVA 的 2.3 到 2.6 倍（TE214、TE217）。
- 不是 GVEM（Cho 等 2021）：GVEM 另加 local variational bound，偏離大得多（TE219，自寫程式）。論文寫「GVA，直接最大化 ELBO」。
- 目標只有邊際概似與 ELBO 兩個。重要性抽樣的 K 是精度設定，不是目標的滑桿（TE215）。

### 1.6 不在預設、留作選項或候補

- ELBO 目標（K = 1）：TD171 到 TD176。
- 學出來的 q（DReG）、encoder 攤銷：leads H1、H2；TE153 已證實在可解的情況下比 Newton 慢 34 倍且較不準。
- sinh-arcsinh flow：φ 偏態時的 q（TE163、TE164）。
- TMC-EM：最佳化方法選項。

## 1T. 主線理論（頻率 MML + EB；只用 φ̂ 與 Cov(φ̂)，TD182）

前提（使用者，2026-12-17）：主線只需要 φ̂ 與 Cov(φ̂)，不需要 φ 的完整後驗。全貝氏交給 jaba。

### 模式

y 分成 N 個單位 y_i。θ_i 每單位一個（彼此獨立），ψ 是交叉表（耦合），φ 是固定參數（題目參數、變異成分、相關）。

$$p(y\mid\phi)=\int \Big[\prod_{i=1}^N \int p(y_i\mid\theta_i,\psi,\phi)\,p(\theta_i\mid\phi)\,d\theta_i\Big]\,p(\psi\mid\phi)\,d\psi$$

### 命題 1（估計量）
φ̂ = argmax ℓ̂(φ)，ℓ̂ 是 log p(y | φ) 的確定性近似（下面命題 2、3）。若用弱先驗穩定：φ̂ = argmax ℓ̂(φ) + log π(φ)（懲罰 ML，EB 的「穩定參數」）。
- 根據：MML（Bock & Aitkin 1981）；懲罰項在 N → ∞ 時可忽略，估計量與 ML 漸近等價。

### 命題 2（θ 層：每單位積分）
給定 φ、ψ，每單位解 θ̂_i = argmax log p(y_i, θ_i)，L_i L_iᵀ = (−∇² log p)⁻¹，然後

$$\hat p_i=\sum_k w_k\,\frac{p(y_i,\hat\theta_i+L_i\varepsilon_k)}{q(\varepsilon_k)}\,|L_i|$$

- GH 規則（d ≤ 2）：AGHQ（Liu & Pierce 1994；Pinheiro & Bates 1995），平滑被積函數時誤差隨節點數快速下降；1 點即 Laplace。
- RQMC 規則（d ≥ 3）：p̂_i 對 p_i 不偏；log p̂_i 的偏誤約 −Var(w)/(2K p_i²) = O(1/K)；期望在 log 裡，屬條件 SAA（Hu, Chen & He 2020）。每人獨立平移，誤差跨人獨立。防禦 t 混合使權重有上界（Hesterberg 1995）。
- 離散 θ：列舉，精確。

### 命題 3（ψ 層：交叉表積分）
給定 φ，整張表解 ψ̂ = argmax，1 點規則（Laplace）：

$$\log p(y\mid\phi)\approx \ell_\theta(\hat\psi,\phi)+\log p(\hat\psi\mid\phi)-\tfrac12\log\det H_\psi+\tfrac{q}{2}\log 2\pi$$

- 根據：Tierney & Kadane (1986)；TMB（Skaug & Fournier 2006；Kristensen 等 2016）。相對誤差 O(1/n)，n 是每個 ψ 水準的觀測數（題目、評分者通常 n 是幾百人，所以小）。

### 命題 4（梯度）
在 θ̂、ψ̂ 處多做一步帶計算圖的 Newton：u₁ = û − H⁻¹ g。因為 g(û) = 0，du₁/dφ = −H⁻¹ ∂g/∂φ，正是隱函數定理。AD 對 ℓ̂ 求導就得到正確的 dℓ̂/dφ。節點固定，ℓ̂ 是 φ 的確定、平滑函數，可用 BFGS、nlminb。

### 命題 5（SE）
Cov(φ̂) 的三種估計，模式正確時漸近相同：
- 觀測資訊：[−∇² ℓ̂(φ̂)]⁻¹（AD 或有限差分）。
- XPD／OPG：[Σ_i s_i s_iᵀ]⁻¹，s_i 是單位 i 的 score；只在單位彼此獨立（沒有交叉 ψ）時可用。
- sandwich：H⁻¹ (Σ s_i s_iᵀ) H⁻¹，模式設定錯誤時仍有效。
- 懲罰 ML 時 H 換成 H + ∇²(−log π)。

### 命題 6（θ、ψ 的經驗貝氏後驗）
給定 φ̂，θ_i、ψ 的後驗平均與 SD 由同一組節點（θ）或 Laplace（ψ）算出。把 φ 的估計不確定性加進來，用全變異公式：

$$\operatorname{Var}(u\mid y)\approx \mathrm E_{\phi}\big[\operatorname{Var}(u\mid y,\phi)\big]+\operatorname{Var}_{\phi}\big[\mathrm E(u\mid y,\phi)\big],\qquad \phi\sim N(\hat\phi,\operatorname{Cov}(\hat\phi))$$

用 2d + 1 個 sigma 點 φ̂ ± √3 σ_k q_k 計算（對 φ 的二次函數精確）。
- 根據：參數 EB（Morris 1983）；Kass & Steffey (1989)；sigma 點（Julier & Uhlmann 2004）。
- 只用到 φ̂ 與 Cov(φ̂)，符合前提。

### 命題 7（誤差預算：設計準則）
φ̂ 的總誤差 = 抽樣誤差 O(N^{−1/2})（由 SE 衡量）+ 近似誤差（命題 2、3）。準則：近似誤差造成的偏誤要比 SE 小一個量級。
- θ 層 RQMC：累積 log 偏誤約 N/K，相對 SE 的偏誤約 √N/K，所以要 K ≫ √N（N 1 萬時 K ≫ 100）；不夠時用 delta 修正（TE147）或加大 K。
- ψ 層 Laplace：偏誤 O(1/n)，n 大時可忽略；n 小時用 laplace_is。
- GH：Q 增加時誤差下降很快，1 到 2 維 Q = 7 到 15 足夠（TE148）。

### 命題 8（邊界與小樣本：Wald 失效的地方）
變異成分接近 0、或水準很少（c 型 6 個時間點）時，φ̂ 的抽樣分配不接近常態，Wald 區間與命題 6 的常態 φ 都不準（c 型 ψ 涵蓋率 0.903，TE161）。
- 補法：變異成分用 profile likelihood 區間或參數 bootstrap；檢定變異為 0 時用混合卡方（Self & Liang 1987，憑記憶未核對）。
- 弱先驗 MAP 防止估到邊界，但不修正區間。

### 證據對照
命題 2：TE148、TE152、TE155；命題 3：TE157；命題 4：TE149、TE152；命題 5：TE152、TE156；命題 6：TE161、TE162；命題 7：TE147；命題 8：TE161、TE164。

## 2. 理論：每個元件的根據、假設與狀態

| # | 元件 | 根據（MADL 層級的數學） | 假設 | 狀態 |
|---|---|---|---|---|
| T1 | 邊際概似目標 | 條件獨立下 p(y\|φ) = Π_i ∫ p(y_i, θ_i \| φ) dθ_i | 單位間在給定 φ、ψ 下獨立 | 定義 |
| T2 | IS 估計每人積分 | E_q[p/q] = p_i，不偏；log 有偏誤，每人 O(1/K)，約 −Var(w)/(2K) | q 的尾巴不比後驗薄 | 偏誤實測很小：N 2000、K 100 時 0.25，SE 0.5（TE147） |
| T3 | SML 一致性 | 固定 K 時偏誤累加 N 項；相對 SE 的偏誤約 √N/K，要 K/√N → ∞ | 同上 | 憑記憶（Gourieroux 與 Monfort；Train），未核對。大 N 時需要 delta 修正（+½Σvar，TE147）或加大 K |
| T4 | Newton 中心加 Hessian 尺度 | 眾數處二階展開就是 Laplace；IS 只要修正剩下的差 | 每人對數後驗在眾數附近可二次近似 | 已驗證（TE152：87/87、9.1 s） |
| T5 | 防禦 t 混合 | 混合中有厚尾成分，權重有上界，變異有限 | — | 原理憑記憶（Hesterberg 1995），未核對；實測純常態在 K 256 時爆掉（TE150） |
| T6 | 每人隨機平移 | 求積誤差跨人獨立，加總時互相抵銷 | — | 已驗證（TE152 消融：共用節點 60/87，每人平移 87/87） |
| T7 | 一步帶圖 Newton = IFT | θ₁ = θ₀ − H⁻¹g；在 g = 0 時 dθ₁/dφ = −H⁻¹ ∂g/∂φ，正是隱函數定理 | 內層收斂、H 正定 | 已驗證（TE149、TE152） |
| T8 | 確定性目標 + 擬牛頓 | 固定點使目標平滑、可重現，可用任何 R 最佳化器 | — | 已驗證（TE152、TE155） |
| T9 | XPD SE | 資訊恆等式：正確設定時 score 外積的期望等於 Fisher 資訊 | 模式正確；設定錯誤要改 sandwich | 已驗證（TE152：SE 比 0.98 到 1.10；TE156 對外部軟體） |
| T10 | 經驗貝氏後驗 + sigma 點 KS | 全變異公式 Var = E[Var(u\|φ)] + Var[E(u\|φ)]；每個特徵方向三點 Gauss–Hermite，對二次函數準確 | φ 的後驗近似常態 | 已驗證（TE161：ψ 六個模式全過；θ K ≥ 256 時 ≥ 99%）；套件已改（TE162，d124f04） |
| T11 | 涵蓋率 | 同 T10 | 同 T10 | 部分成立：rasch 0.956、2PL 0.948、c 型 0.903（TE161） |
| T12 | 貝氏近似選項 | PSIS：IS 加上 Pareto 平滑與 k̂ 診斷 | 提議夠寬；φ 維度低 | c 型 flow + PSIS 在單一資料對 NUTS 很好（TE163）；厚尾 + PSIS 沒測 |
| T13 | 等價關係 | IS-SML 的式子就是 IWAE；ELBO 是 K = 1 且 q 要學的特例；TMC-EM 和直接最佳化同一個固定點（Fisher 恆等式）。VAD／VEM 式選項用完整 ELBO（先驗在 log p(y, θ) 內，KL 自動包含），不提供拿掉 KL 的開關：VAD 原文實驗拿掉 KL，會變成近似 JML，題數固定時不一致（TD170）。ELBO 的估計收斂速度是 m^{−1/2} + n^{−1}（Hall、Ormerod 與 Wand 2011，摘要已核對，TL32） | — | 推導；TMC-EM 沒實作（TD148、TD162） |

### 2.1 已知的理論缺口

1. 外層偏態：變異成分水準很少時（c 型只有 6 個時間點），常態 φ 近似不夠，ψ 區間偏窄（TE161：c 型 0.903）。
2. 非凹的每人後驗：3PL、4PL、SHASH、t、設限類。Newton 要加阻尼或 Hessian 修正（TD163，推論）。
3. 大 N：T3 的條件。N 1 萬到 10 萬沒測。
4. 帶負荷的交叉模式（2PL-CCREM）、離散加交叉（leads G1）：沒測。
5. 分層積分（θ 用 IS／AGHQ、ψ 用 Laplace）是否勝過 TMB 全部用 Laplace：沒測（TD144 kill test 1）。

## 3. 零件盤點：R torch、lumos、PyTorch

PyTorch 欄是憑記憶寫的，沒有核對版本與文件。

| 零件 | 框架裡用在 | R torch 0.17 | lumos | PyTorch | 缺口與建議 |
|---|---|---|---|---|---|
| 批次 Cholesky、三角解、solve | 每人 Newton、IS 尺度 | 有 | t_cholesky_ex、t_solve_triangular | 有 | 無 |
| 對稱特徵分解 | sigma 點、分裂常態 | 有 | t_eigh、t_eigvalsh | 有 | 無 |
| logsumexp、softmax | IS 目標、列舉 | 有（softmax 叫 nnf_softmax） | — | 有 | 無 |
| 逐單位 Hessian、Jacobian | Newton、XPD | 沒有 vmap、hessian | lumos_unit_hessian、lumos_unit_jacobian、lumos_vmap、lumos_hessian、jacfwd、jacrev、hvp | torch.func | lumos 已補 |
| 單位分批的梯度 | XPD 的每人 score | — | lumos_batched_grad | torch.func.vmap + grad | lumos 已補 |
| 線性預測核心（η、W、三階項） | 2PL、GRM 類的熱點 | — | lumos_linpred、lumos_linpred_fgh（C++） | 要自己寫 | lumos 已補 |
| Sobol（Owen 打亂） | IS 點、φ 點 | 只有內部 _sobol_engine | — | SobolEngine（打亂方式憑記憶是 LMS + 平移，不是 Owen） | 目前用 qrng。若搬進 lumos，要決定 Owen 或 LMS |
| 求積規則 | AGHQ、φ 格點 | — | GH 1D、Stroud7、ghq_nd | 沒有內建 | lumos 已補；稀疏格點靠 mvQuad |
| 特殊函數 | 設限、probit | 部分未匯出；igamma 對形狀不可微；沒有 betainc | t_ndtr、t_log_ndtr、t_ndtri、t_erfcx、t_gammainc 等 | 同樣缺 | gamma、beta 的形狀導數要自己寫 |
| 稀疏 Cholesky | 大型交叉 | 沒有 | 沒有 | 沒有 | 留在 jaba，或 L3 接 CHOLMOD |
| 編譯與融合 | 降低 R 端呼叫開銷 | jit_trace（TorchScript 已棄用） | C++ 核心（L1） | torch.compile、CUDA graphs | R 端只能靠 lumos 的 C++ 核心 |
| 最佳化器 | 外層 | optim_lbfgs | lumos_bfgs、lumos_outer_optimize | torch.optim.LBFGS | 外層用 R 的 optim、nlminb 即可 |
| PSIS | 貝氏選項 | — | — | 不在 PyTorch（ArviZ） | 用 R 的 loo |
| flow 與 bijector | q(φ)、θ 先驗 | 沒有 | 有 pos、unit、bounds、ordered、simplex、pd；沒有 SAS | torch.distributions.transforms；flow 靠 Pyro、zuko | SAS 一層很簡單，可加進 lumos bijectors；dshash 已在套件 |

結論（推論）：框架需要的零件，R torch 加 lumos 幾乎都有。和 PyTorch 真正的差距只有兩個：torch.compile 這類編譯融合，以及前向與反向混合的高階 AD 效率。前者靠 lumos 的 C++ 核心補，後者已有 lumos 的 jacfwd、hvp。

## 4. 效能與記憶體：對 Stan、NUTS 的現況

### 4.1 時間（秒；NUTS 是到 ESS 400 的時間，TE142、TE148；都是單一資料）

| 模式 | 主線：MML + EB（TE157）+ sigma 點 KS（TE162） | ELGM（TE148） | NUTS |
|---|---|---|---|
| rasch | 4.7 + 0.6 = 5.3 | 11.5 | 21 |
| 2PL | 8.0 + 2.5 = 10.5 | 28.5 | 20 |
| GRM | 23.0 + 10.8 = 33.8 | 98.8 | 23 |
| 型 a | 39.9 + 13.9 = 53.8 | 179 | 54 |
| 型 b | 30.6 + 6.3 = 36.9 | 65.9 | 177 |
| 型 c | 31.2 + 2.7 = 33.9 | 50.3 | 545 |
| 6 維 MIRT | 9.8（K 64，TE159）；計分另加 | — | 72 抽樣 + 45 編譯 |

- 主線在 rasch、2PL、b、c、MIRT 贏；GRM 輸（34 對 23）；a 型打平。
- 兩邊輸出不完全相同：NUTS 給完整後驗；主線給 MML、SE 與經驗貝氏後驗。比較時要說清楚。
- flow + PSIS 在 c 型 435 s（TE163），和 NUTS 同量級，未達「降一個量級」。

### 4.2 記憶體

- 已有：2000 × 20 時，torch 分 16 批峰值 1.69 GB，RTMB louis 7.9 GB（E52、E53）。
- 沒有：任何一個模式對 Stan 的峰值記憶體。這是門檻裡完全沒量的一項。

### 4.3 評估指標（提案）

- 時間：從資料到「要報告的量」的總牆鐘時間，對 NUTS 到 ESS 400 的時間（含編譯另列）。
- 記憶體：行程峰值 RSS（VmHWM），對 Stan 抽樣行程的峰值。
- 準確度：TD97 判準（|z| ≤ 0.1、|SD 比 − 1| ≤ 0.1），頻率面另看涵蓋率。

### 4.4 對 NUTS 的正式基準（設計，2026-12-17，TD195、TD196；尚未跑）

NUTS 參照用 jaba.ir → jaba → tmbstan（使用者決定，TD196），不手寫 Stan 模式。§4.1 的 NUTS 時間本來就是這條路。

- 模式：rasch、2PL、GRM、型 a、b、c、6 維 MIRT。規模 N ∈ {500, 2000, 10000}（a、b、c 依各自設計放大單位數）。
- 對手：
  1. SEAD 主線：jaba_fit(method = "map") + SE + jaba_ranef（sigma 點），單執行緒。
  2. tmbstan（scratchpad/b6/nuts.R 的做法：jaba(bayes = TRUE) + jaba_stan(laplace = FALSE)，θ、ψ、φ 全部一起抽）：4 鏈，到所有 φ、ψ 的 ESS ≥ 400、R-hat ≤ 1.01、0 發散。
  3. 頻率同行（只在 IRT 類）：mirt（EM、MH-RM）。
- 量測：每次一個獨立行程，/usr/bin/time -v 取峰值 RSS 與 CPU 時間。時間從資料到要報告的量；tmbstan 同時報「4 鏈平行牆鐘」與「CPU 合計」。tmbstan 開 4 核時，峰值 RSS 要把子行程算進去（加總 4 個 worker）。
- 準確度把關：雙方都要對金標準過 TD97 判準，沒過的時間不比。
- 門檻（Claude 提案，待使用者確認）：N 2000 時，SEAD 在 7 個模式中時間或記憶體輸 tmbstan 的不超過 1 個；輸 2 個以上要先找到修法再往下做。
- 已知會輸的：GRM（TE142 推論是 lumos 核心不支援多類別，走純 torch）。
- 排程：TE171 用滿 6 個 worker，基準等它跑完再開。

## 5. 評估計畫（提案，待使用者決定順序）

1. golden 掃描：203 個心理計量案，每案記錄能否建模、內層收斂、Hessian 正定、和 golden 參考值的差、時間，按失敗原因分類（TD167）。
2. 效能與記憶體基準：六個核心模式 + 6 維 MIRT + LCA、DINA + CCREM，主線對 Stan NUTS 的時間與峰值 RSS；另做 N 1 萬、5 萬。
3. 理論缺口逐項 kill test：外層偏態（厚尾 + PSIS，TD165）、非凹 Newton、大 N 偏誤、分層積分對 TMB 全 Laplace。
