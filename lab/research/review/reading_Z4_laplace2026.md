# 任務 Z4：四篇 2026 Laplace 前沿論文閱讀報告與 jaba.torch 對照

研究組，2026-12-08。

**證據口徑**：本文將「已讀原文／已核對 arXiv／已核對本機程式碼」的事實，與「對 `jaba.torch` 的架構推論與提案」明確分開。所有書目皆已讀過 Dropbox `/02_reading/_clauding_pdf2md/` 之轉檔全文，並經 arXiv 網頁檢索核對；未在 Crossref／期刊頁核對正式刊登資訊者一律標明預印本或未獨立核對狀態。

---

## 0. 與既有理論基礎（doc1 / doc3 / R7 / C2N）的銜接總覽

在 `doc1_theory.md`、`doc3_modular_design.md`、`R7_laplace_structure_audit.md` 與 Notion C2N（三層巢狀筆記、線索總表）中，我們已建立四個已知事實與四個空白：

1. **三層架構與誤差空白**（`doc1` §8、C2N 三層筆記）：內層每人 $\theta_i$ 用求積（避開 INLA 獨立分量 Laplace $O(1)$ 偏誤，Bilodeau et al. 2026）、中層學校／試題用 Laplace、外層 $\psi$ 用 ML 或 AGHQ。但中層 Laplace 誤差如何隨「加總／平均泛函」放大、以及如何在不重跑 MCMC 下診斷或修正，原本仍是空白。
2. **結構化稀疏 vs Schur 消去**（`R7_laplace_structure_audit.md`、C2N 線索總表 TD44）：心理計量 Laplace 層 C3 僅 1.7%（2/119），且全是「人 × 題目」二部圖箭頭結構，不需要一般稀疏 CHOLMOD；改走 Schur 補數精確 Laplace（任務 Z8）。但 Schur 補數的反向梯度若走樸素 autograd，面臨與一般稀疏 AD 相同的中間張量記憶體風險。
3. **後驗物件與不確定性**（`doc1` §5.2–§5.4）：EB 漏掉 Kass–Steffey 的 $V_2$（一階 delta / `sdreport` term2）與 $E_\psi[V(\psi)] - V(\hat\psi)$；此外 `sdreport` 以眾數 $\hat u$ 取代後驗平均，在非高斯中層（如 GEV、二元／序位小群集）會留下同號偏態偏移。
4. **確定性招牌菜 B（確定性 cut）＋C（SMI $\eta$ 路徑）**（`doc3` §3.3–§3.4）：仰賴確定性目標函數與眾數閘門，對任何帶隨機誤差的外層近似保持戒心。

四篇 2026 論文恰好分別打在這四個切面上。以下先給總對照表，再逐篇拆解。

| 論文 | 主題 | 核對狀態 | 與 `jaba.torch` 的核心交集 | 整體判定 |
|---|---|---|---|---|
| **1. Lovick, Yallup & Handley (2026)** `arXiv:2603.26644` | **ALCS**：autodiff Laplace 折疊＋巢狀抽樣（NS）、四階 Student-t、IS ESS/K 診斷 | 原文已讀；arXiv 已核對（preprint） | ① 實證 1PL 交叉全 Laplace 累積 2.4 nats（佐證三層必要）；② 外層點位 IS ESS/K 診斷可移植；③ 三對角 3-HVP 圖著色 | **局部吸收**（診斷與實證）；外層 NS 不適用 |
| **2. Boudaoud et al. (2026)** `arXiv:2605.06392` | **ADELIA**：時空 INLA（BTA 矩陣）結構感知多 GPU 反向 AD（carry 重建＋選擇性反矩陣） | 原文已讀；arXiv 已核對（preprint, cs.DC） | ① **關鍵限制**：僅限高斯觀測（跳過三階項）；② 結構感知自訂反向（避免 AD-Loop 爆記憶體）可直接指導 Z8 Schur 梯度 | **借鑑設計模式**（結構化解析反向）；公式不可直接套非高斯 |
| **3. Lai, Margossian & Sheldon (2026)** `arXiv:2605.20345` | **Corrected ILA (CILA)**：以 Laplace 為提議的 PM / QMC / RQMC 重要性抽樣修正＋ADLA 梯度推廣 | 原文已讀；arXiv 已核對（2026-05-19；PDF 頁腳標 NeurIPS 2026，OpenReview 未獨立核對） | ① QMC-ADLA 本質與我方確定性 AGHQ + `implicit_s` 同源，且其§9 揭示非對稱 QMC 會輸給單點 Laplace；② 高維（$d=5\text{–}10$）可借**對稱化** QMC 節點與 Proposition 5 權重恢復 | **局部吸收**（高維對稱化節點＋IS 恢復）；PM/RQMC 不進主線 |
| **4. Chok (2026)** `arXiv:2611.40183` | **Spatial Extremes**：LR-S-HMC＋L-MQ 一致誤差加總放大＋**三階平均修正（TMC）** | 原文已讀；arXiv 已核對（2026-11, stat.CO/stat.ME） | ① 揭露區域加總放大小偏態（CDF 落差 0.63→0.02），直擊心理計量總分／通過率／群平均；② **關鍵推導**：$\delta_{\mathrm{TMC}} = -v$ 與我方現行隱函數伴隨向量完全同源（零新演算法成本） | **高度吸收**（列為後驗物件首選增強＋招牌菜 B 風險護欄） |

---

## 1. Lovick, Yallup & Handley (2026) — ALCS

### 1.1 書目與核對狀態
- **書目**：Lovick, T., Yallup, D., & Handley, W. (2026, March). *Automatic Laplace Collapsed Sampling: Scalable Marginalisation of Latent Parameters via Automatic Differentiation*. arXiv:2603.26644（預印本，PDF 頁腳標註 "Preprint. Under review."；已讀全文 837 行並於 arXiv 核對標題、編號與摘要；無正式期刊 DOI）。
- **所屬團隊與工具**：University of Cambridge（天文與宇宙學）；JAX + BlackJAX nested slice sampling，NVIDIA H200 GPU。

### 1.2 核心數學方法與原文關鍵數字
1. **Laplace 折疊巢狀抽樣（§3.2，式 6–11，Algorithm 1）**：
   將參數分為感興趣超參數 $\theta \in \mathbb R^{d_\theta}$ 與潛在變數 $z \in \mathbb R^{d_z}$，在巢狀抽樣（NS）的每次概似評估對 $z$ 做 L-BFGS 求條件 MAP $\hat z(\theta)$，並以 `jax.hessian` 算 $H(\theta) = -\nabla_z^2 \log p^*(z\mid\mathcal D,\theta)|_{\hat z}$，回傳
   $$\log \mathcal L_{\mathrm{ALCS}}(\theta) = \log p(\mathcal D, \hat z \mid \theta) + \frac{d_z}{2}\log(2\pi) - \frac{1}{2}\log\det H(\theta).$$
   將 NS 維度成本由 $\mathcal O((d_\theta + d_z)^3)$ 降至 $\mathcal O(d_\theta^3 \times d_z)$（§3.3，式 12）。以 `jax.vmap` 在 GPU 上同時批次評估多個 live points 與獨立區塊（超新星測試推至 $d_z = 25{,}600$，12 分鐘內證據誤差 $|\delta \log\mathcal Z| < 0.06$ nats，§4.1）。
2. **白化座標四階導數 Student-t 延伸（§3.4、附錄 D，式 13–14、21–24）**：
   於 Cholesky 白化座標 $w = L(z - \hat z)$（$H = LL^\top$）逐維以四階導數估超峰度與自由度：
   $$\hat\kappa_j = \frac{3 f_j''''(\hat z)}{[f_j''(\hat z)]^2} - 3,\qquad \hat\nu_j = 4 + \frac{6}{\hat\kappa_j},$$
   將高斯常數 $\frac{d_z}{2}\log(2\pi)$ 替換為各維單位 Student-$t(\hat\nu_j)$ 眾數對數密度 $-\sum_j \log q_j(0)$。在 Student-$t(\nu=5)$ 潛在先驗測試（表 4）上，$N_{\mathrm{obj}}=50$ 證據誤差由 $-0.97$ nats 降至 $-0.10$ nats；但於 **tanh funnel**（§4.3，式 15）這種遠離眾數才出現平坦肩部的非局部非高斯性，四階估計量回傳 $\hat\nu_j \approx \infty$，**完全無法修正**（誤差 $-0.74$ nats $\approx 18\hat\sigma$）。
3. **事後 IS ESS/K 診斷（附錄 G）**：
   於後驗 $\theta$ 抽樣上自 $\mathcal N(\hat z(\theta), H(\theta)^{-1})$ 抽 $K=5000$ 點計算重要性權重 $\mathrm{ESS}/K$。高斯模式為 $1.00$；tanh funnel 在 $\theta<0$ 時 $\approx 1$、$\theta>0$ 時 $\ll 0.01$，可精準標定 Laplace 在超參數空間何處失效。
4. **IRT 基準的警訊（§4.4 表 1–2、附錄 E.4.4）**：
   1PL 交叉 IRT（$N_s=400$ 學生、$N_q=100$ 試題、30,012 反應、$d_z=500$ 全放進 Laplace、$d_\theta=1$ 為 $\mu_{\mathrm{ability}}$）：單維 $D_{\mathrm{KL}}(p_i^{\mathrm{NUTS}}\|q_i^{\mathrm{Lap}}) \approx 0.005$ nats，但 500 維累積達 **2.4 nats**（試題難度的 Laplace SD 窄 5–10%、MAP 偏移約 0.2 SD），導致 $\mathrm{ESS}/K = 0.10$；雖然外層單一超參數 $\mu_{\mathrm{ability}}$ 幾乎無偏（$0.078\pm 0.110$ 對 Stan $0.074\pm 0.112$），但 500×500 稠密 Hessian 使 GPU 上跑完要 58 分鐘（3,480 s vs Stan NUTS 102 s，**慢 33 倍**）。
5. **實作工程技巧（附錄 C、H）**：先驗白化（prior whitening）、$\theta$-依賴快慢分離快取、三對角 Hessian 圖著色（3 次 HVP）配 $\mathcal O(d_z)$ Cholesky scan（批次 32,768 時快 54×、省記憶體 51×）。

### 1.3 與 `jaba.torch` 的直接對照
- **直接佐證我方核心設計**：ALCS 在 1PL 交叉 IRT 把 400 人＋100 題全部塞進稠密 Laplace，同時踩中兩個雷——① 500 維微小非高斯累積成 2.4 nats、ESS/K=0.10（印證 `doc1` §2.3 不可把 $\theta$ 塞進 Laplace，必須走三層或求積）；② 500×500 稠密 Hessian 沒有做 Schur 消去，效能反而輸給 NUTS 33 倍（印證 Z8 做 Schur 消去的必要性）。
- **可吸收**：
  1. **外層 AGHQ 節點上的內層 IS ESS/K 診斷**：`doc1` §4.4 提到 `obj$env$MC()` 尚未在 `jaba` 使用；在 `jaba.torch` 的 ELGM 樣板與 Z8 中，我們已有現成 $\hat z(\phi)$ 與 Cholesky 因子 $L(\phi)$，可在外層 ELGM 的每個 AGHQ 節點（或眾數 $\hat\phi$）批次抽 $K$ 個樣本算 $\mathrm{ESS}/K$，定位中層 Laplace 在哪些 $\phi$ 區域失準，並作招牌菜 B（確定性 cut）的自動品質警訊。
  2. **三對角圖著色（3 HVPs）**：若未來要收 `g007`（AR(1) 時間序列，150 維）這類帶狀模式，附錄 H 的 3-HVP＋線性掃描 Cholesky 在 R torch 屬於 L0 可實作範圍（但目前非心理計量主力，暫不排優先）。
- **不適用**：
  - 外層 Nested Sampling 屬隨機法、不滿足眾數閘門，且 $d_\theta$ 在 IRT/SEM 常達 20–100+（$O(d_\theta^3)$ 崩潰）；
  - 四階導數 Student-$t$ 修正僅適用對稱重尾先驗，對心理計量常見的**偏態**（二元／序位短測驗極端分數）與遠尾飽和（如 3PL/4PL 下漸近線）無效，且我方內層 $\theta$ 已有 AGHQ（$Q > 1$）直接消去高階矩誤差，不必靠局部四階估計。

---

## 2. Boudaoud et al. (2026) — ADELIA

### 2.1 書目與核對狀態
- **書目**：Boudaoud, A., Gaedke-Merzhäuser, L., Ziogas, A. N., Maillou, V., Calotoiu, A., Copik, M., Rue, H., Luisier, M., & Hoefler, T. (2026, May). *ADELIA: Automatic Differentiation for Efficient Laplace Inference Approximations*. arXiv:2605.06392（預印本，cs.DC / cs.PF；已讀全文 488 行並於 arXiv 核對標題、九位作者與摘要；無正式期刊 DOI）。
- **所屬團隊與工具**：ETH Zurich + KAUST（含 INLA 創始人 Håvard Rue）；JAX 0.8.1 + `mpi4jax`（對照 DALIA 的 CuPy + Serinv），CSCS Alps GH200（4–128 GPU）。

### 2.2 核心數學方法與原文關鍵數字
1. **目標模式與 BTA 精度結構（§II-A–B，式 1）**：
   針對時空高斯觀測潛在常態模式，精度矩陣 $Q_c(\theta) = Q_p(\theta) + \tau A^\top A$ 具**塊三對角帶箭頭（BTA）**稀疏型態（$n$ 個時間塊，每塊 $b\times b$，箭頭寬 $a=2\text{–}6$，總維度 $N = nb + a$ 最高達 1.9M）：
   $$f(\theta) = \frac{1}{2}\log|Q_p| - \frac{1}{2}\log|Q_c| - \frac{1}{2}x^{*\top} Q_p x^* + \log\ell(y\mid x^*, \theta) + \log p(\theta) + \mathrm{const},\qquad Q_c x^* = r.$$
2. **三大結構感知反向 AD 技術（§III-A，Algorithm 1，式 3–9）**：
   - **(a) 融合前向掃描**：將 BTA Cholesky 與下三角求解 $Lz = r$ 融在同一個迴圈中，**只存 Schur 補數 carry $\{S_i\}_{i=1}^{n-1}$ 與 $\{z_i\}$**，立即丟棄 $L_{D_i}, L_{B_i}$，記憶體減半。
   - **(b) Carry 邊算邊重建（structure-aware checkpointing）**：反向掃描由 $i=n$ 到 $1$ 時，用 $S_{i-1}$ 與 $D_i, B_i$ 當場重算 $L_{D_i}, L_{B_i}$，並將上三角求解 $L^\top x^* = z$、**選擇性反矩陣（Selected Inversion, SI）**與跡累加融為單一反向掃描，工作記憶體壓至 $O(b^2)$。
   - **(c) 解析梯度分解（式 6–7）**：援引包絡定理把 $x^*$ 當常數，將梯度拆為三段：
     $$\frac{\partial f}{\partial \theta_k} = -\frac{1}{2}\operatorname{tr}\!\left(Q_c^{-1}\frac{\partial Q_c}{\partial\theta_k}\right) - \frac{1}{2}x^{*\top}\frac{\partial Q_p}{\partial\theta_k}x^* + \frac{1}{2}\operatorname{tr}\!\left(Q_p^{-1}\frac{\partial Q_p}{\partial\theta_k}\right) + \frac{\partial\log p}{\partial\theta_k} + \frac{\partial\log\ell}{\partial\theta_k},$$
     因 $\partial Q_c/\partial\theta_k$ 與 $Q_c$ 同稀疏型態，跡只需 SI 給出的非零塊 $(Z_{D_i}, Z_{B_i}, Z_{C_i}, Z_T)$ 做逐塊內積。
3. **關鍵實測數字（表 II、§IV-B–H）**：
   - 記憶體對比（表 II）：GST-M（81K 潛在）上 `AD-Dense` OOM、`AD-Loop` 8.4 GiB、`AD-Ckpt` 6.4 GiB、**ADELIA 僅 1.1 GiB**（省 7.6×）；百萬級 GST-L/GST-T 只有 ADELIA 能裝進單卡（63.3 / 46.5 GiB）。
   - 收斂品質（§IV-C，Fig. 3）：在 $d=15$ 的多變量模式（AP1、SA1、WA1、WA2）中，DALIA 的中央差分（$h=10^{-3}$）因誤差放大停滯（SA1 卡在 $\|\nabla f\| = 4019$ 且 Hessian 非正定），ADELIA 的精確 AD 梯度將 $\|\nabla f\|$ 壓低 $2700\text{–}10^4\times$ 並順利收斂。
   - 速度與能耗：單次梯度比 FD 快 4.2–7.9×，端到端快 2.2–7.3×，就算 FD 擴至 16–32 GPU 追平時間仍耗能 5–8×。
   - 後驗外層 Hessian（§III-D，式 13）：對 AD 梯度做一階中央差分（$2d+1$ 次 AD 梯度取代 $2d^2+1$ 次 fn）。

### 2.3 與 `jaba.torch` 的直接對照（含關鍵數學區別）
- **重大數學界線（不可誤套！）**：
  ADELIA 式 (6) 之所以能「援引包絡定理把 $x^*$ 當常數、完全不算三階導數與隱函數伴隨」，是因為它**僅限高斯線性觀測模式**（$Q_c(\theta) = Q_p(\theta) + \tau A^\top A$ **不依賴 $x^*$**）。
  一旦進入心理計量主力（二元 2PL、序位 GRM、Poisson、非線性項目反應），$H(\phi, \hat z) = f_{zz}(\phi, \hat z)$ 顯式依賴 $\hat z$，因此雖然 $\partial_z f(\phi, \hat z) = 0$，但 $\partial_z(\frac{1}{2}\log\det H) \neq 0$（三階導數）。**若照抄 ADELIA 式 (6) 到非高斯模式，外層梯度會漏掉隱函數項 $-v^\top \partial_z f$ 而直接錯掉！** 我方現行 `R/torch_laplace.R` 與 `R/torch_elgm.R` 的伴隨式 $S = L(\phi,\hat z) - v^\top \partial_z f(\phi,\hat z)$（$v = H^{-1}\partial_z L$）才是廣義非高斯正確形式（亦即 ADELIA 引用的 Margossian 2020/2023 ADLA 與 Kristensen 2016 TMB 路線）。
- **極具價值的可吸收設計（直接對準 Z8！）**：
  1. **Z8 Schur 補數的「分塊選擇性反矩陣＋結構化解析反向」**：
     在 Z8 的二部圖交叉模式 $H = \begin{pmatrix} D_p & B \\ B^\top & D_i \end{pmatrix}$ 中，如果盲目用 R torch autograd 穿過「批次 Cholesky($D_p$) → 組裝 Schur 補數 $S = D_i - B^\top D_p^{-1} B$ → 稠密 Cholesky($S$)」，就相當於 ADELIA 表 II 裡的 `AD-Loop`，會在計算圖裡保留龐大中間張量（特別是 $B^\top D_p^{-1} B$ 過程中的高維張量），極易違反 Z8 的記憶體門檻（$\le 1.5\times$ TMB）。
     借鑑 ADELIA 的「解析跡內積＋只算需要位置的 $H^{-1}$」，對二部圖箭頭矩陣，**我們根本不需要一般稀疏 Takahashi 遞迴**，直接由已算好的 $L_{D_p}$ 與 $L_S$（其中 $S = L_S L_S^\top$）就能閉式得出所有非零塊位置的反矩陣區塊：
     $$\Sigma_{ii} = S^{-1},\qquad \Sigma_{pi} = -D_p^{-1} B_p S^{-1},\qquad \Sigma_{pp} = D_p^{-1} + (D_p^{-1} B_p)\,S^{-1}\,(B_p^\top D_p^{-1}).$$
     而且對任一觀測列 $r$（只連到人 $p_r$ 與題目 $i_r$），計算 $\frac{1}{2}\partial \log\det H$ 所需的二次型 $q_r = g_r^\top H^{-1} g_r$ 只需 $D_{p_r}^{-1}$ 與 $S^{-1}$ 的對應小塊即可在 `with_no_grad` 下精確算出！再套我方 `grad_closed` 的伴隨向量 $v$（解一次 Schur 線性系統 $Hv = a$），外層梯度全程**不需對任何 Cholesky 或 Schur 矩陣建 autograd 圖**，記憶體與速度可同步優化！
  2. **外層 Hessian 用 $2d+1$ 次 AD 梯度差分**：與我方現行做法一致，且 ADELIA §IV-C 的收斂失效案（FD 卡死在 $\|\nabla f\|=4019$）也是為什麼 `jaba.torch` 堅持 R1 精確梯度（$c_1 \le 10^{-10}, c_2 \le 10^{-6}$）的強力文獻背書。
- **不適用**：多 GPU MPI 兩階段 nested dissection 與 CPU-staged Schur carries（針對百萬級時空網格 $b \sim 10^4$），非心理計量單機情境所需。

---

## 3. Lai, Margossian & Sheldon (2026) — Corrected ILA (CILA)

### 3.1 書目與核對狀態
- **書目**：Lai, J., Margossian, C. C., & Sheldon, D. (2026, May). *Corrected Integrated Laplace Approximation for Bayesian Inference in Latent Gaussian Models*. arXiv:2605.20345（2026-05-19 提交於 arXiv `stat.ML`；PDF 頁腳標註 "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"；已讀全文 960 行並於 arXiv 核對，會議正式接收紀錄未另查 OpenReview）。
- **所屬團隊與工具**：UMass Amherst + UBC（Charles Margossian 為 Stan ADLA 作者）；JAX + BlackJAX / NumPyro NUTS，Intel Xeon CPU。

### 3.2 核心數學方法與原文關鍵數字
1. **將 ILA 重寫為單點重要性抽樣並推廣至多點無偏估計（§3，Proposition 1，式 3–4）**：
   一般 ILA 在眾數評估 $\hat\pi_{\hat z}(\theta, y) = \frac{\pi(\theta)\pi(\hat z\mid\theta)\pi(y\mid\theta,\hat z)}{\hat\pi(\hat z\mid\theta,y)}$。若改抽 $z_1,\dots,z_n \sim \hat\pi(z\mid\theta,y) = \mathcal N(\hat z, \Sigma)$，則
   $$\hat\pi_{z_{1:n}}(\theta, y) = \frac{1}{n}\sum_{i=1}^n \frac{\pi(\theta)\pi(z_i\mid\theta)\pi(y\mid\theta, z_i)}{\hat\pi(z_i\mid\theta,y)}$$
   是 $\pi(\theta, y)$ 的**無偏估計量**（變異數在權重變異有限時為 $\mathcal O(n^{-1})$）。
2. **三種可接入 HMC 的實作變體（§4–5，表 1）**：
   - **PM-ADLA（§4，式 5，Proposition 2）**：重參數化 $z_i = \hat z + \sqrt{\Sigma}\epsilon_i$，對擴增空間 $(\theta, \epsilon_{1:n})$ 跑 HMC。邊際精確但維度增為 $d_\theta + n d_z$（SKIM 基準太慢跑不動，§8.2）。
   - **QMC-ADLA（§5，式 6，Proposition 3）**：固定低差異 Sobol 序列 $u_{1:n} \in [0,1]^{d_z}$，令 $z_i = \hat z + \sqrt{\Sigma}\Phi^{-1}(u_i)$。維度維持 $d_\theta$、連續可微、隨 $n\to\infty$ 在 TV 距離收斂（假設 bounded variation），但**有限 $n$ 下表現不穩**（§8.1–8.2、§9：在多個設定下 $n=64$ 誤差仍大，甚至輸給原版 ADLA；作者推論主因是**Sobol 點在眾數周圍不對稱**）。
   - **RQMC-ADLA（§5.1，式 7，Proposition 4）**：引入單一位移變數 $U \sim \mathrm{Unif}([0,1]^{d_z})$、$u_i = (v_i + U)\bmod 1$。邊際精確且不增維度，但因 $\bmod 1$ 不連續而改用 Metropolis-within-Gibbs（HMC 更新 $\theta$、逐維 MH 更新 $U$，單步複雜度達 $\mathcal O(n d_z^3)$）。
3. **穿透 $\hat z(\theta)$ 與 $\Sigma(\theta)$ 的 ADLA 反向梯度（附錄 B.2–B.4，Algorithm 2–3）**：
   推導 $\nabla_\xi \hat z$、$\nabla_\xi \Sigma$、$\nabla_\eta \hat z$、$\nabla_\eta \Sigma$ 的 VJP（透過 $D = I - RK$），讓反向 AD 能穿過重參數化節點 $z_i = \mathcal T_{\theta,y}(\epsilon_i)$。
4. **被邊際化潛在變數的無偏恢復（§6，Proposition 5）**：
   以已算得的 $n$ 個重要性權重 $w_i$ 從 $\{z_1,\dots,z_n\}$ 做離散重抽 $z \sim \sum_i \frac{w_i}{\sum_j w_j}\delta_{z_i}(z)$，對 PM/RQMC 邊際完全精確，對 QMC 為漸近近似。
5. **關鍵實證警訊（§8.3、§9 Limitations）**：
   - 在負二項混合模式 Epil2（§8.3，Fig. 5）中，RQMC 估計 $\mathbb E[\log\sigma_\beta]$ 的誤差有時比原版 ADLA 還大；
   - 在 GP 與 SKIM 檢驗重要性權重的 Pareto $\hat k$（§9），發現**平均約 0.5**（偶爾 $>0.7$），表示高維下權重變異數可能發散，必須改進提議分布（例如重尾提議）。

### 3.3 與 `jaba.torch` 的直接對照
- **理論同源與我方現有優勢**：
  QMC-ADLA 的式 (6) 經變數變換後，本質上就是**以固定低差異點 $\Phi^{-1}(u_i)$ 取代 Gauss–Hermite 節點 $\xi_n$ 的適應性數值積分**！而我們的 `R/torch_elgm.R`（`unit_l` + `implicit_s`）已經原生支援「任意固定基準節點 $\xi_n$ 與對數權重 $\log w_n$，穿過 $\hat z(\phi)$ 與 $L(\phi)$ 的隱函數精確梯度」——而且：
  1. 我方的 GH / 球面規則節點**對稱於眾數**（精確消去所有奇次項），天然避開 CILA §9 踩到的「非對稱 Sobol 導致有限 $n$ 輸給單點 Laplace」的坑；
  2. 針對低維單位（$d \le 3$），我方乘積 AGHQ 的收斂率為 $O_p(n^{-\lfloor(k+2)/3\rfloor})$（`doc1` §3.2），遠優於 MC/QMC。
- **可吸收的兩處增量改良**：
  1. **中高維單位（$d = 4\text{–}8$）的對稱化 QMC（antithetic Sobol）選項**：當單一單位潛在維度 $d \in [4, 8]$（如多因子 MIRT、多變量成長模式），乘積 AGHQ（$Q^d$）會維度爆炸，而 Smolyak 稀疏格點在內層有**負權重導致 $\log(\text{負數}) = \mathrm{NaN}$** 的風險（`doc1` §3.6）。此時在 `torch_elgm_obj()` 中把 `xi_t` 換成**正權重、成對對稱化（$\pm \Phi^{-1}(u_i)$）的 Sobol 點**（$2n$ 點），就能保留全正權重（零 NaN 風險）、嚴格對稱（消去奇次項）、且完全複用現行 `unit_l` 與 `implicit_s`！
  2. **後驗物件的 Proposition 5 重加權恢復**：對於已用 AGHQ（或對稱化 QMC）算過多節點權重 $w_{u,n}$ 的單位，直接利用節點權重計算潛在變數的條件後驗平均與變異（以及抽樣），即可避免退回單純高斯 $\mathcal N(\hat z, H^{-1})$。
- **不適用**：PM-ADLA（維度爆炸）與 RQMC-ADLA（$O(n d_z^3)$ 的 MwG 隨機抽樣）都破壞確定性與眾數閘門，且在高維面臨 Pareto $\hat k \approx 0.5$ 的權重退化，不納入主線。

---

## 4. Chok (2026) — Spatial Extremes: Sampling and Third-Order Mean Correction

### 4.1 書目與核對狀態
- **書目**：Chok, J. (2026, November). *Bayesian Inference for Spatial Extremes: Efficient Sampling and Laplace Correction*. arXiv:2611.40183（預印本，stat.CO / stat.ME；已讀全文 1,074 行並於 arXiv 核對標題、作者與摘要；無正式期刊 DOI）。
- **所屬機構與工具**：University of Edinburgh & UNSW Sydney；JAX float64（亦對照 aligned TMB 驗證），**10 核 Apple M1 Pro CPU**（與本機 Mac mini 10 核高度同級！）。

### 4.2 核心數學方法與原文關鍵數字
1. **核心警訊：一致小誤差在區域加總／平均後劇烈放大（§1、§5.3–5.4，表 4–6、表 14）**：
   在英國降雨（3,177 站、2,679 參數）、法國氣溫（2,550 站、5,005 參數）、加拿大降雪（819 站、7,907 參數）空間 GEV 潛在常態模式中，聯立 Laplace 眾數–求積近似（L-MQ，式 13–14：$v_{\mathrm{L-MQ}} = \hat v + J(\theta - \theta^\star) + \epsilon$）於**單一站點**看似準確（100 年迴歸水平 $z_{100}$ 平均誤差僅 **0.11–0.21 個後驗 SD**，表 5）。
   然而因各站對數尺度 $\eta_i$ 的條件後驗同向偏斜，加總平均成區域指標 $\overline{z}_R$ 與超標面積比例 $A_R(X) = \frac{1}{|R|}\int_R \mathbb I\{z_{100}(s) > X\}\,dA$ 後，誤差同號累加而區域後驗 SD 縮小，導致最大 CDF 落差飆升至 **$K_{\mathrm{MQ}} = 0.28\text{–}0.63$**（法國 Nouvelle-Aquitaine 達 **0.633**，MCMC 真實質量竟有 **44.6%** 落在 L-MQ 95% 區間上界之外！）。
2. **經典三階平均修正（Third-order Mean Correction, TMC；§3.3、附錄 C.1–C.2，式 15–18、30–35）**：
   記 $\Phi(v, \theta^\star) = -\log p(v\mid y, \theta^\star)$、$\Sigma = H^{-1}$、$T_{abc} = \partial_a \partial_b \partial_c \Phi(\hat v, \theta^\star)$，局域動差展開給出領頭平均偏移：
   $$\delta_j = -\frac{1}{2}\sum_{a,b,c} \Sigma_{ja} T_{abc} \Sigma_{bc} \iff H \delta = -\frac{1}{2} b,\qquad b_a = \sum_{b,c} T_{abc} \Sigma_{bc}.$$
   利用觀測條件獨立因子化（高斯先驗三階導數為 0），每站只需 $2\times 2\times 2$ 局域三階導數 $T_{i,rst}$ 與條件共變異小塊 $C_i = P_i \Sigma P_i^\top$，組裝 $b = \sum_i P_i^\top t_i$ 後解一次既有 Cholesky 因子 $H\delta = -\frac{1}{2}b$，再平移聯立抽樣：
   $$v_{\mathrm{L-MQ-TMC}} = \hat v + \delta + J(\theta - \theta^\star) + \epsilon.$$
   - **三項理論等價性（§3.3）**：(i) 同 INLA SLA（Rue 2009）之位置修正；(ii) 一階局部等價於固定共變異之高斯變分貝氏修正（VBC, van Niekerk & Rue 2024），但**不需最佳化與支撐域延拓**；(iii) 對固定 $\theta^\star$ 下之線性場泛函，等價於 TMB `sdreport(..., bias.correct = TRUE)` 的 $\varepsilon$-method（Thorson & Kristensen 2016）。
   - **實測成效與成本（表 2、表 4、表 5、表 14）**：
     - 區域平均最大 CDF 落差 $K$：UK $0.473 \to 0.013$、France $0.466 \to 0.019$（Nouvelle-Aquitaine $0.633 \to 0.020$，上尾越界 $44.6\% \to 2.8\%$）、Canada $0.242 \to 0.028$；
     - 超標面積最大標準化平均誤差 $|D(A)|$：從 $0.915\text{–}1.148$ 降至 $0.036\text{–}0.141$，所有 $U > 0.05$ 警報歸零（英國 127→0、法國 109→0、加拿大 47→0）；
     - 增量時間：**僅 0.50–0.54 秒**（vs L-MQ 15.6–59.7 s；vs VBC 6.38–13.65 s 且對延拓寬度敏感）。
3. **TMC 的硬邊界（§5.5）**：
   因 TMC 僅平移平均數而不改高斯共變異，對兩類目標仍不足：① 條件變異隨尺度劇烈變動的個別短紀錄站（加拿大 52/819 站位置 SD 比 $< 0.9$）；② 非線性極值泛函（法國北部站點最大值的後驗平均準到 43.288°C 對 43.290°C，但 SD 仍只有 MCMC 的 **0.871 倍**）。
4. **LR-S-HMC 參考抽樣器（§3.1、§5.1–5.2，表 2–3）**：
   以非中心化場更新＋中心化超參數更新的 split-HMC 在 10 核 M1 Pro 上跑 5 條鏈，UK 13.2 分、France 41.9 分、Canada 3.7 小時；於愛丁堡局域模式對 MAP 預條件 Stan NUTS 的中位 bulk/tail ESS/s 快 **11.58× / 22.03×**（超參數達 **37.8×**），且零 divergence（NUTS 仍有 39 次）。

### 4.3 與 `jaba.torch` 的直接對照（**關鍵數學發現**）

#### 發現 1：$\delta_{\mathrm{TMC}} = -v$ 的代數恆等式（推論／推導，待數值驗證）
對**任意**二次以上可微的負對數條件後驗 $\Phi(z, \phi) = -\log p(y, z\mid \phi)$（不限 ELGM、包含 Z8 交叉與一般非線性模式），設眾數 $\hat z(\phi)$ 滿足 $\nabla_z \Phi(\hat z, \phi) = 0$，$H = \nabla_{zz}^2 \Phi(\hat z, \phi)$，$\Sigma = H^{-1}$。對 $\frac{1}{2}\log\det H(z)$ 取 $z_a$ 偏導：
$$a_a := \frac{\partial}{\partial z_a}\left(\frac{1}{2}\log\det H(z)\right)\bigg|_{\hat z} = \frac{1}{2}\operatorname{tr}\!\left(H^{-1}\frac{\partial H}{\partial z_a}\right) = \frac{1}{2}\sum_{b,c}\Sigma_{bc}\,\partial_a\partial_b\partial_c \Phi(\hat z, \phi) = \frac{1}{2} b_a.$$
因此，在 `R/torch_laplace.R`（第 409–415 行的 `w`）與 `R/torch_elgm.R`（第 653–656 行與第 690–694 行的 `v`）中，我們為計算 Laplace 隱函數外層梯度所解出的伴隨向量：
$$v = H^{-1} a = \frac{1}{2} H^{-1} b = -\left(-\frac{1}{2} H^{-1} b\right) = -\delta_{\mathrm{TMC}} \quad\Longrightarrow\quad \delta_{\mathrm{TMC}} = -v.$$
（已於一維 Bernoulli-logit 符號核對：$\ell''' = -p(1-p)(1-2p)$；當 $y=1, p>0.5$ 後驗右偏時 $\ell'''>0$、$\Phi'''<0$，故 $\delta_{\mathrm{TMC}} = +\frac{1}{2}\Sigma^2\ell'''>0$；而在 `R/torch_elgm.R` 第 690 行 `a = -0.5 * d3 * qr * G < 0`、`v = H^{-1} a < 0`，因此 `-v > 0`，符號完全吻合！）

**這對 `jaba.torch` 的意義極大**：
1. 凡是我們已經算出 Laplace 外層梯度的地方（D1、ELGM 樣板、以及即將做的 Z8 交叉 Schur 消去），**三階平均修正 $\delta_{\mathrm{TMC}} = -v$ 幾乎是零額外成本的免費副產品**——不需要新寫三階張量縮併，不需要重做 Cholesky 分解，也不需要 VBC 的額外最佳化！
2. 結合 Chok 式 (18) 與我方外層 AGHQ 節點 $\phi_q$（這比 Chok 只在單一眾數 $\theta^\star$ 做線性敏感度 $J(\theta-\theta^\star)$ 更進一步！），我們在後驗物件中對每個外層節點 $\phi_q$ 已有 $(\hat z(\phi_q), L(\phi_q), v(\phi_q))$，直接把條件平均由 $\hat z(\phi_q)$ 改為 $\hat z(\phi_q) - v(\phi_q)$，就能在保留外層完整非高斯 AGHQ 權重下，同時修正中層 Laplace 的一階偏態偏移。

#### 發現 2：直擊心理計量與招牌菜 B+C 的「加總誤差累積」風險
心理計量的實務報表充滿與 Chok 完全同構的「加總／平均／門檻比例」泛函：
- 群組／學校層級平均能力 $\overline{\theta}_s$ 與校際對比 $\overline{\theta}_{s_1} - \overline{\theta}_{s_2}$；
- 測驗特徵曲線（TCC）與預期總分 $\sum_j P(y_j = 1 \mid \theta, b_j)$（對應 $b_j$ 在 Laplace 層時的加總）；
- 達標率／精熟比例 $\frac{1}{N}\sum_{i=1}^N \mathbb I\{\theta_i > c\}$（與 Chok 的超標面積 $A_R(X)$ 數學形式一模一樣！）；
- 招牌菜 B（確定性 cut）與 C（SMI $\eta$ 路徑）中，若第一步測量模組的試題隨機效果或第二步的學校隨機效果用 Laplace，未經 TMC 修正的後驗物件在比較兩群或報告達標率時，很可能重演 Chok 觀察到的「單點誤差 0.15 SD、加總後 95% 區間嚴重漂移」現象。
- 同時也要記住 Chok §5.5 的教訓：**TMC 不能修共變異數與極值分布（如前 5% 學生或最大試題 DIF）**，後驗物件必須搭配內層 IS ESS/K（來自 ALCS）或外層/中層多點求積作為診斷護欄。

---

## 5. 候選實驗提案（附事前 kill 門檻）

從四篇論文與既有空白中，提煉 **4 條**具體、低成本、直接對準 `jaba.torch` 路線圖（Z8 → 後驗物件 → B+C）的候選實驗提案：

### 提案 Z4-P1（最高優先，併入後驗物件階段）：免費三階平均修正 $\delta_{\mathrm{TMC}} = -v$ 在心理計量加總泛函上的實測
- **動機與來源**：Chok (2026) §3.3 & §5.3 ＋ 本文發現 1（$\delta_{\mathrm{TMC}} = -v$）。
- **實驗設計**：選 2 個非高斯中層 Laplace 案例——① 多層二元 IRT（例如 30 校 × 20 人、短測驗 6 題，學校隨機截距 $u_s$ 在 Laplace、$\theta$ 在求積或全 Laplace）；② 交叉隨機試題 IRT（VerbAgg `x001` 或合成 300 人 × 24 題，試題 $b_j$ 在 Laplace）。以長時間 MCMC（或精確巢狀求積）作參考真值，比較「未修正 L-MQ（均值 $\hat z$）」vs「TMC 修正（均值 $\hat z - v$）」於四種心理計量報表量：單一隨機效果平均、群平均／試題組平均、校際對比、達標率 $\frac{1}{S}\sum_s \mathbb I\{u_s > c\}$。同時以數值驗算 $\delta_{\mathrm{TMC}} = -v$ 與 TMB `sdreport(..., bias.correct = TRUE)` 的線性泛函誤差。
- **事前預測**：① 線性泛函上 $\hat z - v$ 與 TMB `bias.correct = TRUE` 相對差 $\le 10^{-10}$；② 達標率與群平均的最大 CDF 落差 $K$ 下降 $\ge 50\%$（若未修正 $K > 0.05$）；③ 計算成本增加 $< 5\%$（因 $v$ 已於 `gr` 算出）。
- **事前 kill 門檻**：若 ① $\hat z - v$ 與 TMB `bias.correct = TRUE` 差異 $> 10^{-8}$（公式或符號實作錯誤），或 ② 在未修正誤差明顯（$K_{\mathrm{MQ}} \ge 0.05$）的心理計量案上，TMC 反而使 $K$ 惡化或改善 $< 30\%$，則不預設開啟 TMC，降級為診斷工具。

### 提案 Z4-P2（併入 Z8 階段）：ADELIA 結構化解析反向模式移植至 Z8 Schur 補數精確 Laplace
- **動機與來源**：Boudaoud et al. (2026, ADELIA) §III-A & 表 II（避開 `AD-Loop` 爆記憶體，但補回非高斯隱函數伴隨項 $-v^\top \partial_z f$）。
- **實驗設計**：在 Z8（13 個交叉案，特別是 `x001` VerbAgg 316×24 及合成 $N_p = 2000, N_i = 50$）上，對比兩種外層梯度實作：① **樸素 autograd 版**：讓 R torch autograd 直接穿過批次 `cholesky(D_p)` → `S = D_i - B^T D_p^{-1} B` → `cholesky(S)`；② **ADELIA 風格結構化解析反向版**：於 `with_no_grad` 下由 $L_{D_p}, L_S$ 閉式求 $\Sigma_{ii}, \Sigma_{pi}, \Sigma_{pp}$ 所需局部項、算 $q_r$ 與 $a = \partial_z(\frac{1}{2}\log\det H)$、用一次 Schur 解算出伴隨向量 $v = H^{-1}a$，再用列層級解析跡內積組出 $\nabla_\phi$（全程不對 Cholesky/Schur 錄計算圖）。
- **事前預測**：① 兩者在 R1 梯度核對上一致至相對誤差 $\le 10^{-12}$；② 在 $N_p = 2000, N_i = 50$ 上，結構化解析版峰值記憶體比樸素 autograd 版低 $\ge 3\times$，每次 `gr` 快 $\ge 2\times$，且符合 Z8 記憶體 $\le 1.5\times$ TMB 門檻。
- **事前 kill 門檻**：若解析版相對 TMB 梯度不通過 R1（$c_1 > 10^{-10}$ 或 $c_2 > 10^{-6}$），或在 $N_p=2000, N_i=50$ 上解析版既沒有省下 $\ge 30\%$ 記憶體也沒有快 $\ge 1.3\times$，則退回樸素 autograd（省維護成本）。

### 提案 Z4-P3（併入後驗物件與招牌菜 B 診斷）：外層 AGHQ 節點上的內層 IS ESS/K 診斷
- **動機與來源**：Lovick et al. (2026, ALCS) 附錄 G ＋ `doc1` §4.4 缺口（取代尚無 torch 版的 `obj$env$MC()`）。
- **實驗設計**：在 `torch_elgm_obj()` 上加一個唯讀診斷函數 `laplace_ess(K = 2000)`：在眾數 $\hat\phi$（或外層 ELGM 各節點 $\phi_q$）上，由 $\mathcal N(\hat z, H^{-1})$ 批次抽樣（搭配對偶抽樣），計算每單位或聯合的 $\mathrm{ESS}/K$ 與 Pareto $\hat k$。於 3 類模式測試：① 精確高斯 CFA（應得 $\mathrm{ESS}/K = 1.00$）；② 2PL/GRM 短測驗（預期低 ESS/K 並對應 Laplace 偏誤）；③ 三層多層 Rasch（中層學校 $u_s$ 在 Laplace、內層 $\theta$ 用求積，預期高 ESS/K）。
- **事前預測**：① 高斯 CFA 上 $\mathrm{ESS}/K \ge 0.999$；② 在非高斯測試集上，$-\log(\mathrm{ESS}/K)$ 與實測 Laplace 對數概似誤差的 Spearman 相關 $\rho \ge 0.8$；③ $K=2000$ 批次評估時間 $< 0.2$ 秒（單機 CPU）。
- **事前 kill 門檻**：若 $K=2000$ 耗時 $> 2$ 秒，或無法區分「精確／準確（誤差 $< 0.05$ nats）」與「嚴重失準（誤差 $> 1$ nat）」案例，則改用逐單位局部檢驗（避免高維聯合 ESS 崩潰，見 ALCS 附錄 G 與 CILA §9）。

### 提案 Z4-P4（中長期探索，對應多因子 $d = 4\text{–}8$ 內層）：ELGM 樣板上的對稱化 QMC（Antithetic Sobol）節點
- **動機與來源**：Lai et al. (2026, CILA) §5 & §9（修復 QMC 不對稱缺點）＋ `doc1` §3.6（避開 Smolyak 負權重 NaN 風險）。
- **實驗設計**：在 `torch_elgm_obj()` 的 `unit_l` 中，對 $d = 4, 6$ 維 MIRT／多因子 GLMM，把乘積 GH 節點替換為成對對稱化 Sobol 節點（$2n = 64, 128, 256$ 點，全正權重），測試外層對數邊際概似誤差與 `implicit_s` 精確梯度（數值差分核對），並與單點 Laplace 及 7 次球面規則比較。
- **事前預測**：成對對稱化消除 CILA §9 觀察到的「QMC 輸給單點 Laplace」現象，在 $d=6$ 時 128 點誤差低於 Laplace 至少 1 個數量級，且零負權重 NaN。
- **事前 kill 門檻**：若 $d=4$ 或 $d=6$ 在 $2n=128$ 點下的對數概似誤差仍差於單點 Laplace 或 7 次球面規則（$d=6$ 為 137 點），則放棄對稱化 QMC，內層高維直接鎖定正權重球面規則。
