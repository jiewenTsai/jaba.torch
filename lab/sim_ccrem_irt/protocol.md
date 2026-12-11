# Protocol: CCREM 交叉隨機效果 IRT 跨後端基準模擬研究（version 1, 2026-12-10）

> 計畫書架構依據 Morris, White & Crowther (2019) ADEMP、Chalmers & Adkins (2020) SimDesign 與 Kelter (2023) BASIS。
> 專案目錄：`lab/sim_ccrem_irt/`

---

## A. Aims（研究目的）

本研究為 **proof-of-concept + stress test** 混合型跨後端方法論基準模擬，以**完全同一份 `jaba.ir::jaba_model({ ... })` 語法**同時驅動 `jaba.torch`（純 R `torch` 雙部圖 Schur-Arrow Laplace，含三階 TMC 位移與雙側條件標準誤）、`jaba`（`RTMB` C++ TapeAD Laplace）與 `tmbstan`（HMC/NUTS 黃金標準），回答以下四個問題：

1. **外層超參數回復與不確定度**：在交叉隨機效果 Rasch / 1PL IRT（random persons × random items）下，`jaba.torch` 雙部圖 Schur-Arrow Laplace（含 MAP 與 ELGM）與 `jaba`（RTMB Laplace）相對於真值及 `tmbstan` HMC，在整體截距 $\mu$、受試者變異數成分 $\sigma_p$、試題變異數成分 $\sigma_i$ 與雙側 ICC（$\text{ICC}_p, \text{ICC}_i$）上的偏誤、RMSE 與 95% 信賴／可信區間覆蓋率表現為何？
2. **雙側隨機效果估計與三階 TMC 偏態修正**：`jaba.torch` 的 `jaba_ranef()`（包含三階 Tierney–Kadane / TMC 偏態修正後驗平均與 Schur 雙側邊際標準誤）在受試者能力 $u_p$ 與試題難度 $u_i$ 上，是否較未修正的 Laplace 眾數更接近 `tmbstan` HMC 後驗平均，且在大樣本／小試題數（稀疏資訊）情境下展現優勢？
3. **稀疏與不平衡交叉設計的壓力測試（Stress Test）**：當試題數較少（$I = 15$）或資料具計畫性缺漏（矩陣抽樣 50% 缺漏，非完全交叉）時，各方法的收斂率、變異數成分低估程度（Laplace 已知弱點）與區間覆蓋率如何變化？
4. **計算效能與記憶體擴展性**：隨受試者數 $P$ 增加（$P = 100, 300, 1000$），`jaba.torch` 雙部圖 Schur-Arrow（$O(P I + I^3)$）、`jaba` RTMB Laplace 與 `tmbstan` 的牆鐘時間與峰值記憶體擴展曲線為何？

### 預先判斷標準（Success Criteria）
- **核心點估計**：外層固定效果 $\mu$ 與變異數成分 $\sigma_p, \sigma_i$ 在非極端條件（$P \ge 300, I \ge 30$）下 $|\text{relative bias}| < 5\%$。
- **區間覆蓋率**：外層參數 95% 區間覆蓋率落在 $[92.5\%, 97.5\%]$（對應目標 95% $\pm 2.5\%$）。
- **跨後端一致性**：同一份資料上，`jaba.torch`（MAP/ML）與 `jaba`（RTMB Laplace）的對數邊際概似差異 $< 10^{-4}$，外層參數點估計最大絕對差異 $< 10^{-3}$。
- **收斂率**：確定性引擎（`jaba.torch`、`jaba`）在所有條件下收斂率 $\ge 98\%$；`tmbstan` 條件下有效收斂率（$\max \hat{R} \le 1.01$、零 divergence）$\ge 95\%$。

---

## D. Data-Generating Mechanisms（資料生成機制）

### 生成模式（Crossed Random-Effects Rasch / 1PL IRT, De Boeck 2008）
對第 $p \in \{1, \dots, P\}$ 位受試者與第 $i \in \{1, \dots, I\}$ 題試題，若觀測指標 $O_{pi} = 1$，二元作答 $Y_{pi} \in \{0, 1\}$ 生成如下：
$$
\begin{aligned}
u_p &\overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_p^2), \qquad p = 1, \dots, P, \\
u_i &\overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_i^2), \qquad i = 1, \dots, I, \\
\eta_{pi} &= \mu + u_p + u_i, \\
Y_{pi} \mid u_p, u_i &\sim \text{Bernoulli}\!\left(\operatorname{logit}^{-1}(\eta_{pi})\right).
\end{aligned}
$$

### 參數真值與來源
貼近教育與心理測驗實務（De Boeck, 2008; Doran et al., 2007）：
- 整體截距：$\mu = 0.25$（略高於 0.5 答對率之常見測驗難度中心）。
- 受試者能力標準差：$\sigma_p = 1.0$（標準化能力尺度）。
- 試題效果標準差：$\sigma_i \in \{0.6, 1.2\}$（分別代表中等與高度異質題庫；在 logit 尺度下對應 $\text{ICC}_p = \frac{\sigma_p^2}{\sigma_p^2 + \sigma_i^2 + \pi^2/3}$ 與 $\text{ICC}_i = \frac{\sigma_i^2}{\sigma_p^2 + \sigma_i^2 + \pi^2/3}$）。

### 因子與水準表（Full Factorial：$3 \times 2 \times 2 \times 2 = 24$ 條件；前導與 HMC 子設計見下）

| 因子 | 水準 | 說明與理由 |
|---|---|---|
| `P`（受試者數） | `100`, `300`, `1000` | 涵蓋小／中／大樣本，同時檢驗 MSE/coverage 隨 $P$ 的收斂與 Schur 擴展性 |
| `I`（試題數） | `15`, `30` | $I = 15$ 為每個受試者資訊較稀疏的壓力測試；$I = 30$ 為標準測驗長度 |
| `sigma_i`（試題 SD） | `0.6`, `1.2` | 檢驗不同試題變異量下，雙側 ICC 與 Laplace 曲率近似的準確度 |
| `design_type`（交叉結構） | `"complete"`, `"sparse50"` | `"complete"` 為完全交叉；`"sparse50"` 採平衡矩陣抽樣（每位受試者隨機作答 50% 試題，確保每題與每人皆有作答），測不完全雙部圖 |

- **HMC（`tmbstan`）子設計（`AnalyseIf()` 控制）**：考量 HMC 在 $P = 1000$ 下的高計算成本，主模擬中 `tmbstan` 預設在 $P \in \{100, 300\}$（16 個條件）執行；$P = 1000$ 條件僅比較確定性引擎（`jaba.torch` MAP/ELGM 與 `jaba` RTMB），另在前導中跑 2 次 $P = 1000$ 的 `tmbstan` 作為時間基準。
- **已知陷阱防範**：
  - 估計者只接收 `(y, person, item, P, I)`，不知道真值 $(\mu, \sigma_p, \sigma_i, u_p, u_i)$。
  - 所有方法對同一份重複資料使用完全相同的 `dat`（配對比較，壓低方法間差異的 MCSE）。
  - 不做任何「事後調整殘差」或「只挑收斂條件重抽」的作弊行為。

---

## E. Estimands / Targets（估計目標）

1. **外層固定與變異數成分參數**（真值已知）：
   - $\mu = 0.25$
   - $\sigma_p = 1.0$（原尺度）
   - $\sigma_i \in \{0.6, 1.2\}$（原尺度）
2. **衍生計量指標**（真值由公式直接定義）：
   - $\text{ICC}_p = \frac{\sigma_p^2}{\sigma_p^2 + \sigma_i^2 + \pi^2/3}$
   - $\text{ICC}_i = \frac{\sigma_i^2}{\sigma_p^2 + \sigma_i^2 + \pi^2/3}$
3. **雙側隨機效果估計準確度**（每次重複對真值 $u_p, u_i$ 計算）：
   - 受試者隨機效果 RMSE：$\text{RMSE}(u_p) = \sqrt{\frac{1}{P}\sum_{p=1}^P (\hat{u}_p - u_p)^2}$ 與相關 $r(\hat{u}_p, u_p)$（分別評估 Laplace 眾數與三階 TMC 平均）。
   - 試題隨機效果 RMSE：$\text{RMSE}(u_i) = \sqrt{\frac{1}{I}\sum_{i=1}^I (\hat{u}_i - u_i)^2}$ 與相關 $r(\hat{u}_i, u_i)$。
   - 雙側隨機效果 95% 覆蓋率：$\text{Cov}(u_p)$、$\text{Cov}(u_i)$（驗證 Schur 雙側邊際 SD 是否優於未修正條件 SD）。
4. **工程指標**：每次重複的牆鐘時間（秒）與收斂狀態碼。

---

## M. Methods（比較方法與軟體版本）

所有方法共用**完全同一份** `jaba.ir::jaba_model()` 定義（統一弱資訊先驗：$\mu \sim \mathcal{N}(0, 5)$、$\sigma_p \sim \text{PC-SD}(1, 0.01)$、$\sigma_i \sim \text{PC-SD}(1, 0.01)$）：

```r
m_ccrem <- jaba.ir::jaba_model({
  mu ~ normal(0, 5)
  sigma_p ~ pc_sd(1, 0.01)
  sigma_i ~ pc_sd(1, 0.01)
  u_p ~ normal(0, sigma_p, dim = P) |> laplace()
  u_i ~ normal(0, sigma_i, dim = I) |> laplace()
  y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
})
```

| 代號 | 方法與後端 | 估計目標與區間定義 |
|---|---|---|
| `torch_map` | `jaba.torch::jaba_fit(m_ccrem, dat, method = "map")`（純 `torch` 雙部圖 Schur-Arrow Laplace + `jaba_ranef()` 三階 TMC） | 外層 MAP 估計、反 Hessian Wald 95% CI（原尺度由 delta method 轉換）、`jaba_ranef()` 眾數與 TMC 平均、Schur 雙側邊際 SD |
| `torch_elgm` | `jaba.torch::jaba_fit(m_ccrem, dat, method = "elgm")`（純 `torch` 雙部圖 Schur-Arrow + 外層 AGHQ 積分） | 外層後驗平均與 95% 等尾可信區間（`summary_orig`）、SIR 診斷（ESS、Pareto-$\hat{k}$） |
| `rtmb_map` | `jaba::jaba(m_ccrem, dat, bayes = TRUE, method = "ml")`（`RTMB` C++ TapeAD Laplace MAP） | 與 `torch_map` 完全同一個估計目標（交叉核對後端精準度與速度） |
| `tmbstan_hmc` | `jaba::jaba(m_ccrem, dat, method = "stan", chains = 2, iter = 1000, warmup = 500)`（`RTMB` + `tmbstan` NUTS；僅 $P \le 300$） | 外層與隨機效果後驗平均、後驗 SD、95% 等尾可信區間（黃金基準） |

### 軟體與環境版本
- R：`4.5.3`（ARM64 macOS）
- `jaba.ir`: `0.1.1`、`lumos`: `0.4.1`、`jaba.torch`: `0.1.0`、`jaba`: `0.7.0`
- `torch`: `0.16.3`、`RTMB`: `2.0`、`tmbstan`: `1.2.1`、`SimDesign`: `2.20.0`

### 不收斂處理規則（預設：保留失敗，不重抽）
- **確定性方法（`torch_map`、`torch_elgm`、`rtmb_map`）**：若 `convergence != 0L`、參數或 SE 出現非有限值（`NA`/`NaN`/`Inf`），該方法的該次重複記為 `converged = 0` 且估計值填 `NA_real_`。
- **貝氏 HMC（`tmbstan_hmc`，BASIS 規範）**：記錄最大 $\hat{R}$、最小 bulk ESS、divergence 次數；若 $\max \hat{R} > 1.01$ 或 `n_divergent > 0`，記為 `converged = 0`（同時保留數值以便敏感度檢查，主報表分開報告收斂率與條件表現）。
- `SimDesign::runSimulation()` 設定 `control = list(allow_na = TRUE)`，確保不收斂列不會被偷偷重抽換掉，並在 `report/performance.csv` 報告每個條件與方法的收斂率。

---

## P. Performance Measures 與 $n_{\text{sim}}$ 推算

### 指標公式（Morris et al., 2019, Table 6）
對每個條件、方法與估計目標 $\theta$（基於有效收斂重複數 $n_{\text{valid}}$）：
- **Convergence rate**：$\hat{p}_{\text{conv}} = n_{\text{valid}} / n_{\text{sim}}$，MCSE $= \sqrt{\hat{p}(1-\hat{p})/n_{\text{sim}}}$
- **Bias**：$\widehat{\text{Bias}} = \bar{\hat{\theta}} - \theta$，MCSE $= \sqrt{\widehat{\text{Var}}(\hat{\theta}) / n_{\text{valid}}}$
- **Relative bias**：$100 \times (\bar{\hat{\theta}} - \theta) / |\theta|$
- **Empirical SE**：$\widehat{\text{EmpSE}} = \text{sd}(\hat{\theta})$，MCSE $= \widehat{\text{EmpSE}} / \sqrt{2(n_{\text{valid}} - 1)}$
- **Average Model SE**：$\widehat{\text{ModSE}} = \sqrt{\frac{1}{n_{\text{valid}}} \sum \widehat{\text{SE}}_i^2}$
- **RMSE**：$\sqrt{\frac{1}{n_{\text{valid}}} \sum (\hat{\theta}_i - \theta)^2}$
- **95% Coverage**：$\hat{C} = \frac{1}{n_{\text{valid}}} \sum \mathbb{I}(\text{low}_i \le \theta \le \text{upp}_i)$，MCSE $= \sqrt{\hat{C}(1 - \hat{C}) / n_{\text{valid}}}$
- **Bias-eliminated coverage**：以 $\bar{\hat{\theta}}$ 取代 $\theta$ 計算覆蓋率，拆解覆蓋不足係來自偏誤或 SE 低估
- **隨機效果指標**：$\text{mean}(\text{RMSE}(u_p))$、$\text{mean}(\text{RMSE}(u_i))$、$\text{mean}(r)$、雙側 95% 覆蓋率
- **跨後端差異**：`torch_map` vs `rtmb_map` 的配對最大參數差與對數概似差
- **平均執行時間（秒）**

### $n_{\text{sim}}$ 計算過程
- **確定性引擎主目標（95% Coverage MCSE $\le 1.0\%$）**：
  $$n_{\text{sim}} = \frac{0.95 \times 0.05}{0.01^2} = 475 \implies \text{取 } n_{\text{sim}} = 500.$$
  在 $n_{\text{sim}} = 500$ 下，95% 覆蓋率之 MCSE 為 $0.97\%$；若前導實測 $\text{SD}(\hat{\sigma}_i) \le 0.12$，偏誤 MCSE $\le 0.12 / \sqrt{500} = 0.0054$。
- **前導模擬（Pilot）**：先在 4 個代表條件（`P = c(100, 300)` × `I = c(15, 30)`，`sigma_i = 0.6`，`"complete"` 與 `"sparse50"` 各取代表）跑 `replications = 5`，量測單次時間、RAM、生成器正確性、種子獨立性與初步 $\text{SD}(\hat{\theta})$，寫入 `report/CHECKS.md` 後再定案正式 `run_full.R` 的重複數與核心配置。
- **主種子**：`iseed = 20261210L`（由 `SimDesign::genSeeds(design, iseed = 20261210L)` 統一派發；內層 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`TMB::openmp(1)`、`torch_set_num_threads(1L)`）。

---

## 預期結果與風險

1. **預期**：
   - `torch_map` 與 `rtmb_map` 在點估計與邊際對數概似上應幾乎完全一致（$< 10^{-4}$），但 `torch_map` 的雙部圖 Schur-Arrow 在 $P$ 放大時記憶體與速度表現穩定。
   - 在 $I = 15$ 與 `"sparse50"` 壓力條件下，單純 Laplace（`torch_map`、`rtmb_map`）可能出現輕微的 $\sigma_p$ 低估，而 `torch_elgm`（外層積分）與 `jaba_ranef()` 的三階 TMC 位移應能部分緩解偏態與外層不確定度低估。
   - `jaba_ranef()` 的 Schur 雙側邊際 SD 應讓受試者與試題隨機效果覆蓋率接近 95%。
2. **風險與對應**：
   - `tmbstan` 在 `P = 300, I = 30`（333 個參數）單次重複可能需要 15–40 秒；前導將實測確切耗時，若 500 次重複時間過長，正式模擬中 `tmbstan` 可依前導數據調整為代表子條件或獨立 `n_sim_hmc = 100`（Coverage MCSE $\approx 2.2\%$，Bias MCSE $< 0.01$）。
   - `jaba` 與 `jaba.torch` 在同一 R session 載入時有 S3 方法覆蓋訊息；`analyse.R` 一律以明確命名空間 `jaba.torch::jaba_fit()`、`jaba::jaba()` 與 `stats::coef()` 呼叫並直接讀回傳欄位，確保零 S3 干擾。

---

## 修訂紀錄
- **v1 (2026-12-10)**：初版 ADEMP 計畫書建立。
