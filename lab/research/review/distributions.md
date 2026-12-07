# 後驗分配物件與密度函數庫（任務 J）

研究組，2026-12-07。

- 標記：
  - 「已驗證」指讀過原始碼或說明檔，或實際跑過。
  - 「推論」指沒有實證。
- 檔案：
  - jaba 一律讀快照 `checks/golden/jaba_a5f2cd6`。
  - 小型實驗在 `lab/research/review/taskJ/`，核 7 單執行緒，只算數值。
  - 沒有動 `lab/jaba_torch/`。
- 套件版本（已驗證）：INLA 26.8.7、aghq 0.4.1、posterior 1.7.0、coda 0.19.4.1、distributional（已安裝）、R torch 0.17.0、PyTorch 2.12.0+cpu。

## 0. 先講結論

1. **協調者提的聯合抽樣法「先依格點權重抽 φ，再抽 ψ」，ψ 那一半可以用，φ 那一半不行。**
   - 乘積格點上，φ 的抽樣只會落在格點節點上，是一堆原子。
     - eight schools（k = 5）的 mu 只有 5 個不同值。
     - 2.5% 分位數是 1.44，格點算的是 −1.95；97.5% 是 13.5，格點是 16.9（`taskJ/draws_check.log`）。
   - 稀疏格點有負權重，根本不能抽：GLMM 的 407 個節點有 85 個權重是負的。
   - aghq（`sample_marginal.marginallaplace`）和 INLA（`inla.posterior.sample`）都是這樣做，INLA 的說明檔自己承認「要更高解析度得改 int.strategy」（已驗證，讀原始碼與說明檔）。
   - 建議：φ 用 jaba 已經有的 SIR 抽樣（連續值）。ψ 在**被抽中的那個 φ** 上，從 Laplace 常態抽。SIR 本來就在每個提案點跑過一次內層 Laplace，眾數和 Cholesky 可以順手存下來，不必多解一次。
2. **邊際的存法分兩種，依層而定。**
   - ψ、θ（潛在變項）：常態混合 Σ w_j N(m_j, v_j)。jaba_latent 已經這樣算，d、p 有封閉式。
   - φ（外層參數）：存 u 尺度的加權 SIR 樣本，d 用核密度，p、q 用平滑的加權經驗 CDF。理由：格點每一維只有 3 到 5 個點，不夠做樣條。
3. **混合分量要統一成一個抽象。**
   - 格點權重都非負時，分量就是格點節點（確定性）；有負權重時，換成 SIR 抽樣（等權）。
   - 潛在變項的邊際、聯合抽樣，和招牌菜 B 的 cut 後驗，都只透過這個介面取分量，B 因此可以在乘積格點時完全確定性。
4. **Jacobian**：
   - 全部存在 u 尺度，用 jaba 現成的解析 `dx_du()` 轉換，不用 INLA 的數值微分。
   - 順帶抓到一個 jaba 的錯（已驗證）：只有上界的參數，`aghq_summary()` 的 q025 和 q975 對調了。原因是轉換是遞減的，程式沒有把機率換成 1 − p。
5. **J2 的主要發現**：
   - R torch 0.17 的 `torch_special_*` 共 110 個，**都沒有匯出**，只能用 `torch:::` 或 `getFromNamespace()` 拿。torch-limits.md §4 說「有匯出」是錯的（已驗證：`getNamespaceExports()` 裡沒有，`exists()` 是 FALSE）。
   - 一階和二階 autograd 都可以的：lgamma、digamma、polygamma、mvlgamma、log_ndtr、ndtr、ndtri、logaddexp、logsumexp、xlogy、i0e、Cholesky + logdet。
   - 不能微分的：gammainc 對形狀參數，zeta。
   - 不存在的：不完全 beta（betainc）。
   - 所以 gamma、beta、t、負二項的 CDF 是缺口。不過 golden 裡只有 12 個設限案，而且用的都是常態、logistic、Weibull、對數常態這幾類，可以照做。

## 1. J1：後驗分配物件

### 1.1 jaba 現在存了什麼（已驗證，讀 `bayes.R`、`latent.R`、`cut.R`）

`jaba_elgm()` 回傳 `jaba_bayes` 物件（`bayes.R:322–326`），內容如下：

| 項目 | 內容 | 位置 |
|---|---|---|
| `quad$nodesandweights` | u 尺度的格點節點、求積權重、log 後驗、正規化後的 log 後驗 | `grid_normalize()`，`:560–620` |
| `optresults` | 眾數（u 尺度）、Hessian、ff（fn、gr、he） | `:291` |
| `mode_u`、`mode`、`log_ml` | 眾數與 log p(y) | `:322–326` |
| `summary` | 原尺度的 mean、sd、q025、q500、q975。分位數三選一：Cornish–Fisher（預設）、aghq 一維邊際、SIR | `aghq_summary()`，`:655–736` |
| `checks` | 重要性抽樣的 log p(y)、Pareto k、ESS | `elgm_checks()` |
| 轉換 | `outer_transform()`：to_x、to_u、dx_du、log_jac 和它的導數，都是解析式 | `:6–66` |

可以呼叫的工具：

- `jaba_draws()`（`:841–881`）：外層 φ 的抽樣，`gaussian`（眾數常態）或 `sir`（5n 個提案點，常態與 t 的混合提案，Pareto k 檢查）。
- `jaba_moment()`（`:492–517`）：任意函數的格點期望值。
- `jaba_latent()`（`latent.R:48`）：潛在變項的後驗，用 Stringer, Brown & Stafford (2023) §3.3 的混合。
  - 每個節點上，以逐單位適應性 GH 算 m_j、v_j。
  - 分位數由常態混合反解；格點有負權重時給 NA。
- cut 的貝氏版（`cut.R:757–758`）：用 `jaba_draws(fit1, n = draws)` 抽模組 1 的 ψ。

缺的：

1. 任意點的密度與 CDF，φ 和潛在變項都沒有。
2. 任意 p 的分位數：現在只有固定的 0.025、0.5、0.975。
3. 潛在變項的**聯合**抽樣，以及潛在變項和 φ 的聯合抽樣。jaba_latent 只給逐元素的 m、v，元素之間的共變異沒有存。
4. 衍生量的邊際（INLA 的 tmarginal）。
5. 和 posterior、coda 的轉換。

### 1.2 現成做法比較（已驗證，讀說明檔與原始碼）

| 做法 | 邊際怎麼存 | d/p/q/r | 聯合抽樣 | 變換 | 備註 |
|---|---|---|---|---|---|
| **INLA** `inla.*marginal` | (x, y) 格點。`smarginal` 在 log 密度上做三次樣條，x 先經過單調（hyman）重參數化 | d 用內插；p、q 在 2048 點上積分；`rmarginal` 就是 `qmarginal(runif(n))`，逆 CDF | 超參數：`inla.posterior.sample` 從積分用的組態抽，是原子；潛在場從條件常態抽，有平均與偏態修正。`inla.hyperpar.sample` 另外給連續版：特徵方向上的分裂常態，可選再用邊際做分位數映射 | `tmarginal`：數值微分求 Jacobian（`inla.deriv.func`），在分位數點上布點 | 只有邊際物件，沒有聯合物件 |
| **aghq** 0.4.1 | 每個參數 k 個點的邊際（`marginal_posterior`，"reuse" 或 "correct"），用多項式或樣條內插 log 密度 | `compute_pdf_and_cdf`、`compute_quantiles`。`sample_marginal.aghq` 對每一維**各自**做逆 CDF，維度之間不相關 | `sample_marginal.marginallaplace`：依格點權重以 `rmultinom` 抽節點，再從該節點的 Laplace 常態（稀疏 Cholesky）抽 W。θ 回傳的是節點值，是原子 | `make_transformation` | k = 3 時多項式是二次，等於 u 尺度的常態（推論，由內插的定義推得） |
| **posterior** 1.7.0 | 不存邊際，存抽樣：`draws_*`（matrix、df、array、list、rvars） | 由抽樣算摘要；`rvar` 是「有抽樣的陣列」，可以做算術 | 抽樣本身就是聯合的 | 對 rvar 做算術就是變換 | `weight_draws()` 存 log 權重，但**負權重會被拒絕**（實測「Weights must be non-negative.」）；`resample_draws()` 依權重重抽 |
| **coda** | `mcmc(data, start, end, thin)`：矩陣加鏈的屬性 | 沒有 d/p/q | 抽樣就是聯合的 | 沒有 | 沒有權重；診斷工具（ESS、自相關）假設是馬可夫鏈 |
| **distributional** | 向量化的分配物件，`new_dist()` 可自訂類別 | `density()`、`cdf()`、`quantile()`、`generate()`、`hdr()` 這些 generic | 單變量為主 | `dist_transformed` | 可以作為對使用者的外殼 |

### 1.3 外層 φ 抽樣的小實驗（已驗證，`taskJ/draws_check.R`、`.log`）

設定：jaba a5f2cd6，預設格點。原子抽樣 n = 20000，SIR n = 4000，高斯 n = 20000。

| 案 | 參數 | 格點 mean / sd | 原子：Δmean/sd、sd 比、q025–q975、不同值個數 | SIR：Δmean/sd、sd 比、q025–q975 | 眾數高斯：Δmean/sd、sd 比 |
|---|---|---|---|---|---|
| eight（product k = 5，25 點） | mu | 7.45 / 4.80，q 為 −1.95 到 16.86 | +0.003、1.005、**1.44 到 13.53、5 個** | +0.031、1.005、−2.06 到 17.42 | +0.002、**0.931** |
| | tau | 6.36 / 4.95，q 為 0.50 到 18.96 | −0.009、0.996、0.48 到 **13.63**、25 個 | +0.007、1.032、0.31 到 19.19 | +0.035、**0.873** |
| GLMM（sparse level 4，407 點，85 個負權重，負權重總和 −3.04） | b[1] | 0.903 / 0.171 | 不能抽 | +0.016、1.017 | **−0.155**、1.004 |
| | tau | 0.954 / 0.265 | 不能抽 | +0.075、0.966 | −0.114、**0.903** |

（GLMM 其餘 5 個參數：SIR 的 Δmean/sd 介於 −0.025 和 +0.016，sd 比 1.02 到 1.07。）

讀法：

- 原子抽樣的平均與 SD 和格點一致，因為它就是在抽格點那個離散測度。但分位數完全錯了，因為只有節點上的值。
- 眾數高斯的 SD 小 7% 到 13%，平均最多偏 0.155 個 SD。
- SIR 的平均差都在 0.08 個 SD 以內，SD 比在 0.97 到 1.07 之間。
- 在稀疏格點上，格點本身也有誤差（bench/elgm 量過 GLMM 的 SD 誤差 4.8%），所以 SIR 和格點之間的差，不一定是 SIR 的錯。

### 1.4 介面草案

**物件（S3 類別 `jaba_post`）**

`jaba_elgm()` 的結果多一個元素 `$post`，也可以用 `jaba_post(fit)` 取得：

```r
post <- list(
  outer = list(
    u_nodes, w_nodes, logpost,         # 格點（現有的 quad 內容）
    mode_u, hessian, transform,        # outer_transform() 的結果
    sir = list(u, logw, pareto_k, ess) # 延遲建立：第一次需要 r、d、p、q 時才跑
  ),
  components = function(type = c("auto", "nodes", "sir")),  # 混合分量：list(u, w, inner = 每個分量的內層眾數與 Cholesky)
  inner = list(cache = environment()), # 分量上的內層 Laplace 結果（眾數、Cholesky 因子），延遲計算
  latent_names, outer_names, model
)
class(post) <- "jaba_post"
```

**混合分量（`components()`，草案的核心）**

- `"nodes"`：所有格點權重 ≥ 0（乘積格點）時，用節點和權重。確定性。
- `"sir"`：有負權重（稀疏格點）時，用 M 個 SIR 抽樣，每個權重 1/M。
- `"auto"`：依上面兩條自動選，並在物件上記下用了哪一種。
- 每個分量都附內層的結果：Laplace 層的眾數與 Cholesky 因子，求積層的逐單位 m、v。

**方法（名稱跟 INLA 的 d/p/q/r 對齊，參數用名稱指定）**

```r
jaba_dpost(post, par, x, log = FALSE)   # 邊際密度，原尺度
jaba_ppost(post, par, q)                # 邊際 CDF
jaba_qpost(post, par, p)                # 邊際分位數
jaba_rpost(post, n, pars = NULL, joint = TRUE, seed = 1)  # 聯合抽樣，回傳 posterior::draws_df
jaba_tpost(post, fun, pars)             # 衍生量的抽樣與摘要（rvar 式）
as_draws_df.jaba_post(), as_draws_rvars.jaba_post()       # posterior 的 S3 方法
as.mcmc.jaba_post()                      # coda：單一鏈的 mcmc，附註抽樣是獨立的
```

- 可選：註冊一個 distributional 的 `dist_jaba_marginal`，讓 `density()`、`cdf()`、`quantile()`、`generate()` 直接可用。
- 這只是外殼，核心仍是上面四個函數。要不要做，請使用者決定。

**邊際怎麼存**

| 層 | 存法 | d | p | q | r |
|---|---|---|---|---|---|
| φ（外層） | u 尺度的加權 SIR 樣本，加上格點動差 | 加權核密度，在 u 尺度、Sheather–Jones 帶寬，再轉回原尺度 | 加權經驗 CDF，再做單調平滑（hyman 樣條，同 INLA 的 smarginal） | 反解上面的 p | 從 SIR 重抽 |
| ψ、θ（潛在變項） | 常態混合 Σ_j w_j N(m_j, v_j)，分量來自 `components()` | 封閉式 | 封閉式（Σ w_j Φ） | 一維求根（uniroot，括住 ±8 SD），jaba 現有的 `mixture_quantile()` | 兩階段：先抽分量，再抽常態 |

- 為什麼 φ 不用格點加樣條：乘積格點每一維只有 k = 3 到 5 個點。aghq 的 "correct" 邊際也只有 k 個點，而 k = 3 時多項式內插就是二次式，也就是常態，沒有額外資訊。
- φ 也不用常態混合，因為 φ 本身就是被混合的那一層。
- INLA 的分裂常態加邊際映射（`inla.hyperpar.sample` 的 improve.marginals）是另一個選項：比 SIR 便宜，但需要一個好的一維邊際才能映射，jaba 沒有。

**聯合抽樣**

1. φ：從 SIR 重抽 n 個（u 尺度）。
2. ψ | φ：在被抽中的那個提案點 φ_m 上，用該點的內層 Laplace 眾數 ψ̂(φ_m) 和 Cholesky L(φ_m)，抽 ψ = ψ̂ + L⁻ᵀ z。
   - SIR 在每個提案點都已經呼叫 fn，也就是解過一次內層 Laplace。只要讓 fn 回傳時把眾數與 Cholesky 留在快取，就不用多解。
   - 推論：在 torch 引擎上，快取是 [M, n_blk, c, c] 的張量，就是 T1b 的批次 Cholesky。
3. θ | φ, ψ（求積層）：逐單位、離散地從求積節點抽，權重是節點上的條件後驗。這樣 θ 的抽樣也是原子，但每個單位有 7 到 10 個節點。這一層的原子化是求積本身的性質，可以接受；要更細，就在節點之間做線性插值的 CDF 逆抽樣。
4. 格點權重全部非負、而且使用者要確定性結果時，`joint = "nodes"` 給「節點 × 內層常態」的加權抽樣。這和 aghq 的 marginallaplace 相同，文件要說明 φ 是原子。

**變換參數的 Jacobian**

- 全部存在 u 尺度。原尺度的 d：d_x(x) = d_u(to_u(x)) / |dx_du(to_u(x))|，用 `outer_transform()` 現有的解析 `dx_du`。
- 遞減的轉換（只有上界的參數）：p_x(x) = 1 − p_u(to_u(x))，q_x(p) = to_x(q_u(1 − p))。
- **jaba 現在沒處理這一點**（已驗證，`taskJ/upper_q.R`、`.log`）：只有上界時，q025 = −0.62、q975 = −4.05，順序顛倒；只有下界的鏡像參數則是 0.62、4.05，順序正確。
  - 原因：`aghq_summary()` 用 `tr$to_x(qq)` 逐個轉，沒有對調。
  - 要修：遞減時把 probs 換成 1 − probs。
  - 會遇到的情境：`normal(..., upper = 0)` 這類截斷先驗（`dsl.R:366`）。
- 衍生量 g(φ, ψ)：不做 INLA 那種數值 Jacobian 的密度變換，改從聯合抽樣算 g，再走 φ 那一套（核密度、經驗 CDF）。理由：g 多半是多變量的函數，tmarginal 只處理單變量單調函數。

**和 cut 後驗（招牌菜 B）怎麼接**

- 現在：`cut.R:758` 用 `jaba_draws(fit1, n = draws)` 抽 50 個 ψ，對每個 ψ 跑一次第二步的 ELGM，等權合併。
- 草案：
  - 第一步的結果是 `post1`，第二步改成對 `components(post1)` 的每個分量跑。
  - cut 後驗也是一個 `jaba_post`，分量是 (j, l) 的兩層組合，權重 w_j × w_{l|j}。
  - 模組 1 是乘積格點時，**整個 cut 後驗是確定性的，不用抽樣**。
  - 有負權重時，退回 SIR 分量，也就是現在的做法，只是 M 可以調。
- 這也正好讓 B 的三軸批次（ψ 分量 × 第二步格點 × Laplace 塊）有一個明確的資料結構。

### 1.5 事前預測與 kill（研究組，寫完不改）

| 編號 | 預測 | kill |
|---|---|---|
| P-J1-1 | 乘積格點的 ELGM 案（eight、g025、g393、g400、tppcm400）：SIR（n = 4000）對格點，每個 φ 的 \|Δmean\| / sd ≤ 0.05，sd 比在 [0.95, 1.05]。eight 已量到 0.031 與 1.005／1.032 | 任一參數 \|Δmean\| / sd > 0.10，或 sd 比在 [0.90, 1.10] 之外 |
| P-J1-2 | `jaba_qpost` 的 φ 分位數對 SIR 樣本分位數：差 ≤ 2 個分位數 MCSE。`jaba_ppost(jaba_qpost(p)) − p` 的絕對值 < 1e-6 | 往返誤差 > 1e-4，或分位數差 > 4 MCSE |
| P-J1-3 | 潛在變項：兩階段聯合抽樣（n = 4000）的逐元素平均，對 jaba_latent 的混合平均差 ≤ 4 MCSE。SD 比：Laplace 常態對 AGHQ 逐單位動差，連續資料（常態）在 [0.99, 1.01]，二元資料在 [0.95, 1.05] | 常態資料的 SD 比超出 [0.98, 1.02]，或二元資料超出 [0.90, 1.10] |
| P-J1-4 | 快取內層結果後，`jaba_rpost(n = 4000, joint = TRUE)` 的時間 ≤ 1.2 倍 `jaba_draws(method = "sir")` | > 2 倍（快取沒有用到） |
| P-J1-5 | cut 的確定性版（模組 1 乘積格點的節點分量）在 `test-l4-cut.R:148` 的常態玩具：β 平均對精確 cut 後驗 0.52171 的誤差 < 1e-3，SD 對 0.15970 的相對誤差 < 1%。現在 40 個抽樣的測試容忍是 0.005 與 3% | 節點版的誤差大於 40 個抽樣版 |
| P-J1-6 | 修掉上界轉換的分位數對調後，所有只有下界或沒有界限的 golden 案摘要逐位不變 | 任一案改變 |

## 2. J2：密度函數庫對照表（T3a 的工作清單）

### 2.1 怎麼做的

- 函數清單：`densities.R` 的 `vec_dist`（45 個，含 `_cols` 版），加上 `dmnorm_rows`。`dist_spec.R` 是 BUGS 名稱到標準參數的對照，不另外列。
- golden 次數：讀 `checks/golden/registry.csv` 的 `torch_dens` 欄，計算用到該密度的案例數（一案只算一次），436 案。
- Mplus 類別：同一份 registry 的 `mplus` 欄，交叉表取前幾名。類別定義見 research_T1.md §4。golden 沒用到的，依 research_T1.md §4 的表推定，標「推定」。
- R torch：`distr_*` 只有 8 個（已驗證）：bernoulli、categorical、chi2、gamma、mixture_same_family、multivariate_normal、normal、poisson。
- PyTorch 2.12（已驗證，`torch.distributions`）：Bernoulli、Beta、Binomial、Categorical、Cauchy、Chi2、Dirichlet、Exponential、Gamma、HalfNormal、InverseGamma、Laplace、LKJCholesky、LogNormal、MultivariateNormal、NegativeBinomial、Normal、Poisson、StudentT、Uniform、VonMises、Weibull、Wishart 等。
  - **沒有** Logistic、序位、PCM、零膨脹、SHASH、非對稱 Laplace、逆 Wishart。
- autograd：`taskJ/special_ad.R`、`.log`，對每個特殊函數比較一階與二階 autograd 和中央差分。
  - 結果見 §2.3。
  - 「元素」表示只用 + − × ÷ exp log 等基本運算。這些在 torch 都能做任意階導數，這是 autograd 的一般性質，所以沒有逐一測。
- 設計上，jaba.torch 的分配寫成 log 密度函數，不用 `distr_*` 物件（design.md §0）。所以「R torch 有沒有」只代表有沒有現成的參考實作可以對答案。

### 2.2 對照表

| 函數 | golden 案數 | Mplus 類別（案數） | R torch distr_ | PyTorch | 需要的特殊函數 | autograd 一階／二階 | 優先 |
|---|---|---|---|---|---|---|---|
| dnorm | 335 | 其他 122、M2 84、MOD 82、M14 16、M1 11 | normal | Normal | 無（元素） | ✓／✓ | **P1** |
| dbern_logit | 143 | M2 77、其他 28、M8 12、MOD 9、M14 8 | bernoulli（logits） | Bernoulli(logits) | log_sigmoid（softplus） | ✓／✓ | **P1**（T1 已有） |
| dgamma | 27 | 其他 27（多為先驗） | gamma | Gamma | lgamma(shape) | ✓／✓ | P2 |
| dpois | 26 | 其他 25、M8 1 | poisson | Poisson | lgamma(x + 1)，只用到資料，是常數 | ✓／✓ | P2 |
| dbern | 13 | M8 8、其他 5 | bernoulli（probs） | Bernoulli | log、log1p；xlogy 可避免 0 × log 0 | ✓／✓ | **P1**（LCA） |
| dmnorm_rows | 12 | M1 11、M8 1 | multivariate_normal | MultivariateNormal | Cholesky、logdet | ✓／✓ | **P1** |
| dpois_log | 12 | 其他 9、M2 2、M16 1 | — | Poisson | 同 dpois | ✓／✓ | P2 |
| dunif | 12 | 其他 10、M14 2 | — | Uniform | 無 | ✓／✓ | P2（先驗） |
| dordlogit_cols | 10 | 其他 6、M2 3、M5 1 | — | 無 | logaddexp；log1mexp 要分段（見 §2.3） | ✓／✓ | **P1**（GRM） |
| dbin_logit | 9 | 其他 9 | — | Binomial(logits) | softplus；lchoose 是常數 | ✓／✓ | P3 |
| dexp | 7 | 其他 7 | — | Exponential | 無 | ✓／✓ | P2（先驗） |
| dlogis | 6 | 其他 5、M16 1 | — | 無（要用 TransformedDistribution） | softplus | ✓／✓ | P3 |
| dshash | 4 | M16 2、M2 1、其他 1 | — | 無 | asinh、sinh | ✓／✓ | P3 |
| dbern_probit | 3 | 其他 3（推定 M2、M5 的 probit） | — | 無 | **special_log_ndtr**（未匯出） | ✓／✓（−30 時二階相對誤差 1.8e-7） | **P1**（Mplus 類別的 probit） |
| dbeta | 3 | 其他 3 | — | Beta | lgamma | ✓／✓ | P2（先驗） |
| dbin | 3 | 其他 3 | — | Binomial | lgamma（常數） | ✓／✓ | P3 |
| dnegbin | 3 | 其他 3 | — | NegativeBinomial | lgamma(x + size) | ✓／✓ | P3 |
| dwish | 3 | M1 3 | — | Wishart | mvlgamma、Cholesky、logdet、solve | ✓／✓ | P4（矩陣先驗，逐列迴圈） |
| dald | 2 | 其他 2 | — | 無（Laplace 只有對稱的） | abs（在 x = mu 不可微，二階為 0） | ✓／✓（離開 0 時） | P4 |
| dbern_cloglog | 2 | 其他 2（推定 M16 離散時間存活） | — | 無 | log1mexp（要分段） | ✓／✓ | P3 |
| ddirch | 2 | 其他 2 | — | Dirichlet | lgamma | ✓／✓ | P4（simplex，逐列迴圈） |
| dinvgamma | 2 | 其他 2 | — | InverseGamma | lgamma | ✓／✓ | P2（先驗） |
| dlnorm | 2 | M16 1、其他 1 | — | LogNormal | 無 | ✓／✓ | P2 |
| dloglik | 2 | 其他 2 | — | — | 無（直接回傳 ll） | ✓／✓ | **P1**（零成本） |
| dordprobit_cols | 2 | 其他 2（推定 M2、M5） | — | 無 | log_ndtr；log(Φ(a) − Φ(b)) 要穩定寫法 | ✓／✓ | **P1** |
| dpc_sd | 2 | M2 2 | — | 無（就是指數） | 無 | ✓／✓ | P2（先驗） |
| dpcm_cols | 2 | M2 2 | — | 無 | logsumexp | ✓／✓ | **P1**（GPCM） |
| dt | 2 | 其他 2 | — | StudentT | lgamma(df) | ✓／✓ | P2 |
| dweib | 2 | M16 1、其他 1 | — | Weibull | 無 | ✓／✓ | P3（存活） |
| dcatlogit_cols | 1 | M2 1 | categorical（logits） | Categorical(logits) | logsumexp | ✓／✓ | **P1**（NRM、多項 logit） |
| dflat | 1 | 其他 1 | — | — | 無 | — | P2（先驗，零成本） |
| dmnorm | 1 | M1 1 | multivariate_normal | MultivariateNormal | Cholesky、logdet | ✓／✓ | **P1** |
| dtppcm_cols | 1 | M2 1 | — | 無 | logsumexp | ✓／✓ | **P1**（T1 已有） |
| dzipois | 1 | 其他 1（推定 M12 的 ZIP） | — | 無 | logaddexp、lgamma（常數） | ✓／✓ | P3 |
| dreadonly | 1 | 其他 1 | — | — | 不在 a5f2cd6 的 densities.R 裡，推論是掃描標籤 | — | 查明 |
| dcat | 0 | 推定 M8（LCA 機率參數） | categorical（probs） | Categorical | log、平滑正值的 log | ✓／✓ | **P1** |
| dordlogit、dordprobit、dpcm、dtppcm、dcatlogit（逐列版） | 0 | 推定 M2 | — | 無 | 同 `_cols` 版 | ✓／✓ | 跟著 `_cols` 版，不另做 |
| dcat_sum_one | 0 | — | — | — | 無 | ✓／✓ | P4 |
| dbin_probit、dbin_cloglog | 0 | — | — | 無 | log_ndtr、log1mexp | ✓／✓ | P3 |
| dpc_prec | 0 | — | — | 無 | 無 | ✓／✓ | P2（先驗） |
| dhalfflat | 0 | — | — | — | 無 | — | P2 |
| dinvwish | 0 | 推定 M1 先驗 | — | 無 | mvlgamma、Cholesky、solve | ✓／✓ | P4 |

說明：

- 案數是「用到這個密度的 golden 案」，一案可以用好幾個密度。golden 是測試組，不是使用頻率（torch-limits.md 已注明）。
- half_normal 在 IR 裡是 `T(dnorm, 0, Inf)`。截斷界限是常數時，正規化常數也是常數，所以不需要 CDF。界限含參數時，需要 §2.4 的 CDF。

### 2.3 特殊函數的 autograd（已驗證，`taskJ/special_ad.log`）

- 一階與二階都通過，相對誤差 ≤ 2e-7，大多 ≤ 1e-9：
  - lgamma、digamma、polygamma(1)、mvlgamma。
  - special_log_ndtr：在 −1 和 −30 都過，−30 時二階相對誤差 1.8e-7。
  - special_ndtr、special_ndtri。
  - logaddexp、logsumexp、logsigmoid、asinh/sinh、erfc、special_xlogy、special_i0e、igamma 對 x 的導數。
  - Cholesky 加 logdet：要用 `$sum() * 2`，不能寫 `2 * $sum()`，後者會變成單精度，這是 prep §1.3 記過的陷阱，這次又踩到一次。
- 不能微分：
  - **igamma、special_gammainc 對形狀參數**：「the derivative for 'igamma: input' is not implemented」。PyTorch 2.12 一樣，`Gamma.cdf` 對 shape 的導數也報這個錯（已驗證）。
  - **special_zeta**：「derivative for 'zeta' is not implemented」。jaba 用不到。
- 不存在：
  - 不完全 beta：PyTorch 的 `Beta.cdf` 報 NotImplementedError。
  - log1mexp：要自己分段寫，x 接近 0 和 x 很負時各用一種式子。實測 `log(-expm1(x))` 在 x = −50 時失去精度（給 0），`log1p(-exp(x))` 在 x = −1e-20 時變成 −Inf。
- **匯出**：
  - `torch_special_log_ndtr`、`torch_special_gammainc`、`torch_igamma`、`torch_xlogy` 都不在 `getNamespaceExports("torch")` 裡。
  - 要用 `getFromNamespace("torch_special_log_ndtr", "torch")`，或張量方法（`x$igamma()`、`x$xlogy()` 可以；`x$special_log_ndtr()` 不行）。
  - 這會在 R CMD check 產生 `:::` 的 NOTE。建議包一層內部函數，集中在一個檔案裡處理。

### 2.4 CDF（設限與截斷；golden 有 12 案）

| 分配 | 特殊函數 | 對參數的 autograd | 結論 |
|---|---|---|---|
| 常態、對數常態 | ndtr、log_ndtr | ✓／✓ | 照做 |
| logistic | logsigmoid | ✓／✓ | 照做 |
| 指數、Weibull | 封閉式 | ✓／✓ | 照做 |
| Poisson | gammaincc(k + 1, λ)，λ 是第二個引數 | ✓（對 x 的導數可以） | 照做（推論：依 igamma 對 x 可微推得，沒單獨測 gammaincc） |
| gamma | gammainc(shape, x / scale) | 對 scale ✓，對 **shape ✗** | 自訂 `autograd_function`，形狀參數的導數用級數或數值微分；或退回 RTMB |
| beta、t、負二項 | betainc | **函數不存在** | 退回 RTMB，或之後自己寫 |

### 2.5 建議的優先順序（T3a）

- **P1**：心理計量的測量模式本體，13 個。
  - dnorm、dbern_logit、dbern、dcat、dordlogit_cols、dordprobit_cols、dbern_probit、dpcm_cols、dtppcm_cols、dcatlogit_cols、dmnorm、dmnorm_rows、dloglik。
  - 涵蓋 M1、M2、M5、M8、M9 的 golden 案。特殊函數只需要 log_ndtr，還有自己寫的 log1mexp 與「log(F(a) − F(b))」穩定版。
- **P2**：ELGM 的先驗（bayes = TRUE 一定會用到），加上計數與正值分配。
  - dgamma、dinvgamma、dexp、dbeta、dunif、dflat、dhalfflat、dpc_sd、dpc_prec、dlnorm、dt、dpois、dpois_log。
  - 全部只用 lgamma 或基本運算，工程量小。
- **P3**：GLM 族與存活。
  - dbin 系列、dnegbin、dzipois、dlogis、dweib、dshash、cloglog 系列。
  - 外加 §2.4 中照做的那幾個 CDF。
- **P4**：矩陣與 simplex 先驗（dwish、dinvwish、ddirch、dcat_sum_one）、dald，以及 gamma、beta 的 CDF。這些都可以先退回 RTMB。

## 3. 給協調者的備註

- torch-limits.md §4 有兩處要改：
  1. 「`torch_special_*` 有匯出」→ 沒有匯出，只能在命名空間內取用。
  2. 「gammainc 對形狀參數沒測，推測和 igamma 相同」→ 已測，確實不行。
- jaba 的分位數對調屬於 jaba 本身的錯，不是 jaba.torch 的問題。要不要回報給 jaba，請協調者決定。
