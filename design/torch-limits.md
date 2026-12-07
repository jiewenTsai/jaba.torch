# torch 算不了或還不能算的東西（2026-12-07）

依據：
- jaba golden 全套 434 個模式的 torch 掃描（E50，`lab/research/s2/scan_golden.csv`）。
- Laplace 層結構清點（E51，`lab/research/audit/`）。
- jaba 原始碼搜尋。
- R torch 0.17.0 的特殊函數探針（`lab/jaba_torch/probe_special*.log`）。

golden 是測試組，不是使用頻率。「影響」欄是依心理計量常見用法判斷的。

## 1. 三類

1. 結構上算不了，留在 jaba（RTMB）：
   - 大型交叉稀疏 Laplace（C3）。
   - tmbstan。
   - TMB 專屬工具。
2. 算得了但慢：
   - 逐列迴圈。
   - 消費級 GPU 上的 float64。
3. 還沒補，是工程量：
   - 邊際化、多變量常態、設限 CDF、序位切點、其他密度。
   - casewise 等自己錄磁帶的工具。

## 2. 模式

| 類別 | golden 裡的例子 | 對心理計量的影響 | torch |
|---|---|---|---|
| 大型交叉稀疏（C3） | VerbAgg 的 DIF 交叉寫法、CCREM 隨機題目斜率（人與題目都放 Laplace）。另有 ARMA 長鏈，非心理計量 | 小，都有三層寫法替代：θ 求積、題目 Laplace，成為 48 × 48 稠密塊（C2） | 原樣做不到（R torch 沒有稀疏 Cholesky）。箭頭結構可以另寫消去 |
| 邊際化，27 個 | LCA、DINA、混合 Rasch、潛在類別迴歸、缺失的類別預測變數、零膨脹 Poisson | 大，CDM 與潛在類別 | 補了就能做，用 logsumexp |
| 設限與截斷 CDF，12 個 | RT-IRT 時間上限右設限、Weibull 與對數常態存活、`T()` 截斷、half-t 先驗 | 中，作答時間模式 | 常態、logistic、指數、Weibull 容易。gamma、beta 難，見第 4 節 |
| 多變量常態、Wishart、LKJ，13 個 | 隨機截距加斜率（sleepstudy）、相關因子 CFA、`lkj_corr()` | 中，多維 IRT 與 CFA | 補了就能做，有 Cholesky |
| 依層遞迴，6 個 | 序位模式的預設切點（間距累加）、評分者截距（clmm） | 中，序位資料常見 | 補了就能做，用 cumsum |
| 逐列迴圈，12 個（2.8%） | ARMA、`ddirch` simplex、正定矩陣轉換、`jaba_register()` 自訂函數、`blavaan2bugs` CFA | 小 | 可照跑但可能很慢（推論，沒量）。也可以直接退回 RTMB |
| `[<-` 散佈，80 個 | 很多模式都有 | 不一定 | S2 已改成堆疊後 gather |

golden 用到的密度，括號是出現次數：
- dnorm 335、dbern_logit 143、dgamma 27、dpois 26。
- dbern 13、dmnorm_rows 12、dpois_log 12、dunif 12。
- dordlogit_cols 10、dbin_logit 9、dexp 7、dlogis 6、dshash 4。
- 其他各 1 到 3 個。

已在 torch 驗證過的模式：TPPCM、2PL 隨機題目、GRM 隨機 log_a（E50），TPPCM 從 jaba_model 一路算（T1）。

## 3. 估計法與工具

| 估計法或工具 | 原因 | 類別 |
|---|---|---|
| `jaba_mcmc(method = "stan")` | tmbstan 直接呼叫 TMB 的 C++ | 結構限制，留在 jaba |
| `checkConsistency`、`oneStepPredict` | RTMB 的工具，jaba 只在說明文件提到使用者可以自己呼叫（methods.R:173） | torch 物件不能用 |
| case-wise score、IPC、IPCR、分數檢定、sandwich、PBMI、巢狀 casewise | casewise.R、nested.R 自己錄 RTMB 磁帶 | 要重寫，工程量最大 |
| `jaba_latent()` 巢狀求積 | latent.R 自己錄磁帶 | 要重寫 |
| 變分估計 | vi.R 用 TMBad 稀疏 Hessian | 要重寫 |
| ML、SE、ELGM、AGHQ、EB、cut、SMI、SAM | 只用 fn、gr、par。SE 是對 gr 數值微分，jaba 刻意不呼叫 sdreport（jaba.R:1174） | 不受影響 |

## 4. R torch 0.17.0 特殊函數探針（子代理實測）

- `igamma`：
  - `torch_igamma` 不是匯出名稱，但張量方法 `a$igamma(x)` 可以用。
  - 對 x 微分可以。
  - 對 a（形狀參數）微分報錯「the derivative for 'igamma: input' is not implemented」。
  - 所以設限 gamma 的形狀參數拿不到 autograd 梯度，已確認。
- `torch_special_gammainc`、`torch_special_gammaincc`：對形狀參數不能微分，已實測（研究組 TE10，taskJ/special_ad.log）。PyTorch 2.12 也一樣。（更正 2026-12-07：原本寫「有匯出、沒測」。）
- 沒有不完全 beta（betainc）。截斷或設限 beta 要自己寫。
- lgamma 到三階、digamma 到二階、polygamma 都可以微分。lbeta 可以用 lgamma 組。
- R torch 0.17 的 110 個 `torch_special_*` 都沒有匯出，只能用 `getFromNamespace()` 取，R CMD check 會有 NOTE（研究組 TE10）。可以用、而且一階二階都能微分的有：log_ndtr、ndtr、ndtri、i0e、xlogy、logsumexp、logaddexp、lgamma、digamma、polygamma、mvlgamma。（更正 2026-12-07：原本說 log_ndtr、i0e 有匯出，也說沒有 xlogy。）
- 沒有 `torch_xlogy`。
- 其他已知：R torch 沒有 vmap、jacfwd、hessian，也沒有稀疏 Cholesky（E43、D07）。

## 5. 補的優先順序（建議）

1. 邊際化：LCA、CDM。
2. case-wise score：分數檢定、IPCR、sandwich。
3. 多變量常態與序位切點。
4. 設限 CDF。gamma 和 beta 最後做，或退回 RTMB。
5. 逐列迴圈：不做，退回 RTMB。
