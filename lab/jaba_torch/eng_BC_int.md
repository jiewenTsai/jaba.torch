# 工程組紀錄：Phase 5 — 招牌菜 B+C 正式整合（`eng_BC_int.md`）

工程組，2026-12-08。

> 本文件 §1–§3 於動手修改任何 `R/`、`NAMESPACE` 與 `tests/` 程式碼之前寫定並鎖定，事後絕不修改；實測結果寫於 §4。

---

## §1 設計（Design）

### 1.1 支柱一：三引擎免費三階修正 `env$tmc_shift(p)` 與 `jaba_post(..., tmc = TRUE)`
- **理論依據（Chok 2026）**：對 Laplace 近似後驗 $\mathcal{N}(\hat z, H^{-1})$，免費三階平均修正為
  $$\delta_{\mathrm{TMC}} = -v = -H^{-1} \nabla_z \!\left(\tfrac{1}{2} \log \det H\right),$$
  其中 $\nabla_z (\tfrac{1}{2} \log \det H)_j = \sum_r \left(-\tfrac{1}{2} \ell_r''' q_r\right) G_{rj}$，$q_r = G_r^\top H^{-1} G_r$。
- **三引擎統一介面**：於 `torch_elgm_obj()`、`torch_laplace_obj()`、`torch_schur_obj()` 的 `env` 新增 `tmc_shift(p = par)`，回傳 `list(shift = <length-k numeric>, sd = <length-k numeric or NULL>)`：
  - `R/torch_elgm.R`：以 `with_no_grad()` 重用 `grad_closed()` 的閉式 `d3 * qr * (-0.5) * pb$gt` 與 `hinv`，透過 `bd$e_mat` 映回長度 `k` 向量，同時回傳 `sd = sqrt(pmax(diag(hinv), 1e-12))`。
  - `R/torch_laplace.R`：對每個 chunk 計算 `half_ld` 對 `ev$b_t` 的一階梯度 `a`，解 `w_g = H_g^{-1} a_g` 並回傳 `-w` 與 `sd`。
  - `R/torch_schur.R`：以 `with_no_grad()` 重用 `gr()` 第一階段的 `schur_solve(st$fac, st$ev$b, ap_acc, ai_acc)` 求得 `(v_p, v_i)`，映回長度 `k` 向量並回傳 `-v_vec`。
- **`jaba_post(fit, include_latent = FALSE, tmc = FALSE, eta = NULL)`（`R/torch_post.R`）**：
  - `tmc = TRUE` 時要求 `include_latent = TRUE` 且須為 `torch` 後端（`is.function(obj_use$env$tmc_shift)`）；若為 TMB 後端則明確報錯拒絕。
  - 對每個外層節點 `phi_g` 將 `tm$shift` 加到 `psi_locs`，並優先使用 `tm$sd` 更新 `psi_scales`。

### 1.2 支柱二：確定性 `cut(mode = "deterministic")`（`R/cut.R` + `R/torch_post.R`）
- 於 `cut_args` 新增 `"mode"`（預設 `"mc"`，支援 `"mc"` 與 `"deterministic"`）。
- `cut_bayes_deterministic()`：
  1. 以 ELGM 配適模組 1（`fit1`），取出 `fit1$nodes_and_weights` 之格點 `phi_nodes`（$G \times d_1$）與正規化帶號權重 `w1`（要求 $G \ge 2$）。
  2. 對每個格點 $g = 1,\dots,G$，暖啟動配適模組 2（`fit2_g`），紀錄條件平均 `cond_mean[g, ]`、條件標準差 `cond_sd[g, ]` 與對數邊際概似 `log_ml_2[g]`。
  3. 零 MC 雜訊：透過 `jaba_latent_marginal`（全正權重）或 `jaba_signed_mixture`（含負權重）嚴格解析合成模組 2 參數的邊際 `mean`、`sd`、`q025`、`q500`、`q975` 與 `between_share`，並計算 `summary_orig` 與選配 `feedback = TRUE` 比較表。
  4. 回傳 `jaba_cut_bayes`（`modular$method = "cut_elgm_deterministic"`）。
- `jaba_post(fit)` 支援 `jaba_cut_bayes`（`cut_elgm_deterministic`），轉為 `jaba_posterior` 物件。

### 1.3 支柱三：SMI $\eta \in [0, 1]$ 連續路徑 `jaba_smi()`（`R/torch_smi.R` + `NAMESPACE`）
- `jaba_smi(fit, eta = c(0, 0.25, 0.5, 0.75, 1))` 接收 `cut_elgm_deterministic` 之 `jaba_cut_bayes` 物件。
- 對每個 $\eta \in [0, 1]$，於對數空間計算調溫權重：
  $$\log |w_g(\eta)| = \log |w_{1,g}| + \eta \cdot \log p_2(Y_2 \mid \psi_g), \quad \operatorname{sign}(w_g(\eta)) = \operatorname{sign}(w_{1,g}),$$
  正規化使 $\sum_g w_g(\eta) = 1$，並計算 `ess = (sum(|w|))^2 / sum(w^2)` 與 `ess_ratio = ess / G`。
- 以同一組 `jaba_latent_marginal`／`jaba_signed_mixture` 計算各 $\eta$ 下模組 2 參數與模組 1 $\psi$ 之邊際平均、SD 與分位數。
- 支援 `print.jaba_smi()` 與 `jaba_post(smi_fit, eta = ...)`。
- 更新 `NAMESPACE` 匯出 `jaba_post`、`jaba_smi`、`S3method(print,jaba_smi)`、`S3method(as.matrix,jaba_posterior)`。

---

## §2 事前預測（鎖定，事後不改）

1. **K-BC-1（TMC 三引擎一致性）**：`torch_elgm_obj`、`torch_laplace_obj`、`torch_schur_obj` 之 `env$tmc_shift(p)` 彼此差 `<= 1e-8`，對有限差分 `-H^{-1} ∇_z (½ log det H)` 差 `<= 1e-6`。
2. **K-BC-2（`jaba_post(..., include_latent = TRUE, tmc = TRUE)`）**：二元 2PL `jaba_model()` 上，`tmc = TRUE` 使潛在平均對 `stats::integrate()` 之 MAE 較 `tmc = FALSE` 降低 `>= 50%`；TMB 後端傳入 `tmc = TRUE` 明確報錯拒絕。
3. **K-BC-3（確定性 `cut(mode = "deterministic")`）**：常態玩具模式（`test-l4-cut.R:148`，精確值 `beta = 0.52171, sd = 0.15970`）兩次獨立執行結果完全一致（零 MC 雜訊），`beta_mean` 誤差 `< 1e-3`，`beta_sd` 相對誤差 `< 0.01`；`jaba_post(fit)` 與 `fit$summary` 差 `<= 1e-10`。
4. **K-BC-4（`jaba_smi()` $\eta \in [0, 1]$ 路徑）**：`eta = 0` 與確定性 `cut` 差 `<= 1e-12`；當兩模組共用參數化且 `ess_ratio` 健康時，`eta = 1` 與聯合 `jaba_elgm()` 差 `<= 1e-3`；衝突玩具下隨 $\eta$ 單調平滑移動；非法 `eta` 或非確定性 `cut` 明確報錯拒絕。
5. **K-BC-5（零回歸）**：全部既有 `testthat` 套件與新增 `test-torch-bc-int.R` 全數 **0 FAIL, 0 ERR**。

---

## §3 Kill 門檻（事前鎖定，事後不改）

| 編號 | 檢查項目 | Kill 門檻（觸發任一即判 FAIL） |
|---|---|---|
| K-BC-1 | 三引擎 `tmc_shift(p)` 一致性與有限差分 | 引擎間差 `> 1e-8` 或對有限差分 `> 1e-6` |
| K-BC-2 | `jaba_post(..., include_latent = TRUE, tmc = TRUE)` | MAE 降幅 `< 50%` 或 TMB 後端未拒絕 |
| K-BC-3 | 確定性 `cut(mode = "deterministic")` | 非零 MC 雜訊、`\|Δmean\| >= 1e-3`、`\|Δsd\|/0.15970 >= 0.01` 或 `jaba_post` 差 `> 1e-10` |
| K-BC-4 | `jaba_smi()` $\eta \in [0, 1]$ 路徑 | `eta = 0` 差 `> 1e-12`、`eta = 1` 差 `> 1e-3`、非單調或非法輸入未拒絕 |
| K-BC-5 | 既有與新增 `testthat` 套件 | 任一套件出現 `FAIL > 0` 或 `ERR > 0` |

---

## §4 實測結果（已驗證，2026-12-08）

全部驗證均於 Mac mini（arm64、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`RTMB 2.0`）單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`）下實跑完成。

### 4.1 `bc_int_verify_mac.R`（`K-BC-1` .. `K-BC-4`）
- **K-BC-1（三引擎 `env$tmc_shift(p)`）**：
  - 2PL（$U=20, J=4$）：`torch_elgm` vs `torch_laplace`（D1）差 `4.857e-17 <= 1e-8`；`torch_elgm` vs 有限差分 `-H^{-1} ∇_z (½ log det H)` 差 `2.021e-11 <= 1e-6`。
  - 交叉隨機效應（$N_p=12, N_i=5$）：`torch_schur` vs `torch_laplace` 差 `0.000e+00 <= 1e-8`。
- **K-BC-2（`jaba_post(..., include_latent = TRUE, tmc = TRUE)`）**：
  - 2PL（$U=60, J=4$）：潛在平均對 `stats::integrate()` 之 MAE 由 `0.082095`（`tmc = FALSE`）降至 **`0.006226`**（`tmc = TRUE`，降低 **92.4%**，門檻 `>= 50%`）。
  - TMB 後端傳入 `tmc = TRUE` 誠實拒絕（`tmb_reject = TRUE`）。
- **K-BC-3（確定性 `cut(mode = "deterministic")`）**：
  - 常態玩具（$n=50, J=4$，`k=3, grid="sparse"`）：兩次獨立執行差 `d_rep = 7.633e-15 <= 1e-8`（零 MC 雜訊）；`beta = 0.521710`（誤差 `4.647e-07 < 1e-3`）、`sd = 0.159699`（相對誤差 `7.684e-06 < 0.01`）；`jaba_post(fc_a)` 與 `fc_a$summary` 差 `0.000e+00 <= 1e-10`。
- **K-BC-4（`jaba_smi()` $\eta \in [0, 1]$ 路徑）**：
  - `eta = 0` 與確定性 `cut` 差 `1.735e-18 <= 1e-12`。
  - `eta = 1`：`beta = 0.521710`（`sd = 0.159699`）對聯合 `jaba_elgm()` `beta = 0.521710`（`sd = 0.159699`），`ess_ratio = 0.087`。
  - `jaba_post(smi, eta = 0.5)` 與 `smi$path` 差 `<= 1e-12`；非法 `eta = 1.5` 與 MC `cut` 皆誠實拒絕。

### 4.2 `testthat` 套件（`K-BC-5`）
- `test-torch-bc-int.R`：**25 / 25 PASS**
- `test-torch-ir-layer1.R`：**41 / 41 PASS**
- `test-torch-laplace.R`：**39 / 39 PASS**
- `test-torch-elgm.R`：**19 / 19 PASS**
- `test-torch-schur.R`：**27 / 27 PASS**
- `test-torch-t2a2.R`：**22 / 22 PASS**
- `test-torch-post.R`：**145 / 145 PASS**
- 合計：**318 / 318 PASS**（0 FAIL、0 ERR、0 SKIP）。

### 判定
**PASS** — 5/5 項 Kill 門檻全數未觸發，Phase 5（招牌菜 B+C 正式整合）完成並納入本機 commit。
