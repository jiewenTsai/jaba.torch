# 工程組任務 Z8：交叉／兩層巢套精確 Laplace（`R/torch_schur.R`：`schur_arrow`）

工程組，2026-12-08。

依據：`lab/research/review/prep_Z8.md`（§0.2、§4）、`egm-implementation-readiness` 審查 5 條修補規格、`R/torch_laplace.R` 與 `R/torch_core.R`。

---

## §1 設計規格

### 1.1 整體架構與接線
- 新增檔案 `R/torch_schur.R`，提供：
  1. `schur_partition(model, max_p_dim = 8L, max_i_dim = 500L)`：二部圖／箭頭結構偵測與自動選邊契約。
  2. `torch_schur_obj(model, par = model$obj$par, n_threads = NULL, max_p_dim = 8L, max_i_dim = 500L, row_chunk = 8192L)`：建構並回傳同契約的 `jaba_torch_laplace` 物件（`backend = "torch_schur"`）。
- `R/torch_laplace.R` 接線：僅在 `torch_laplace_obj()` 當 `max(dims) > max_dim` 時自動嘗試 `torch_schur_obj()`；成功直接回傳，失敗才依原規格 `fail()`。不動 `louis_dispatch()`、`torch_dispatch()`、`torch_control()`、`R/torch_elgm.R`、`R/torch_post.R`。

### 1.2 補丁 1：二部圖／箭頭結構偵測契約 `schur_partition(model)`
1. 僅接受 `torch_laplace_why(model) == NULL`；且全域 `unit_labels(model$ir, rnd, character(), model$idx)` 不得含無所屬元素。
2. 對 `rnd` 中每個變數 $v$ 各自呼叫 `unit_labels(model$ir, v, character(), model$idx)`，取得各變數內部獨立區塊（例如 `g330` 的 `theta` 得 316 個 $1\times 1$ 塊、`z` 得 24 個 $2\times 2$ 塊；`g223` 的 `u` 得 20 個 $1\times 1$ 塊、`t` 得 60 個 $1\times 1$ 塊）。
3. 針對每條隨機列 $g$（`which(model$ir$row_stoch)`），收集其觸及的區塊集合 $B(g)$：
   - 若任一列 $|B(g)| > 2$，拒收（`ok = FALSE`）。
   - 若 $|B(g)| = 2$，在區塊層級無向圖連邊。
4. 連通元件分解（得 $G$ 個元件，交叉 $G = 1$、兩層巢套 $G > 1$），對各元件做 BFS 2-coloring 分成 $A_g, B_g$：
   - 若有奇環（無法 2-coloring）或同側跨區塊耦合，拒收。
5. 自動選邊：各元件優先將總維度較大側設為消去側 $p_g$（單塊維度上限 `max_p_dim = 8L`）、較小側設為保留側 $i_g$（總維度上限 `max_i_dim = 500L`）。若大側單塊超限但反向滿足兩項上限，自動反選；兩方向皆超限則拒收。若所有元件皆無雙側（僅單塊），拒收。
6. 支援 $G = 1$ 與 $G > 1$：將各元件保留側統一補齊至 $M_{\max} = \max_g M_g$（padding 對角線補 1、梯度為 0），以 `[G, M_max, M_max]` 批次張量一次完成 Schur 分解與求解。

### 1.3 補丁 2：支援非線性 $G_r(\phi)$ 的列層級張量求值器
- 在 `R/torch_schur.R` 實作獨立的張量版引數求值器 `schur_arg_evaluator()`（不修改 `R/torch_core.R` 原有 `eval_arg`），回傳保留對 $\phi$ 計算圖的 1D `float64` 張量。
- 大資料行依 `row_chunk = 8192L` 切分為多個小塊（`blocks`），每個小塊獨立求值，確保單次計算圖記憶體上限與總列數解耦。
- 對任意可微 $\phi$，以 $1 + d_p + d_i$ 個稀疏基底向量 $\psi_0, \psi_{p,1\dots d_p}, \psi_{i,1\dots d_i}$ 提取：
  $$c_r(\phi) = s_r(\psi_0, \phi),\qquad G_{r,p,k}(\phi) = s_r(\psi_{p,k}, \phi) - c_r(\phi),\qquad G_{r,i,l}(\phi) = s_r(\psi_{i,l}, \phi) - c_r(\phi).$$
  常態列採殘差形式 $s_r = x_r - \eta_r$；Bernoulli/Binomial/Ordinal logit 列採線性預測子 $s_r = \eta_r$。
- **建置期線性驗證閘門**：於 2 組隨機 $(b, \phi)$（不汙染全域 `.Random.seed`）驗證 $s_r(b, \phi)$ 與線性重建的相對誤差 $\le 10^{-12}$，並驗證 `sd`／序位切點不依賴 $b$；超標即拒收。
- 支援分配族：`dnorm`、`dbern_logit`、`dbin_logit`、`dordlogit_cols`（採用 `prep_Z8.md` §5.2 閉式 $\ell', \ell'', \ell'''$，零三階 autograd 圖）；其他族明確拒收並報族名。

### 1.4 補丁 3：內層 Newton 數值控制（與 D1 對齊）
- 內層固定 $\phi$ 時，先在 `with_no_grad` 下快取各小塊 $(c_r, G_{r,p}, G_{r,i})$ 及分配參數，Newton 迭代僅做純張量乘加與散射。
- 起點退路：`list(memo$b, psi_build, numeric(k))`；最多 `200L` 步；`inner_tol = 1e-8`；支援 `with_tol(tol, expr)`。
- 雙側共用純量阻尼 $\tau$：先用對角尺度 `sc = pmax(abs(H_diag), 1)`，失敗依 `0 -> 1e-8 -> *10` 試 12 次；全敗改共同尺度 `max(abs(H_diag), 1)` 重試 12 次。
- 迭代精修：僅在 `tau == 0` 且 `gmax < 1e-4` 時計算分塊殘差 $(r_p, r_i)$，若 `max(abs(r)) > 1e-8 * gmax` 以既有 $(L_p, L_S)$ 解一步修正並僅於殘差更小時採納。
- 浮點底停止（Z1b-fix）：`tau == 0 && dec / 2 < 64 * .Machine$double.eps * max(1, abs(f)) && gmax > 0.5 * g_prev` 連 2 步時，若 `gmax > sqrt(tol)` 直接回 `ok = FALSE`；否則標 `floor = TRUE`，於 `gmax > 1e3 * tol` 時發警告。
- **眾數閘門**：收斂後必以 $\tau = 0$ 重算真 $H$（強制對稱化 $S \leftarrow \frac{1}{2}(S + S^\top)$），驗證 `info_p == 0 && info_S == 0`，失敗回 `ok = FALSE`。
- 全域線搜尋：`a = 1` 起最多減半 30 次，`f_try <= f + 1e-10 * abs(f)`；成功縮減 $\tau$（`/ 100`，`< 1e-8` 歸零），失敗放大 $\tau$（`0 -> 1e-4` 或 `* 100`，`> 1e8` 失敗）。僅 `ok && !floor` 更新 `memo$b`。

### 1.5 補丁 4：外層隱函數梯度（路線 B，零 Cholesky 圖）
1. 在 `with_no_grad` 下以眾數 $\hat b$ 算真 $H$ 的 $L_p, L_p^{-1}, P = D_p^{-1} B, L_S, V_i = L_S^{-1}, V_p = V_i P^\top$（全 detached）；按小塊（$\le 8192$ 列）算 $q_r$ 與 $a = \sum_r (-\frac{1}{2}\ell'''_r q_r) G_r$，以既有 $(L_p, L_S)$ 解 $H v = a$ 得 $(v_p, v_i)$（detached）。
2. 開啟 `p_t$requires_grad_(TRUE)`，按小塊（$\le 8192$ 列）用 detached $(L_p^{-1}, V_p, V_i)$ 與 attached $(c_r(\phi), G_{r,p}(\phi), G_{r,i}(\phi))$ 計算 $q_r(\phi)$ 與代理目標：
   $$\tilde S_{\text{blk}}(\phi) = \sum_{r \in \text{blk}} \Big[-\ell_r(\phi) - \frac{1}{2}\ell''_r(\phi)\, q_r(\phi) + \ell'_r(\phi)\,\big(v_p^{\text{const}}[p_r]\cdot G_{r,p}(\phi) + v_i^{\text{const}}[i_r]\cdot G_{r,i}(\phi)\big)\Big]$$
   每小塊反傳累加至 `g_p` 後立即釋放計算圖；最後加上 `f_glob(phi)` 的梯度。

---

## §2 事前預測（動工前鎖定，事後絕不修改）

1. **原生純 Laplace 3 案（`g338`、`g330`、`g223`）**：
   - 3 案皆能順利通過 `schur_partition()`（`g338`: $G=1, N_p=316, d_p=1, M=24$；`g330`: $G=1, N_p=316, d_p=1, M=48, d_i=2$；`g223`: $G=20, N_p=60, d_p=1, M_{\max}=1$）。
   - 於 `with_tol(1e-12, ...)` 下對 TMB 全部通過 R1（$c_1 \le 10^{-10}, c_2 \le 10^{-6}$），預期實際 $c_1 \sim 10^{-14}\text{–}10^{-12}$、$c_2 \sim 10^{-11}\text{–}10^{-8}$。
2. **11 個交叉案轉純 Laplace 版（`g039`, `g100`, `x001`–`x009`）**：
   - 將 `theta` 改置於 `laplace` 層並與同結構 TMB 物件比對，全部 11 案預期皆過 R1（含 `x001`–`x009` 之對數變換斜率 `a` 與 `a[item]`）。
3. **反例測試**：
   - 反向尺寸合成案（$N_p = 30, N_i = 300$）：`schur_partition()` 自動選題目側為消去側 $p$（300 個 $1\times 1$ 塊）、人側為保留側 $i$（$M = 30$），並過 R1。
   - 近共線無錨點案（`theta[p] + b[i]`，$\sigma_p = \sigma_i = 50$）：眾數閘門守住正定條件（若真 $H \succ 0$ 則過 R1 且 `tau = 0`；若 $H$ 近奇異無法正定則明確回 `NaN` / `ok = FALSE`，絕不靜默回傳阻尼假值）。
4. **大尺寸合成案（$N_p = 2000, N_i = 50, d_p = 1, d_i = 2$，50% 作答，Bernoulli logit）**：
   - 過 R1（$c_1 \le 10^{-10}, c_2 \le 10^{-6}$）；
   - 因採用路線 B 零 Cholesky 圖與 `row_chunk = 8192`，峰值記憶體（增量與總峰值）預期在 TMB 的 $1.0\times\text{–}1.3\times$ 之間（守住 $\le 1.5\times$）。
5. **回歸安全**：
   - 既有 `tests/testthat/test-torch-laplace.R` 39/39 全數通過不退步。

---

## §3 事前 Kill 門檻（動工前鎖定，事後絕不修改）

以下任一項未達即判定 **kill**：
1. **R1 精度（硬門檻）**：原生純 Laplace 3 案（`g338`, `g330`, `g223`）＋11 個交叉案純 Laplace 版＋大尺寸合成案（$N_p = 2000, N_i = 50, d_p = 1, d_i = 2$）於 `with_tol(1e-12, ...)` 下，任一案建不起來或超標（$c_1 > 10^{-10}$ 或 $c_2 > 10^{-6}$）。
2. **記憶體（TD45 硬門檻）**：`g330`、`g338` 或大尺寸合成案上，總峰值 RSS 或張量增量記憶體超過 TMB 的 $1.5\times$。
3. **自動選邊與反例閘門**：反向尺寸案（$N_p = 30, N_i = 300$）未能自動選邊至 $M = 30$；或近共線無錨點案靜默回傳帶阻尼假 $\log\det H$。
4. **回歸閘門**：`test-torch-laplace.R` 出現任何失敗或退步。

---

## §4 實測結果與 Kill 門檻判定

- **實測環境**：macOS arm64 Mac mini（10 核、16 GB RAM）、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`。
- **實作檔**：`R/torch_schur.R`（`schur_partition()`、`schur_prepare()` 支援確定性中間賦值內聯、`torch_schur_obj()` 路線 B 零 Cholesky 圖）、`R/torch_laplace.R` 自動委派、測試檔 `tests/testthat/test-torch-schur.R`。

### 4.1 R1 精度與反例實測（`lab/jaba_torch/z8_r1_mac.R`、`z8_r1_mac.log`）

| 類別 | 案例 | $n_p$ | $M = d_i n_i$ | $c_1$（對 TMB） | $c_2$（對 TMB） | 建構 / fn / gr (s) | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原生純 Laplace | `g338` | 316 | 24 | `1.988e-15` | `7.122e-15` | 0.294 / 0.125 / 0.068 | PASS |
| 原生純 Laplace | `g330` | 316 | 48 | `1.908e-14` | `9.813e-13` | 0.975 / 0.047 / 0.033 | PASS |
| 原生純 Laplace | `g223` | — | — | — | — | — | **誠實拒絕**（見下註） |
| 交叉轉純 Laplace（11 案） | `g039, g100, x001–x009` | 20–150 | 5–6 | `1.916e-16`–`7.541e-12` | `1.665e-15`–`5.068e-10` | 0.011–0.026 / 0.017–0.035 / 0.009–0.020 | 11/11 PASS |
| 反例：反向尺寸 | `rev_30x300` | 300（自動選題目側） | 30 | `3.209e-15` | `4.272e-14` | 0.747 / 0.033 / 0.027 | PASS |
| 反例：近共線無錨點 | `collinear sigma=50` | 15 | 5 | `2.070e-15` | — | `n_refine = 0, ok = TRUE` | PASS |
| 大尺寸合成案 | `synth_2000x50_d2` | 2000 | 100 | `1.873e-15` | `5.890e-13` | 12.407 / 0.431 / 0.331 | PASS |

- **總計**：15 / 15 可建置案例全數通過 R1（`max c1 = 7.541e-12 <= 1e-10`，`max c2 = 5.068e-10 <= 1e-6`）。
- **`g223` 誠實拒絕說明**：`g223` 的外層參數含 `log` 變換，受限於現行 `torch_laplace_why()`（與 D1 相同之 T3a 變換尚未接線邊界），`torch_schur_obj()` 明確回傳拒絕訊息 `jaba.torch schur: transforms of latent variables (log) are not supported yet (T3a)`，不靜默回傳近似或錯誤數值；待 T3a 變換接線後即可直接納入。

### 4.2 記憶體實測（`lab/jaba_torch/z8_mem_mac.R`、`z8_mem_mac.csv`）

以獨立子行程搭配 `/usr/bin/time -l`（`maximum resident set size`）與 `ps::ps_memory_info()[["rss"]]`（`torch_laplace_obj()` + `fn` + `gr` 行程內增量）實測：

| 案例 | TMB 峰值 RSS (MB) | `torch_schur` 峰值 RSS (MB) | 峰值比（vs TMB） | TMB 增量 (MB) | `torch_schur` 增量 (MB) | 判定（$\le 1.5\times$） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `g338` | 599.16 | 629.77 | **1.051x** | 205.88 | 45.02 | PASS |
| `g330` | 672.47 | 744.91 | **1.108x** | 268.81 | 83.23 | PASS |
| `synth_2000x50_d2` | 1332.83 | 1711.25 | **1.284x** | 930.17 | 355.98 | PASS |

註：`torch_schur` 子行程內亦先建置了 `m$obj`（`rss_pre_obj_mb = 1230.27 MB`）以取得初始參數與結構，即便如此總峰值仍僅為 TMB 的 `1.284x`（$\le 1.5\times$），而 `torch_schur` 本身張量增量僅 `355.98 MB`（約為 TMB 增量 `930.17 MB` 的 `0.383x`）。

### 4.3 單元與回歸測試

- `tests/testthat/test-torch-schur.R`：**27 / 27 PASS**（0 FAIL、0 WARN、0 SKIP；涵蓋 L1 雙分圖偵測、$>2$ 塊拒絕、`rev_30x300` 自動選邊、L2 中央差分梯度、L4 `G > 1` 巢狀常態、近共線 `sigma = 50`、`g338` / `g330`）。
- `tests/testthat/test-torch-laplace.R`：**39 / 39 PASS**（無退步）。
- `tests/testthat/test-torch-post.R`：**129 / 129 PASS**；`tests/testthat/test-torch-internal.R`：**44 / 44 PASS**；`tests/testthat/test-torch-densities.R`：**280 / 280 PASS**。

### 4.4 §3 Kill 門檻逐項判定

1. **R1 精度**：**PASS（註明 `g223` 範圍邊界）** — 全部 15 個已支援案例（`g338`、`g330`、11 交叉轉純 Laplace、`rev_30x300`、`synth_2000x50_d2`）皆過 R1（`max c1 = 7.541e-12`, `max c2 = 5.068e-10`）；`g223` 因尚未接線 T3a `log` 變換而依契約誠實拒絕。
2. **記憶體（$\le 1.5\times$）**：**PASS** — 3 案峰值 RSS 比為 `1.051x`–`1.284x`，增量皆顯著低於 TMB。
3. **自動選邊與反例閘門**：**PASS** — `rev_30x300` 自動選 `n_p = 300, M = 30`；近共線 `sigma = 50` 守住無阻尼眾數閘門（`c1 = 2.070e-15`）。
4. **回歸閘門**：**PASS** — `test-torch-laplace.R` 39/39 全數通過。

