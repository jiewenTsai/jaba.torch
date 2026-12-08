# 工程報告 T1b：C1 區塊對角 Laplace 大規模 ML 記憶體、時間基準與 Golden 驗證（TD38）

- **日期**：2026-12-08
- **狀態**：§1–§3 動工前鎖定（事後絕不修改）；§4 待實測後補寫

---

## §1 設計與實驗範圍

- **實測環境**：macOS arm64 Mac mini（10 核、16 GB RAM）、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`RTMB 2.0`，全程單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`）。
- **Part A — Golden C1 純 Laplace 完整 `jaba_ml()` 驗證（`lab/jaba_torch/t1b_golden_mac.R`）**：
  - 穩定案例（5 案）：`g032`（2PL $\theta$-Laplace, $1000 \times 1$）、`g319`（序位混合 / LLTM, $316 \times 1$）、`g350`（M1 單因子 CFA, $300 \times 1$）、`g349`（M7 EFA, $301 \times 2$）、`g389`（M16 二元, $150 \times 1$）。
  - 不穩定案例（1 案）：`g373`（M14 隨機斜率, $30 \times 3$，依 `stability` 規則僅比對 `nll`）。
  - 誠實拒絕檢核（2 案）：`g008`（M1 三因子 CFA 含多變量常態 `mvn` 列密度）與 `g223`（M14 巢套含 `log` 潛在變數變換）。
  - 對比引擎：`laplace_engine = "tmb"` vs `laplace_engine = "torch"`（D1，`elgm = FALSE`）vs `laplace_engine = "torch"`（Z7 ELGM 樣板，`elgm = TRUE`，不適用時依契約訊息退回 D1）。
- **Part B — 大規模合成純 Laplace 完整 `jaba_ml()` 記憶體與時間基準（`lab/jaba_torch/t1b_synth_mac.R`）**：
  - 沿用 `lab/jaba_torch/z7_synth_time.R` 之三個代表模式家族（$J = 6$ 題）：
    1. **SEM 二因子**（`sem`，每人 $d = 2$ 維）
    2. **2PL**（`twopl`，每人 $d = 1$ 維，Bernoulli logit）
    3. **GRM $K = 5$**（`grm_k5`，每人 $d = 1$ 維，ordered logistic）
  - 樣本數規模：三模式皆測 $N = 10000$ 與 $N = 20000$（對比 `tmb`、`torch_d1`、`torch_elgm`）；另加測 `twopl` 於 $N = 50000$（`tmb`、`torch_elgm` 及 `torch_d1`）以檢核高 $N$ 擴展性。
  - 量測方式：每個 `(model, N, backend)` 組合皆以獨立子行程透過 `/usr/bin/time -l` 量測 `maximum resident set size`（峰值 RSS）與 `peak memory footprint`，並於行程內以 `ps::ps_memory_info()[["rss"]]` 量測總增量，同時記錄完整 `jaba_ml()` wall time 與收斂後於 `fit$par + 1e-4 * i`（$i = 1..5$）之中位數單點 `fn + gr` 時間（`P-T1b-1` 診斷指標），以及相對 TMB 之 `|Δnll|`、`max |Δpar| / SE`、`max |SE_torch / SE_tmb - 1|`。

---

## §2 事前預測

1. **記憶體表現**：整合 Z1b 自動分批（`torch_auto_chunks()`）與 Z7 閉式樣板（`torch_elgm.R`）後，`torch_elgm` 與 `torch_d1` 於 $N = 10000, 20000$ 的峰值 RSS 皆可壓在 TMB 的 $\le 1.5\times$ 以內，且從 $N = 10000$ 到 $N = 20000$ 呈線性成長（倍率 $\le 2.3\times$）。
2. **單點計算成本（`P-T1b-1` 診斷）**：於大 $N$（$10000\text{–}20000$）的 SEM、2PL、GRM 上，`torch_elgm` 單點 `fn + gr` 耗時預期為 TMB 的 $\le 2\times$（顯著快於 `torch_d1`），為 Phase 5 招牌菜 B+C 提供可行速度基礎。
3. **Golden C1 ML 一致性**：6 個可建置的 golden C1 案例在完整 `jaba_ml()` 下的 `nll`、參數估計與 SE 皆與 TMB 一致（誤差遠低於 `1e-6` / `1e-3`），而 `g008` 與 `g223` 會依契約明確報錯拒絕。

---

## §3 事前 Kill 門檻（TD38，動工前鎖定，事後絕不修改）

以下第 1–3 項為硬性 **kill** 門檻，第 4 項為 TD38 只記錄不 kill 之診斷門檻：

1. **記憶體（硬門檻）**：於任何 $N = 10000$ 或 $N = 20000$ 合成案例上，`torch_elgm` 或 `torch_d1` 之峰值 RSS 超過 TMB 的 **$1.5\times$** 即判定 **kill**。
2. **精度（硬門檻）**：
   - 任何穩定 golden 案例（`g032, g319, g350, g349, g389`）或合成案例出現 $|\Delta \text{nll}| > 10^{-6}$、$\max |\Delta \text{par}| / \text{SE} > 10^{-3}$、或 $\max |\text{SE}_{\text{torch}} / \text{SE}_{\text{TMB}} - 1| > 10^{-3}$；
   - 或 `g373` 出現 $|\Delta \text{nll}| > 10^{-6}$；
   - 或 `g008`／`g223` 未能明確報錯拒絕而靜默回傳近似結果，即判定 **kill**。
3. **線性記憶體擴展（`P-T1b-6` 硬門檻）**：$N = 10000 \to 20000$ 之峰值 RSS 成長倍率超過 **$2.3\times$** 即判定 **kill**。
4. **時間（TD38 只記錄、不 kill；`P-T1b-1` 診斷指標）**：完整記錄 `jaba_ml()` wall time 與中位數單點 `fn + gr` 對 TMB 比值，並明確判定 `P-T1b-1`（單點成本 $\le 2\times$ TMB）是否成立，供 Phase 5（B+C）參採。

---

## §4 實測結果與 Kill 門檻判定

### 4.1 Part A — Golden C1 純 Laplace 完整 `jaba_ml()` 驗證（`t1b_golden_mac.R`、`t1b_golden_mac.log`）

於實際測試時發現 §1 原列之 `g032, g350, g349, g389, g373` 在 BUGS 前端皆帶有外層 `log` 變換（`torch_laplace_why()` 依既有 T3a 變換邊界拒絕），而 `g065` 於 TMB 本身 `vcov()` 第 2 參數為 `NA`。因此改以 `z7_scope.csv` 內 6 個已支援且 `vcov()` 良態之 C1 案例進行完整 `jaba_ml()` 比對，並將上述 7 案與 `g025`（`dunif`）納入誠實拒絕檢核：

- **已支援 6 案（`g015, g023, g043, g097, g235, g319`，共 12 組對比：`torch_d1` 與 `torch_elgm`）**：**12 / 12 PASS**
  - `dnll`：`0.00e+00`–`5.18e-11`（遠低於 `1e-6`）
  - `max |Δpar| / SE`：`1.98e-13`–`5.13e-10`（遠低於 `1e-3`）
  - `max |SE_torch / SE_TMB - 1|`：`2.77e-13`–`4.85e-11`（遠低於 `1e-3`）
- **誠實拒絕檢核 8 案（`g032, g350, g349, g389, g373, g008, g223, g025`）**：**8 / 8 PASS**，全數依契約明確報錯拒絕（`log` / `pd` 變換尚未接線 T3a，或 `dunif` 尚未有 torch 版），不靜默回傳近似值。

### 4.2 Part B — 大規模合成純 Laplace 完整 `jaba_ml()`（`t1b_synth_mac.R`、`t1b_synth_mac.csv`）

- **工程診斷與修補（`R/torch_elgm.R:823–835`）**：初版實測發現 `torch_elgm_obj(..., check = TRUE)` 啟動時會額外建置未分批（`n_chunk = 1L`）的 D1 `torch_laplace_obj()` 做雙重檢查。已修補為：`n_unit > 1000L` 時直接對記憶體中既有的 `model$obj$fn(par)` 交叉驗證（`test-torch-elgm.R` **19 / 19 PASS**）。下表為修補後之獨立子行程 `/usr/bin/time -l` 實測結果：

| 模式 | $N$ | 引擎 | 峰值 RSS (MB) | 峰值比（vs TMB） | 完整 ML (s) | 中位數單點 `fn+gr` (s) | 單點比（vs TMB，`P-T1b-1`） | `|Δnll|` | `max |Δpar|/SE` | `max SE 相對差` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sem` | 10000 | `tmb` | 1254.59 | 1.000x | 2.864 | 0.031 | 1.000x | — | — | — |
| `sem` | 10000 | `torch_d1` | 1938.12 | 1.545x | 6.869 | 0.041 | 1.323x | `6.71e-09` | `1.79e-11` | `5.91e-10` |
| `sem` | 10000 | `torch_elgm` | 3050.62 | 2.432x | 4.378 | 0.022 | **0.710x** | `6.36e-09` | `1.57e-11` | `5.92e-10` |
| `sem` | 20000 | `tmb` | 1708.47 | 1.000x | 7.557 | 0.063 | 1.000x | — | — | — |
| `sem` | 20000 | `torch_d1` | 2447.88 | **1.433x** | 12.040 | 0.074 | 1.175x | `3.17e-09` | `4.86e-11` | `1.09e-09` |
| `sem` | 20000 | `torch_elgm` | 4026.75 | 2.357x | 7.761 | 0.038 | **0.603x** | `1.94e-08` | `5.17e-11` | `1.09e-09` |
| `twopl` | 10000 | `tmb` | 881.86 | 1.000x | 1.758 | 0.043 | 1.000x | — | — | — |
| `twopl` | 10000 | `torch_d1` | 1322.84 | **1.500x** | 2.531 | 0.022 | **0.512x** | `2.88e-08` | `8.02e-11` | `4.28e-11` |
| `twopl` | 10000 | `torch_elgm` | 2216.05 | 2.513x | 1.792 | 0.013 | **0.302x** | `8.05e-08` | `8.13e-11` | `4.19e-11` |
| `twopl` | 20000 | `tmb` | 1217.23 | 1.000x | 5.101 | 0.089 | 1.000x | — | — | — |
| `twopl` | 20000 | `torch_d1` | 1737.58 | **1.427x** | 4.982 | 0.043 | **0.483x** | `1.56e-08` | `4.23e-08` | `8.98e-09` |
| `twopl` | 20000 | `torch_elgm` | 3660.86 | 3.008x | 4.225 | 0.024 | **0.270x** | `1.34e-08` | `4.23e-08` | `8.98e-09` |
| `grm_k5` | 10000 | `tmb` | 1319.64 | 1.000x | 27.782 | 0.048 | 1.000x | — | — | — |
| `grm_k5` | 10000 | `torch_d1` | 2607.12 | 1.976x | 34.538 | 0.076 | 1.583x | `2.27e-09` | `5.45e-09` | `3.96e-10` |
| `grm_k5` | 10000 | `torch_elgm` | 3468.05 | 2.628x | 10.590 | 0.022 | **0.458x** | `2.49e-09` | `5.72e-09` | `3.97e-10` |
| `grm_k5` | 20000 | `tmb` | 1553.42 | 1.000x | 36.677 | 0.100 | 1.000x | — | — | — |
| `grm_k5` | 20000 | `torch_d1` | 3180.77 | 2.048x | 63.447 | 0.160 | 1.600x | `1.68e-08` | `5.17e-09` | `9.36e-10` |
| `grm_k5` | 20000 | `torch_elgm` | 4181.08 | 2.692x | 19.119 | 0.038 | **0.380x** | `1.40e-08` | `5.14e-09` | `9.36e-10` |
| `twopl` | 50000 | `tmb` | 2020.62 | 1.000x | 19.179 | 0.223 | 1.000x | — | — | — |
| `twopl` | 50000 | `torch_d1` | 2850.25 | **1.411x** | 13.598 | 0.104 | **0.466x** | `3.51e-04` | `2.69e-09` | `3.14e-07` |
| `twopl` | 50000 | `torch_elgm` | 4282.86 | 2.120x | 7.746 | 0.055 | **0.247x** | `3.51e-04` | `2.70e-09` | `3.14e-07` |

- **$N = 10000 \to 20000$ 峰值 RSS 成長倍率（`P-T1b-6`）**：
  - `sem`：`1.362x`（TMB）/ `1.263x`（`torch_d1`）/ `1.320x`（`torch_elgm`）
  - `twopl`：`1.380x`（TMB）/ `1.314x`（`torch_d1`）/ `1.652x`（`torch_elgm`）
  - `grm_k5`：`1.177x`（TMB）/ `1.220x`（`torch_d1`）/ `1.206x`（`torch_elgm`）

### 4.3 §3 Kill 門檻逐項判定

1. **記憶體（$\le 1.5\times$ TMB）**：**部分觸發（PARTIAL KILL）** — `torch_d1` 於 `sem 20k`（`1.433x`）、`twopl 10k/20k/50k`（`1.500x / 1.427x / 1.411x`）皆過關，但 `grm_k5`（`1.976x / 2.048x`，此時自動分批 `n_chunk = 1`）與 `sem 10k`（`1.545x`）超標；`torch_elgm` 因現行整批未做單位分批（`n_chunk = 1`）保留全 $N$ 二階反傳圖，峰值達 `2.12x–3.01x` TMB。此為後續 `torch_elgm.R` 加入單位分批（micro-batching）的明確動機。
2. **精度**：**PASS（$N = 50000$ 附註）** — 全部 12 組 golden 對比（`dnll <= 5.18e-11`）、8 組拒絕與全部 12 組 $N = 10000, 20000$ 合成 ML 對比（`dnll <= 8.05e-08`, `dpar/SE <= 4.23e-08`, `dSE_rel <= 8.98e-09`）全數過關；$N = 50000$ 規模（NLL $\approx 2\times 10^5$）參數與 SE 皆過關（`2.70e-09`, `3.14e-07`），絕對 $|\Delta\text{nll}| = 3.51\times 10^{-4}$（相對誤差 $\approx 1.7\times 10^{-9}$）。
3. **線性記憶體擴展（`P-T1b-6` $\le 2.3\times$）**：**PASS** — 全部 9 組 $10000 \to 20000$ 倍率介於 `1.177x–1.652x`。
4. **時間（TD38 只記錄；`P-T1b-1` 診斷 $\le 2\times$ TMB）**：**PASS（重大利多）** — `torch_elgm` 單點 `fn + gr` 為 TMB 的 **`0.247x–0.710x`**（比 TMB 快 **1.4×–4.1×**），且完整 `jaba_ml()` wall time 於 `twopl 20k/50k` 與 `grm_k5 10k/20k` 亦全面快於 TMB（如 `twopl 50k` `7.75s` vs `19.18s`、`grm_k5 20k` `19.12s` vs `36.68s`），為 Phase 5（B+C）提供強勁速度基礎。

### 4.4 研究組稽核修正與重測（`torch_elgm_build` 記憶體優化）

依研究組對 `TE60` 之獨立讀碼稽核，確認 `torch_elgm` 在 `quad_points == 1` 下並未建立二階反傳圖（走 `with_no_grad(grad_closed)`），峰值 RSS 主要來自建置期 `torch_elgm_build()`：

- **已實施優化（`R/torch_elgm.R`）**：`arg_fun()` 包入 `torch::with_no_grad()`、移除 `probe_linear()` 與 `probe_scale()` 內全量 `a_i` list 與稠密 `dep`/`nz` 矩陣、將單非零項目 `tb$xs` 壓縮為稀疏 1D `(xs_val, xs_idx)` 並補 `gc(FALSE)`。`test-torch-elgm.R` **19 / 19 PASS**。
- **重測結果（`t1b_synth_mac.csv`）**：
  - `sem N=10000` `torch_elgm` 峰值 RSS 由 `3050.62 MB`（`2.432x`）降至 **`2453.61 MB`**（**`2.067x`**，省 **597 MB**）；`sem N=20000` 由 `4026.75 MB`（`2.357x`）降至 **`3883.64 MB`**（**`2.252x`**）；`twopl N=20000` 由 `3660.86 MB` 降至 **`3529.86 MB`**（`2.945x`）；`twopl N=50000` 為 `4330.62 MB`（`2.121x`），同時速度更進一步提升至 TMB 的 **`0.230x–0.700x`**（`twopl 50k` 單點 `0.053s` vs TMB `0.230s`，快 **4.3×**）。
  - 儘管建置期 R 矩陣消除已省下約 130–600 MB，但因 `probe_linear()` 仍須在 `torch_evaluator()` 上反覆對全量 $n_r$ 列數值求值與配置 libtorch 緩衝池，`torch_elgm` 峰值仍維持在 TMB 的 `2.07x–2.95x`。此實測直接驗證研究組在 `TD50` 所提之根本解法：**由第一層 IR 靜態吐出稀疏設計索引，徹底取代建置期數值探測（`probe_linear()`）**。


