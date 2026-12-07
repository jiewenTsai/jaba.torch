# 任務 Z1b-fix：修 Z1b 稽核兩項 kill（浮點底上限＋警告、依分配族記憶體公式）

2026-12-08（Mac mini，R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、`TMB 1.9.23`，10 核、16 GB RAM）。
依據：[audit_Z1b.md](../research/review/audit_Z1b.md) §1、§2。§1 到 §3 在修改 `R/` 之前寫定並 commit；結果從 §4 起寫，預測不改。

## 1. 修改設計

### 1.1 浮點底停止加 `gmax <= sqrt(tol)` 上限與警告（`R/torch_laplace.R`、`R/torch_elgm.R`）

- 原因（`audit_Z1b.md` §1）：先前浮點底停止直接把單位標成停止，繞過 `gmax <= tol` 檢查，且回傳時對大 `gmax` 無任何警告。
- 修改：
  1. `R/torch_laplace.R` `inner_chunk()`：當 `newly`（連續兩輪停在浮點底）中任一單位 `gmax > sqrt(tol)` 時，不靜默接受為收斂，直接回傳 `list(ok = FALSE, why = "stalled at floating-point floor with large gradient")`，交由外層退回下一個起點或回傳 `NaN`。
  2. `R/torch_laplace.R` `inner()`：成功回傳（`st$ok`）但 `st$gmax > 1e3 * tol` 時，發出 `warning()` 點出 `max |g|` 與 `tol`。
  3. `R/torch_elgm.R` `newton()`：比照加入 `gmax > sqrt(tol)` 拒絕浮點底收斂（回 `NULL`）與 `st$gmax > 1e3 * tol` 警告。

### 1.2 依分配族重配記憶體估計公式與 macOS 預算讀取（`R/torch_core.R`）

- 原因（`audit_Z1b.md` §2）：`max(1000, 330 * W^2)` 把所有類別型密度混成同一條 `W^2` 公式，導致 GRM K=9 高估 1.53 倍、PCM K=5 高估 3.40 倍、SEM N 30000–50000 低估到 0.67 倍。
- 物理結構分析（推論）：
  - `dordlogit_cols`（GRM）：中間類別逐類算 `log(-expm1) - softplus - softplus`，圖大小隨 K 線性成長（約 `2100 * (K - 1)` B/列）。
  - `dpcm_cols`、`dcatlogit_cols`、`dtppcm_cols`（PCM／名目／TPPCM）：每類只累加一次並做單次 `logsumexp`，每列約 `700 * K` B/列（其中 `dtppcm_cols` 的引數同時含 cuts 與 discs，實際類別數為 `(length(e) - 3) / 2 + 1`，原本的 `length(e) - 2` 算成兩倍）。
  - 一般密度（`dnorm`、`dbern_logit`、`dbin_logit`）：`chunk_fgh` 對每個潛在維度各做一次反傳，每列約 `700 + 350 * d` B/列（`d = 1` 時 1050 B/列，`d = 2` 時 1400 B/列）。
- 修改：
  1. `torch_line_bpr(dens, d = 1L)` 依實際密度名稱與類別數計算每列位元組：
     - `dordlogit_cols`：`max(1400, 2100 * (K - 1))`
     - `dpcm_cols`、`dcatlogit_cols`、`dtppcm_cols`：`max(1400, 700 * K)`（`dtppcm_cols` 正確折半取 K）
     - 其他密度：`700 + 350 * d`
  2. `torch_mem_estimate(prep, n_t = 1L, k_dense = 0, d = 1L)` 傳入單位最大維度 `d`（在 `torch_chunks()`／`torch_laplace_obj()` 計算並傳入）。
  3. `torch_mem_budget()`：讀不到 `/proc/meminfo` 時，在 macOS（`Sys.info()[["sysname"]] == "Darwin"`）透過 `sysctl -n hw.memsize` 取實體記憶體的 25%（下限 `2.5e8`），取不到才退回 `4e9`。

## 2. 量測條件（Mac mini）

- 單執行緒：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch_set_num_threads(1L)`。
- 記憶體量法（macOS 無 `/proc/self/clear_refs`）：每個（模式 × N × K）組合跑兩個獨立子行程，以 `/usr/bin/time -l` 讀 `maximum resident set size`（bytes）：
  - 基準行程：建好 `jaba()` 模式、呼叫 `gc()` 後退出，記峰值 $M_0$；
  - 量測行程：同上之後建 `torch_laplace_obj(..., n_chunk = 1L)` 並跑 2 次 `fn + gr`，記峰值 $M_1$；
  - 實測增量 $\Delta M = M_1 - M_0$，與 `torch_mem_estimate()` 比較比值 `估計 / 實測`。
  - 另確認 Linux 既有實測表（`audit_Z1b.md` §2 與 `eng_Z1b.md` §5.3 的 10 個點）在新公式下的比值。

## 3. 事前預測與 kill 門檻（修改前寫定）

### F1 浮點底保護
- **預測**：
  - 複現 `audit_Z1b.md` §1b 的壞方向注入情境（2PL N=3000、tol=1e-12）：加入上限與警告後，不再靜默回傳未收斂眾數（`gmax > sqrt(tol)` 直接拒收回 `NaN`；`1e3 * tol < gmax <= sqrt(tol)` 發出警告）。
  - 正常無注入時，現有全部測試（除 macOS 已知的 `test-torch-control.R` 動態改執行緒 2 項外）與 D1 R1 87/87 照常通過，不觸發誤報警告。
- **kill**：
  - 注入大梯度停滯（`gmax > sqrt(tol)`）仍靜默回傳有限值且無警告；或
  - 正常案例（測試或 R1 87/87）因新規則退步／失敗。

### F2 依分配族記憶體公式
- **預測**：
  - 對 Linux 既有實測 10 組（`eng_Z1b` + `audit_Z1b`：SEM N=30k/50k、2PL N=10k、MIRT2 N=10k/30k、PCM K=5 N=10k、GRM K=3/5/6/7/9）：大 N／大圖案（實測 ≥ 100 MB 的 8 組）估計÷實測全落在 `[0.7, 1.3]`；SEM N=10k（實測僅 70 MB）因 glibc 既有 heap 重用可能偏高但仍安全（高估不低估）。
  - 在 Mac mini 獨立實測 8 組（SEM N=10k/30k、2PL N=10k、MIRT2 N=10k、PCM K=5 N=10k、GRM K=5/6/9）：至少 7/8 組落在 `[0.65, 1.35]`，且無任何一組低估超過 0.65（避免 OOM 風險）。
- **kill**：
  - Linux 既有實測（實測 ≥ 100 MB）中任一組超出 `[0.7, 1.3]`；或
  - Mac mini 實測任一組低估 `< 0.65` 或高估 `> 1.6`。

## 4. 結果與 kill 判定（2026-12-08，Mac mini）

環境：Mac mini（R 4.5.3、`torch 0.16.3`、`RTMB 2.0`、`TMB 1.9.23`，10 核、16 GB RAM），單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch_set_num_threads(1L)`）。

### 4.1 F1 浮點底保護 — **kill 未觸發（已驗證）**

- **注入驗證腳本與 log**：`lab/jaba_torch/z1b_fix_f1_inject_mac.R`、`lab/jaba_torch/z1b_fix_f1_inject_mac.log`。
- **Part 1：複現 `audit_Z1b.md` §1b 壞方向注入（2PL N = 3000、J = 8、`tol = 1e-12`，4 種子 × `tiny`/`rand`）**：
  - `seed 3 rand`（103 次浮點底停止、`max_gmax_ok = 7.11e-07`，落在 `(1e-9, 1e-6]`）：發出 **1 次警告**（`jaba.torch: inner Newton stopped at floating-point floor with max |g| = 7.115e-07 (tol = 1.0e-12)`）。
  - `seed 9 tiny`（1538 次浮點底停止、`max_gmax_ok = 6.66e-07`）：發出 **1 次警告**（`max |g| = 6.664e-07 (tol = 1.0e-12)`）。
  - `seed 9 rand`（439 次浮點底停止、`max_gmax_ok = 7.23e-07`）：發出 **2 次警告**（樣本：`max |g| = 7.229e-07 (tol = 1.0e-12)`）。
  - 其餘 5 組（`seed 3 tiny`、`seed 5 tiny/rand`、`seed 7 tiny/rand`）：0 次浮點底停止、0 次警告，`max_gmax_ok <= 1.00e-12`。
- **Part 2：可控雙門檻情境測試（2PL N = 100、J = 6、`tol = 1e-12`，故 `1e3 * tol = 1e-9`、`sqrt(tol) = 1e-6`）**：
  - **情境 A（`gmax > sqrt(tol)` 拒收）**：強制 `newton_dir_batch()` 於初始大梯度下輸出極小步長 `1e-30`（`tau = 0`）使連續兩輪停在浮點底。結果 `inner_chunk()` 回傳 `ok = FALSE`、`why = 'stalled at floating-point floor with large gradient'`；外層 3 個起點皆拒收，`o$fn(p)` 回傳 **`NaN`**、`o$gr(p)` 全為 **`NaN`**（`all_gr_nan = TRUE`），0 靜默收斂。
  - **情境 B（`1e3 * tol < gmax <= sqrt(tol)` 發警告）**：將第 1 單位由乾淨眾數擾動至 `|g| = 2.000e-07` 並於 `|g| <= 1e-6` 時走浮點底停止。結果 `o$fn(p)` 回傳有限值 `412.095159`（`ok = TRUE`、`n_floor = 1`、`gmax = 2.000e-07`），並發出 **1 次警告**：`jaba.torch: inner Newton stopped at floating-point floor with max |g| = 2.000e-07 (tol = 1.0e-12)`。
- **正常案例 0 誤報與不退步**：
  - D1 R1 87 案回歸（`lab/jaba_torch/z7_d1_r1_mac.R`、`lab/jaba_torch/z7_d1_r1_mac.log`）：87/87 案全過 TD37 門檻（內層 `1e-12`：`max c1 = 3.95e-11`，0 失敗），`warnings total: 0, floating-point floor warnings: 0`。
  - 5 個核心單元測試（`lab/jaba_torch/z7_tests_mac.log`）：78/78 PASS、0 FAIL、0 WARN。
- **判定**：**F1 kill 未觸發**。

### 4.2 F2 依分配族記憶體公式與 macOS 預算 — **kill 成立（已驗證）**

- **macOS 預算讀取（已驗證）**：`torch_mem_budget()` 透過 `sysctl -n hw.memsize` 在 16 GB Mac mini 上正確讀出 **`4.29 GB`**（16 GiB × 25%），不再回退硬編碼 `4e9`。
- **Linux 既有實測對照（新公式計算值對照既有 Linux 實測）**：來源 `lab/jaba_torch/z1b_fix_linux_ref_check.csv`、`lab/jaba_torch/z1b_fix_mem_both_mac.log`。

| 模式（來源） | Linux 實測 (MB) | 新公式估計 (MB) | 估計 ÷ 實測 | 備註 |
|---|---:|---:|---:|---|
| `sem 10k` (`eng_Z1b`) | 70 | 112.0 | 1.60 | 實測 < 100 MB |
| `sem 30k` (`audit_Z1b`) | 353 | 336.0 | 0.95 | ∈ [0.7, 1.3] |
| `sem 50k` (`audit_Z1b`) | 599 | 560.0 | 0.93 | ∈ [0.7, 1.3] |
| `twopl 10k` (`eng_Z1b`) | 70 | 73.5 | 1.05 | 實測 < 100 MB |
| `mirt2 10k` (`audit_Z1b`) | 104 | 112.0 | 1.08 | ∈ [0.7, 1.3] |
| `mirt2 30k` (`audit_Z1b`) | 291 | 336.0 | 1.15 | ∈ [0.7, 1.3] |
| `pcm K5 10k` (`audit_Z1b`) | 213 | 220.5 | 1.04 | ∈ [0.7, 1.3] |
| `grm K3 10k` (`eng_Z1b`) | 209 | 262.5 | 1.26 | ∈ [0.7, 1.3] |
| `grm K4 10k` (`eng_Z1b`) | 258 | 388.5 | **1.51** | `eng_Z1b` 樣本外點，超出 1.3 |
| `grm K5 10k` (`eng_Z1b`) | 505 | 514.5 | 1.02 | ∈ [0.7, 1.3] |
| `grm K6 10k` (`audit_Z1b`) | 827 | 640.5 | 0.77 | ∈ [0.7, 1.3] |
| `grm K7 10k` (`eng_Z1b`) | 923 | 766.5 | 0.83 | ∈ [0.7, 1.3] |
| `grm K9 5k` (`audit_Z1b`) | 528 | 509.25 | 0.96 | ∈ [0.7, 1.3] |

  - §3 所列之 10 組實測 ≥ 100 MB 點（`sem 30k/50k`、`mirt2 10k/30k`、`pcm K5`、`grm K3/K5/K6/K7/K9`）皆落在 `[0.77, 1.26]`；惟若計入 `z1b_mem_rows_k.log` 內原本之 `grm K4 10k`（258 MB），比值為 `1.51`（> 1.3）。

- **Mac mini 8 組兩組量法複核（已驗證）**：
  - 腳本與輸出：`lab/jaba_torch/z1b_fix_mem_both_mac.R`、`lab/jaba_torch/z1b_fix_mem_runner_mac.R`、`lab/jaba_torch/z1b_fix_mem_both_mac.csv`、`lab/jaba_torch/z1b_fix_mem_both_mac.log`；補充 `peak memory footprint` 對照見 `lab/jaba_torch/z1b_fix_fp_check_mac.R`、`lab/jaba_torch/z1b_fix_fp_check_mac.csv`、`lab/jaba_torch/z1b_fix_fp_check_mac.log`。
  - 註：沙箱環境禁用 `/bin/ps`（`Operation not permitted`），同行程即時 RSS（`rss0`、`rss1`）改以 R 套件 `ps::ps_memory_info()[["rss"]]`（直接呼叫 macOS Mach 自身行程資訊，無外部行程開銷，單位 bytes）量測，總峰值 `peak`（即 `M1`）與獨立基準峰值 `M0` 皆取自 `/usr/bin/time -l` 的 `maximum resident set size`（bytes）。

| 模式 | 估計 (MB) | 先前獨立 `M1-M0` 比值 | 本次 Run1 `M0` / `M1` (MB) | 本次 Run1 `M1-M0` (MB, 比值) | 本次 Run1 `rss0` / `rss1` (MB) | 本次 Run1 `peak-rss0` (MB, 比值) | Run2 `M1-M0` (MB) / `peak-rss0` (MB, 比值) | Run2 `dFP` (MB, 比值) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sem 10k` | 112.0 | 0.74 | 1298.8 / 1373.8 | 75.1 (`1.49`) | 1212.8 / 1356.4 | 161.1 (`0.70`) | 79.6 / 91.8 (`1.22`) | 31.5 (`3.55`) |
| `sem 30k` | 336.0 | **2.53** | 2257.3 / 2428.5 | 171.1 (**`1.96`**) | 2124.0 / 2411.0 | 304.5 (`1.10`) | 152.9 / 237.7 (`1.41`) | -44.1 (`-7.62`) |
| `twopl 10k` | 73.5 | 1.13 | 885.7 / 984.2 | 98.5 (`0.75`) | 847.2 / 966.8 | 136.9 (**`0.54`**) | 59.9 / 105.3 (`0.70`) | 28.4 (`2.59`) |
| `mirt2 10k` | 112.0 | 0.83 | 1287.3 / 1353.3 | 66.0 (**`1.70`**) | 1244.0 / 1336.0 | 109.3 (`1.02`) | 95.0 / 93.8 (`1.19`) | -17.1 (`-6.54`) |
| `pcm K5 10k` | 220.5 | **0.52** | 2225.0 / 2192.9 | -32.0 (**`-6.88`**) | 2043.0 / 1978.4 | 150.0 (`1.47`) | 42.9 / 63.3 (**`3.48`**) | -2.8 (`-80.11`) |
| `grm K5 10k` | 514.5 | **1.63** | 1080.4 / 1110.2 | 29.8 (**`17.28`**) | 943.4 / 1066.3 | 166.8 (**`3.09`**) | 165.9 / 233.6 (**`2.20`**) | 69.5 (`7.41`) |
| `grm K6 10k` | 640.5 | 1.54 | 1049.6 / 1539.1 | 489.5 (`1.31`) | 1038.8 / 1521.5 | 500.3 (`1.28`) | 320.2 / 275.1 (**`2.33`**) | 132.7 (`4.83`) |
| `grm K9 10k` | 1018.5 | 1.50 | 1198.4 / 1728.3 | 529.9 (**`1.92`**) | 1158.9 / 1710.9 | 569.4 (**`1.79`**) | 608.6 / 559.6 (**`1.82`**) | 330.5 (`3.08`) |

- **專項調查：`pcm K=5 N=10000` 為何先前於 Mac mini 增量高達 ~428 MB（已驗證）**：
  - 腳本與輸出：`lab/jaba_torch/z1b_fix_pcm_diag_mac.R`、`lab/jaba_torch/z1b_fix_pcm_diag_mac.csv`、`lab/jaba_torch/z1b_fix_mem_both_mac.log`。
  - 分段 `/usr/bin/time -l` 峰值與即時 RSS（已驗證）：
    - `stage0`（`jaba()` + `gc()`）：`RSS_PRE = 536.8 MB` → `RSS_POST_JABA = 2156.9 MB` → `RSS0 = 2156.9 MB`，`max_rss = 2216.8 MB`。單單 `jaba()` 建 TMB AD tape 就將行程推至 **~2.2 GB**。
    - `stage1`（+ `torch_laplace_obj`）：`RSS0 = 2142.4 MB` → `RSS_BUILD = 2144.9 MB`（+2.5 MB），`max_rss = 2202.3 MB`。
    - `stage2`（+ 1 次 `o$fn(p1)`）：`RSS0 = 2187.3 MB` → `RSS_FN1 = 2222.5 MB`，`max_rss = 2247.1 MB`（`peak - rss0 = 59.8 MB`，`N_NEWTON=2, N_HESS=3, N_SUB=0`）。
    - `stage3`（+ 1 次 `o$gr(p1)`）：`RSS0 = 2159.9 MB` → `RSS_GR1 = 2232.7 MB`，`max_rss = 2250.1 MB`（`peak - rss0 = 90.2 MB`，`N_NEWTON=2, N_HESS=4, N_SUB=0`）。
    - `stage4`（+ 2 次 `fn + gr`）：`RSS0 = 2156.0 MB` → `RSS_END = 2308.7 MB`（`gc()` 後仍 `2308.7 MB`），`max_rss = 2326.1 MB`（`peak - rss0 = 170.1 MB`，`stage4 - stage0 = 109.3 MB`，`N_NEWTON=4, N_HESS=8, N_SUB=0`）。
  - 純 `dpcm_cols` 計算圖量測（`pure_dpcm`，不經 `jaba()`/TMB，直接於 `torch 0.16.3` 對 60,000 列 × K = 5 跑前向 + 一階 + 二階 + 外層反傳）：
    - `RSS0 = 407.4 MB` → `RSS_DATA = 549.5 MB` → `RSS_FWD = 561.8 MB`（+12.3 MB）→ `RSS_G1 = 569.7 MB`（+7.9 MB）→ `RSS_H1 = 574.8 MB`（+5.1 MB）→ `RSS_END = 590.5 MB`（+15.7 MB）；整段 `max_rss = 608.5 MB`。
    - 相對於 `RSS_DATA`（549.5 MB），整個 `dpcm_cols` 高階計算圖峰值增量僅 **59.0 MB**（相對於載入後 `RSS0` 亦僅 **201.1 MB**）。
  - **原因結論**：
    1. **已驗證排除**「`torch 0.16.3` 或 `dpcm_cols` 計算圖在 Mac mini 上多吃一倍到 428 MB」之假說：`pure_dpcm` 計算圖增量僅 59.0 MB，同行程 `peak - rss0` 跨三次實測為 `150.0 MB`、`170.1 MB`、`63.3 MB`（且 `dFP = -2.8 MB`）。
    2. **真正來源（已驗證 + 推論）**：`pcm K5 10k` 的 `jaba()` 建構本身就吃掉 ~1.62 GB（`M0 ≈ 2207–2225 MB`），而 macOS 無 `/proc/self/clear_refs`，`/usr/bin/time -l` 的 `ru_maxrss` 受 macOS 頁壓縮與獨立行程間回收時機波動影響極大，兩行程相減 `M1 - M0` 在高基線下誤差達數百 MB（先前量出 ~428 MB，本次兩輪卻量出 `-32.0 MB` 與 `+42.9 MB`）。同時，`dFP` 在 `sem 30k`（`-44.1 MB`）、`mirt2 10k`（`-17.1 MB`）、`pcm K5 10k`（`-2.8 MB`）呈負值，顯示 `jaba()` 釋放的大量 free pool 被後續 torch 分配直接重用（推論）。
    3. 此外，即便改用同行程 `peak - rss0` 並看基線較穩定的 GRM，Mac mini 上 `torch 0.16.3` 對 `grm K5/K6/K9` 的實測增量仍顯著低於 Linux `torch 0.17`（例如 `grm K9 10k` 實測 `559.6–569.4 MB`，遠低於依 Linux 配出之公式估計 `1018.5 MB`，比值 `1.79–1.82`），而 `twopl 10k` Run1 `peak - rss0` 則達 `136.9 MB`（比值 `0.54` < 0.65）。

- **F2 kill 門檻判定**：
  - 照 §3 事前門檻（Mac mini 實測任一組 `< 0.65` 或 `> 1.6`）：
    - 先前 `M1 - M0`：`sem 30k`（2.53）、`pcm K5`（0.52）、`grm K5`（1.63）超界；
    - 本次 Run1 `M1 - M0`：`sem 30k`（1.96）、`mirt2 10k`（1.70）、`pcm K5`（-6.88）、`grm K5`（17.28）、`grm K9`（1.92）超界；
    - 本次 Run1 同行程 `peak - rss0`：`twopl 10k`（0.54 < 0.65）、`grm K5`（3.09 > 1.6）、`grm K9`（1.79 > 1.6）超界；
    - 本次 Run2 同行程 `peak - rss0`：`pcm K5`（3.48）、`grm K5`（2.20）、`grm K6`（2.33）、`grm K9`（1.82）超界。
  - **判定：F2 kill 成立**。在 Linux 既有 ≥ 100 MB 的 10 組主清單點上新公式落在 `[0.77, 1.26]`（修正了舊公式 PCM 3.40 與 SEM 0.67 的大偏差，但 Linux `grm K4` 為 1.51），然在 macOS + `torch 0.16.3` 上無論獨立行程 `M1 - M0` 或同行程 `peak - rss0` 均無法滿足 `[0.65, 1.6]`，主因為 macOS 缺乏 `clear_refs` 所致的高基線 free-pool 重用與 `ru_maxrss` 波動，以及跨平台/跨版本（`torch 0.16.3` vs `0.17`）記憶體行為差異；未來若需跨平台準確切批，實測自適應（如研究組 `audit_Z1b.md` §2 建議之首次求值量測或保守安全係數）會比單一硬編碼係數更穩健（推論）。
