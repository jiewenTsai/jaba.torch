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
