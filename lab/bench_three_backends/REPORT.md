# 三後端同語法橫向基準報告（RTMB vs RTMB+anvl vs jaba.torch）

- **日期**：2026-12-12
- **硬體／環境**：Apple Silicon (arm64-apple-darwin), R 4.5.3, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`
- **套件版本**：`jaba.ir 0.1.1`, `lumos 0.4.1`, `jaba.torch 0.1.0` (`6bcf51e`), `jaba 0.9.1` (`f54f6f1`), `RTMB 2.0`, `anvl 0.6.0.9000`, `pjrt 0.8.0.9005`, `torch 0.16.3`
- **隔離方式**：每一列皆在獨立子行程下以 `/usr/bin/time -l` 量測精確峰值 RSS 與壁鐘時間；同情境共用同一份模擬資料與完全相同的 `jaba.ir::jaba_model()` 語法。

---

## 1. 基準結果總表

| 情境 | 模式架構 | 後端 | `-logLik` | `|Δnll|`（對 RTMB） | `max |Δpar|` | 冷啟動 (s) | 暖啟動 (s) | 峰值 RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ri_rasch_400x15` | `quad(7) + laplace` (`log` 轉換) | `rtmb_tmb` | `3704.0939` | `0` | `0` | `1.85` | — | `511` |
| `ri_rasch_400x15` | `quad(7) + laplace` (`log` 轉換) | `rtmb_louis` | `3704.0933` | `5.7e-04` | `1.9e-05` | `1.65` | — | `434` |
| `ri_rasch_400x15` | `quad(7) + laplace` (`log` 轉換) | **`rtmb_anvl`** | `3704.0933` | `5.7e-04` | `1.9e-05` | `2.84` | `2.15` | `702` |
| `ri_rasch_400x15` | `quad(7) + laplace` (`log` 轉換) | `jaba_torch` | `3704.0938` | `1.0e-04` | `1.4e-06` | `3.58` | — | `678` |
| `ri_rasch_1000x20` | `quad(7) + laplace` (`log` 轉換) | `rtmb_louis` | `12092.7724` | `0` | `0` | `5.58` | — | `818` |
| `ri_rasch_1000x20` | `quad(7) + laplace` (`log` 轉換) | **`rtmb_anvl`** | `12092.7724` | **`3.6e-12`** | **`2.5e-12`** | **`3.50`** | **`2.51`** | `949` |
| `ri_rasch_1000x20` | `quad(7) + laplace` (`log` 轉換) | `jaba_torch` | `12092.7737` | `1.3e-03` | `2.7e-05` | `10.95` | — | `2051` |
| `ri_tppcm_400x10` | `quad(7) + laplace` (2 維隨機試題) | `rtmb_louis` | `3775.9632` | `0` | `0` | `13.68` | — | `1371` |
| `ri_tppcm_400x10` | `quad(7) + laplace` (2 維隨機試題) | **`rtmb_anvl`** | `3775.9632` | **`1.8e-12`** | **`9.6e-12`** | **`7.29`** | **`6.25`** | **`1124`** |
| `ri_tppcm_1000x15` | `quad(7) + laplace` (2 維隨機試題) | `rtmb_louis` | `14068.7904` | `0` | `0` | `72.84` | — | `2965` |
| `ri_tppcm_1000x15` | `quad(7) + laplace` (2 維隨機試題) | **`rtmb_anvl`** | `14068.7904` | **`1.7e-08`** | **`6.7e-06`** | **`11.80`** | **`8.93`** | **`2218`** |
| `ccrem_300x20` | 交叉雙層 `laplace + laplace` | `rtmb_tmb` | `3746.2483` | `0` | `0` | `0.32` | — | `316` |
| `ccrem_300x20` | 交叉雙層 `laplace + laplace` | `jaba_torch` | `3746.2483` | **`1.2e-08`** | `1.0e-05` | `1.46` | — | `644` |
| `ccrem_1000x30` | 交叉雙層 `laplace + laplace` | `rtmb_tmb` | `18314.0545` | `0` | `0` | `1.35` | — | `409` |
| `ccrem_1000x30` | 交叉雙層 `laplace + laplace` | `jaba_torch` | `18314.0545` | **`4.3e-10`** | **`4.7e-12`** | `3.89` | — | `1129` |

---

## 2. 關鍵發現與引擎選用指引

1. **同一套 `jaba.ir` 語法，跨引擎數值一致到機器／容差精度**：
   - `rtmb_louis` 與 `rtmb_anvl` 在 `ri_rasch_1000x20`（含 `gamma` 先驗 `log` 轉換）與 `ri_tppcm_400x10` 的差異僅 `1e-12` 量級；
   - `rtmb_tmb` 與 `jaba_torch` 在 `ccrem_1000x30`（30,000 筆反應、1,030 個交叉隨機效果）差異僅 `4.3e-10`（參數差 `4.7e-12`）。
2. **`RTMB + anvl`（XLA）在「外層求積 + 內層結構化 Laplace」大資料規模優勢顯著**：
   - `ri_tppcm_1000x15`（15,000 筆多分類反應）：相較 `rtmb_louis`，`rtmb_anvl` **冷啟動快 6.2×（72.8s → 11.8s）、暖啟動快 8.2×（8.9s）**，峰值記憶體亦減少 **25%**（2965 MB → 2218 MB）。
   - 小資料（如 `ri_rasch_400x15`）因 XLA 初次編譯約需 1 秒，冷啟動略慢於 `rtmb_louis`（2.84s vs 1.65s），資料量上到 `N ≥ 1000` 或多分類試題模式後即全面反超。
3. **純雙層交叉 Laplace（CCREM）各有所長**：
   - `jaba`（RTMB / C++ 稀疏 Cholesky）在單純求 MAP／ML 時最快、最省記憶體（`1000×30` 僅 1.35s / 409 MB）。
   - `jaba.torch`（Schur-Laplace-IFT）在數秒內達到同精度（3.89s），並原生整合三階 TMC 後驗平均、Kass–Steffey 邊際隨機效果區間（`jaba_ranef()`）、`k = 4` 稀疏格點 ELGM、GVA/GVAQ 與 Cut/SMI 模組化推論。
