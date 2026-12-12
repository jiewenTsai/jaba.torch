# 四後端跨引擎完整基準測試套件（Linux / macOS）

本目錄提供可直接搬到 Linux 伺服器執行的跨後端基準測試套件，使用完全相同的 `jaba.ir::jaba_model()` 模式語法，完整評測 **4 個後端 × 6 組情境**（每個格子皆實測或明確標示不適用／不支援）：

| 後端代號 | 對應套件與呼叫方式 | 引擎定位 |
|---|---|---|
| `rtmb_tmb` | `jaba::jaba_ml(..., control = list(laplace_engine = "tmb"))` | 標準 TMB C++ 稀疏 Cholesky 展開磁帶 |
| `rtmb_louis` | `jaba::jaba_ml(..., control = list(laplace_engine = "louis"))` | 結構化 Louis 引擎（專打 `quadrature() + laplace()`） |
| `rtmb_anvl` | `jaba::jaba_ml(..., control = list(backend = "anvl"))` | Louis 核心改由 `anvl`（XLA JIT）編譯加速（專打 `quadrature() + laplace()`） |
| `jaba_torch` | `jaba.torch::jaba_fit(..., method = "ml")` | 純 `torch` + `lumos` 引擎（不經 RTMB / TMB） |

---

## 1. Linux 系統前置套件

編譯 `pjrt`（`anvl` 的 XLA 執行期）需要 C++20 編譯器與 `protobuf`；量測峰值記憶體需要 GNU `time`（`/usr/bin/time`）：

### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y build-essential g++ libprotobuf-dev protobuf-compiler time libcurl4-openssl-dev libssl-dev libxml2-dev
```

### RHEL / Rocky / Fedora
```bash
sudo dnf install -y gcc-c++ protobuf-devel protobuf-compiler time libcurl-devel openssl-devel libxml2-devel
```

---

## 2. 從 GitHub 安裝最新版套件

> **注意**：`jiewenTsai/jaba.ir`、`jiewenTsai/lumos`、`jiewenTsai/jaba.torch` 為公開倉庫，但 **`jiewenTsai/jaba` 為私人倉庫**，安裝前請先設定 GitHub Personal Access Token（`GITHUB_PAT`）。

```bash
export GITHUB_PAT="ghp_你的GitHubToken"
Rscript setup_packages.R
```

`setup_packages.R` 會依序執行：
1. 從 GitHub `main` 抓最新版安裝：`jaba.ir` → `lumos` → `jaba.torch` → `jaba`。
2. 檢查並下載 `libtorch`（`torch::install_torch()`）。
3. 執行 `jaba::jaba_install_anvl()` 安裝 `pjrt`、`stablehlo`、`anvl` 並下載 Linux PJRT CPU 外掛。
4. 印出所有套件的版本與 Git SHA 供留存。

> 若只要測 `RTMB` 與 `jaba.torch`、暫時不裝 `anvl`，可加 `--skip-anvl`：`Rscript setup_packages.R --skip-anvl`。

---

## 3. 執行基準測試

每個 `(情境, 後端)` 都會在**獨立子行程**執行，避免 `anvl`（XLA 保留位址空間）與 TMB 干擾，並以 `/usr/bin/time -v`（Linux）或 `/usr/bin/time -l`（macOS）精確量測峰值 RSS。

### 預設多執行緒（貼近實際使用，推薦）
```bash
Rscript run_bench.R
```

### 同時跑多執行緒 + 單執行緒對照
```bash
Rscript run_bench.R --mode=both
```

### 只跑單執行緒（鎖定 `OPENBLAS/OMP/MKL = 1`）
```bash
Rscript run_bench.R --mode=st
```

### 背景執行並記 log（建議在遠端 Linux 伺服器用）
```bash
nohup Rscript run_bench.R --mode=both --timeout=1800 > bench_linux.log 2>&1 &
tail -f bench_linux.log
```

> `--timeout=1800` 為單格最長執行秒數（預設 30 分鐘），避免例如 `rtmb_tmb` 在大樣本多分類模式卡太久。

---

## 4. 產出檔案

執行完成後會在同目錄自動產生：
- `REPORT_mt.md`（及 `REPORT_st.md`）：自動帶入 Linux 硬體規格（CPU、核心數、RAM）、套件版本與三張精簡對照表（Rasch IRT、TPPCM、CCREM）。
- `results_mt.csv` / `results_mt.rds`（及 `_st`）：完整數值結果（含 `-logLik`、`nll_diff`、`max_par_diff`、冷／暖耗時、峰值 RSS、狀態與錯誤訊息）。
- `session_info.txt`：完整 `sessionInfo()` 留存。
