# 純 torch GVAQ 實測筆記與給主線的參考（2026-12-09）

基準版本：`jaba.torch` commit `80f775a`（純 torch，不依賴 RTMB）。

## 1. 檔案說明

- `lab/gvaq_torch/proto.R`：論文（`imps_poster_rtmb`）MGRM 的純 R torch GVAQ 實作。含三項核心機制：
  1. **一維 15 點 Gauss–Hermite 求積（在 $\eta = a\cdot\theta$ 上）**：不論 $K=2$ 或 $K=4$ 都張量化成 $(N, J, 15)$ 一次算完，不走 MC。
  2. **箭頭形聯合 Newton**：`arrow_derivs()` 組出 $A = H_{\psi\psi}$、$C_i = H_{\phi_i\psi}$、$D_i = H_{\phi_i\phi_i}$，`arrow_solve()` 用批次 `linalg_solve` 消去每人的 $D_i$，再解 $\psi$ 的 Schur 補數（附 Levenberg 阻尼與回溯，收斂到 `maxgrad < 1e-6`）。
  3. **Schur 補數 SE**：收斂點上取 `arrow_solve(d, 0)$schur`（profile information）求逆算 SE。
- `lab/gvaq_bench/`：對標論文模擬設計的腳本（`plan.md`、`mgrm_dsl.R`、`pilot.R`、`sim.R`、`run_sim.sh`、`summarise.R`、`smoke_gvem.R`）。

## 2. 前導驗證【已驗證】

`pilot.R`（單核，`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，`ulimit -v 16000000`）：
- **C1 梯度與 Hessian 對中央差分**（$N=30, K=2$）：梯度最大相對差 `2.33e-8`；Hessian 三塊最大絕對差 $A$ `3.17e-9`、$C$ `1.98e-10`、$D$ `3.75e-10`；人與人交叉塊為 `0.00e+00`。
- **C2 15 點對 41 點 GH 的 ELBO 相對差**：Cell 4（$K=2$）`5.45e-15`；Cell 1（$K=4$）`5.14e-13`。
- 陷阱提醒：所有純量常數都須先用 `tt()` 包成 `float64` 張量，避免 R 純量乘 0 維 `float64` 張量降成 `float32`。

## 3. `jaba_gvem()`（公開介面）vs. 純 torch GVAQ（`proto.R`）【已驗證】

同份論文模擬資料（`smoke_gvem.R`，單核）：

| 指標 | Cell 4（$K=2, N=500$, 高相關） | Cell 1（$K=4, N=500$, 高相關） |
|---|---|---|
| `jaba_gvem()` 規則 / 輪數 | `gh` / 32 輪（`conv = 0`） | `mc`（16 個固定抽樣） / 45 輪（`conv = 0`） |
| 純 torch GVAQ 輪數 / 最大梯度 | 7 輪 / `5.7e-7` | 14 輪 / `2.6e-13` |
| 時間（`jaba_gvem` vs GVAQ） | `210.6 s` vs `30.5 s`（GVAQ 快 6.9×） | `504.3 s` vs `66.3 s`（GVAQ 快 7.6×） |
| ELBO（`jaba_gvem` vs GVAQ） | `-22715.6017` vs `-22715.5746`（差 `0.027`） | `-22427.6958` vs `-22820.4713`（高出 `+392.8`） |
| 鑑別度 $a$ 最大差 | `0.0008`（MAE 同為 `0.0945`） | `0.0049`（MAE `0.1185` vs `0.1179`） |
| SE 比值（`jaba_gvem / GVAQ`） | 中位數 **`0.868`**（`0.788`–`0.917`） | 中位數 **`0.812`**（`0.675`–`0.876`） |

## 4. 給主線升級 GVAQ 的三個重點

目前 `jaba_gvem()` 實作的是通用型黑箱高斯變分（GVA / BBVI），點估計沒有原版 GVEM（Jaakkola–Jordan 再下界）的系統性偏低。若要在主線升級為 **GVAQ**：
1. **在 $\eta = a\cdot\theta$（純量線性預測子）上做一維 GH**：$K > 2$ 就不必退回固定抽樣 MC，可避免 16 抽樣對 14 個變分參數過擬合（Cell 1 ELBO 高估 +392.8）。
2. **箭頭形 Schur 補數 SE**：取代目前「固定 $q$ 後只對 $\psi$ 求 Hessian」的做法（目前 SE 偏小 13%–19%）。
3. **聯合 L-BFGS-B + 1 步箭頭 Newton 收尾**（見 `lab/gvaq_torch/proto_fast.R`）：完全通用、不依賴 MGRM 解析二階導數，避開優化過程中 91% 耗時的 `A+C` 反傳迴圈。

## 5. 通用加速版（`proto_fast.R`）單核實測【已驗證】

`bench_fast.R`（核 10 單核，聯合 `L-BFGS-B` + 1 步箭頭 Newton 收尾 + Schur SE）：

| Cell | `proto.R`（每輪全 Newton） | `proto_fast.R`（`lbfgs` + 1 polish） | 加速比 | 與全 Newton 最大差異 |
|---|---|---|---|---|
| Cell 4（$K=2, N=500$, 高） | `15.32 s` | **`6.19 s`**（`opt 1.97 s`） | **2.48×** | `dELBO 3.2e-16`、`da 8.2e-10`、`dSE 5.7e-10` |
| Cell 1（$K=4, N=500$, 高） | `30.69 s` | **`6.30 s`**（`opt 2.58 s`） | **4.87×** | `dELBO 1.6e-16`、`da 3.7e-13`、`dSE 2.5e-13` |
| Cell 3（$K=4, N=1000$, 高） | `30.70 s` | **`13.02 s`**（`opt 5.64 s`） | **2.36×** | `dELBO 0.0`、`da 1.1e-9`、`dSE 8.5e-10` |

## 6. 論文 6 情境 × 100 次完整對標結果【已驗證】

對照 `imps_poster_rtmb/report/performance.csv`（`GVAQ_hand_start_sumscore` 與 `GVAQ` 列），**6 情境 × P1–P3（18/18）全數通過**（599/600 收斂）：

| Cell | 情境 | MAB（torch vs 論文手寫 / `jaba_vi`） | 95% 涵蓋率（torch vs 論文） | 失敗率（torch vs 論文） | 單次中位時間（6 核） |
|---|---|---|---|---|---|
| 1 | $K=4, N=500$, 高 | `0.01272` vs `0.01116` / `0.01018` | `0.948` vs `0.950` | `0.00` vs `0.05` | `21.3 s`（`proto_fast`） |
| 2 | $K=4, N=500$, 低 | `0.01186` vs `0.01449` / `0.01323` | `0.948` vs `0.947` | `0.00` vs `0.06` | `20.0 s`（`proto_fast`） |
| 3 | $K=4, N=1000$, 高 | `0.00904` vs `0.00922` / `0.00900` | `0.948` vs `0.950` | `0.00` vs `0.01` | `145.3 s`（`proto`） |
| 4 | $K=2, N=500$, 高 | `0.01117` vs `0.01055` / `0.01055` | `0.955` vs `0.952` | `0.00` vs `0.00` | `17.0 s`（`proto_fast`） |
| 5 | $K=2, N=500$, 低 | `0.01283` vs `0.01111` / `0.01111` | `0.951` vs `0.954` | `0.00` vs `0.00` | `15.9 s`（`proto_fast`） |
| 6 | $K=2, N=1000$, 高 | `0.00878` vs `0.00826` / `0.00826` | `0.951` vs `0.953` | `0.01` vs `0.00` | `107.2 s`（混合） |
