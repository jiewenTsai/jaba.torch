# jaba.torch 純 torch GVAQ 實驗紀錄（2026-12-09）

編號：GE 實驗、GD 討論（與主線 TE / TD 分開，另開檔案不改動 `2026-12-07_jaba-torch.md`）。
原則：每條記問題、設定、預期（含事先的 kill 門檻）、結果、判定、狀態；已驗證與推論分開寫；「model」一律寫「模式」。
環境：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，`ulimit -v 16000000`，`taskset` 綁核（避開核 9），R 4.5、R torch 0.17.0、libtorch 2.8.0（CPU，無 GPU）。分支：`lab/gvaq-torch`（不修改主線 `R/torch_*.R`）。

---

### GD01 2026-12-09 討論 釐清 GVEM、GVA 與 GVAQ，及純 torch 對標目標
- 審閱主線 `R/torch_gvem.R`（commit `6bd1eb8`、`b2dbd8e`、`80f775a`）：
  - `jaba_gvem()` 並未使用 Cho (2021) / Zheng (2026) 的 Jaakkola–Jordan 局部變分再下界，而是直接最大化高斯 ELBO（通用型黑箱高斯變分 GVA / BBVI），因此沒有原版 GVEM 的鑑別度系統性偏低。
  - 使用者確認：此方向正確（延續當初 NumPyro GVA），終極目標是對標 `imps_poster_rtmb` 論文的 **GVAQ**（在 $\eta = a\cdot\theta$ 上做一維 15 點 GH + 聯合 Newton + Schur 補數 SE），且**純 torch、不依賴 RTMB**。
- 協作規範（使用者律定）：核心引擎 `R/torch_*.R` 由 Windows 主線維護，本機只依賴公開介面；本機新增程式與實驗放獨立分支 `lab/gvaq-torch` 與 `lab/`、`lab-log/`。

---

### GE01 2026-12-09 實驗 主線 `jaba_gvem()`（`80f775a`）於論文 MGRM 對照純 torch GVAQ
- **問題**：主線 `80f775a` 修好 `lkj_corr()` 與 $N \times K$ 單位對應後，`jaba_gvem()` 在論文 MGRM（Cell 4：$K=2, N=500$, 高相關；Cell 1：$K=4, N=500$, 高相關）上的點估計、ELBO、SE 與速度，與純 torch GVAQ（`lab/gvaq_torch/proto.R`）差多少？
- **設定**：腳本 `lab/gvaq_bench/smoke_gvem.R`、`mgrm_dsl.R`，核 10 單核。先跑 `test-torch-mgrm-lkj.R` 與 `test-torch-gvem.R`。
- **預期（推論）**：
  - $K=2$ 點估計接近，但因 `jaba_gvem()` 固定 $q$ 只對 $\psi$ 求 Hessian，SE 會顯著偏小；
  - $K=4$ 退回 16 個固定 MC 抽樣，會有 ELBO 偏差與抽樣誤差，且 Adam 交替更新會慢於聯合 Newton。
- **結果【已驗證】**：
  - 套件測試：`test-torch-mgrm-lkj.R` 與 `test-torch-gvem.R` 全過（0 失敗、0 警告）。
  - Cell 4（$K=2, N=500$, 高相關）：
    - `jaba_gvem()`：`rule = gh`，32 輪，`conv = 0`，ELBO `-22715.6017`，**210.6 s**。
    - 純 torch GVAQ：`maxgrad = 5.7e-7`，7 輪，ELBO `-22715.5746`，**30.5 s**（快 6.9×）。
    - 鑑別度 `a` 最大差 `0.0008`（對真值 MAE 同為 `0.0945`）；**SE 比值（`jaba_gvem / GVAQ`）中位數 `0.868`（`0.788`–`0.917`）**。
  - Cell 1（$K=4, N=500$, 高相關）：
    - `jaba_gvem()`：`rule = mc`（16 抽樣），45 輪，`conv = 0`，ELBO **`-22427.6958`**，**504.3 s**。
    - 純 torch GVAQ：`maxgrad = 2.6e-13`，14 輪，ELBO **`-22820.4713`**，**66.3 s**（快 7.6×）。
    - 鑑別度 `a` 最大差 `0.0049`（對真值 MAE `0.1185` vs `0.1179`）；**SE 比值（`jaba_gvem / GVAQ`）中位數 `0.812`（`0.675`–`0.876`）**。
- **判定**：預期全數證實。Cell 1 的 ELBO 高出真 ELBO `+392.8`【推論：16 個固定抽樣對每人 14 個變分參數過擬合】；SE 偏小 13%–19%。給主線升級 GVAQ 的三項重點：$\eta$ 上一維 GH、箭頭形 Schur 補數 SE、聯合 Newton / L-BFGS 收斂。
- **狀態**：完成，已整理至 `lab/gvaq_bench/NOTES.md` 並推上 `origin/lab/gvaq-torch`（`dfd21e7`）。

---

### GE02 2026-12-09 實驗 純 torch GVAQ（`proto.R`）前導驗證（C1、C2）
- **問題**：純 torch GVAQ 的梯度、箭頭形 Hessian（$A, C, D$）與 15 點 GH 積分是否數值正確？
- **設定**：腳本 `lab/gvaq_bench/pilot.R`，核 10 單核。門檻事前寫定於 `lab/gvaq_bench/plan.md`：
  - C1（$N=30, K=2$）：梯度對中央差分最大相對差 $\le 10^{-6}$；Hessian $A, C, D$ 最大絕對差 $\le 10^{-5}$。
  - C2（Cell 4、Cell 1 收斂點）：15 點對 41 點 GH 的 ELBO 相對差 $\le 10^{-6}$。
- **結果【已驗證】**：
  - 首跑失敗：梯度相對差 `1.76`，查出 `ll_prior` / `entropy` 裡 R 純量乘 0 維 `float64` 張量降成 `float32`（同 `knowledge/gotchas.md` 陷阱）。常數改包 `tt()` 並加上 `f$dtype != dt64` 斷言後重跑：
  - C1：梯度最大相對差 **`2.33e-8`**；Hessian 最大絕對差 $A$ **`3.17e-9`**、$C$ **`1.98e-10`**、$D$ **`3.75e-10`**；人與人交叉塊 `0.00e+00`。
  - C2：Cell 4 `5.45e-15`（7 輪，15.2 s）；Cell 1 `5.14e-13`（14 輪，29.3 s）。
- **判定**：C1、C2 全數通過。
- **狀態**：完成。

---

### GE03 2026-12-09 實驗 純 torch GVAQ（`proto.R`）論文 6 情境模擬（第一階段，中斷於 178/600）
- **問題**：純 torch GVAQ 是否能重現 `imps_poster_rtmb/report/performance.csv`（`GVAQ_hand_start_sumscore`）的 MAB、涵蓋率與失敗率？
- **設定**：`lab/gvaq_bench/run_sim.sh` + `sim.R`，6 個工作者綁核 2–7，門檻見 `plan.md`（P1 MAB 兩倍合併 MCSE、P2 涵蓋率 $[.925, .975]$、P3 失敗率 $\le$ 論文 $+ .05$）。
- **結果（中斷前已完成 178/600）【已驗證】**：
  - **Cell 3（$K=4, N=1000$, 高相關，100/100 完成）**：
    - MAB `0.00904`（MCSE `0.00124`）vs 論文 `0.00922`（`jaba_vi` `0.00900`）→ **P1 通過**；
    - 95% 涵蓋率 **`0.948`**（MCSE `0.00352`）vs 論文 `0.950` → **P2 通過**；
    - 失敗率 **`0.000`** vs 論文 `0.010` → **P3 通過**；
    - 單次中位時間 `145.3 s`（對照論文 `sim_v3_d.rds`：RTMB `fit_va` `197.2 s`、`jaba_vi` `172.0 s`）。
  - **Cell 6（$K=2, N=1000$, 高相關，68/100）**：MAB `0.01098`、涵蓋率 `0.949`、失敗率 `0.015`、中位 `116.9 s`。
  - **Cell 1（$K=4, N=500$, 高相關，10/100）**：涵蓋率 `0.950`、失敗率 `0.000`、中位 `85.1 s`。
- **判定**：最重的 Cell 3 已 100/100 全過 P1–P3，正確性大致確認。使用者指示暫停，先測加速版再以加速版跑完剩下 422 次。
- **狀態**：已保留 178 份 `.rds`，待加速版續跑。

---

### GE04 2026-12-09 實驗 `proto.R` 單輪時間剖面與通用加速路線比較
- **問題**：`proto.R` 單輪時間花在哪裡？改用不依賴 MGRM 解析二階導數的通用優化路線能快多少，且是否保持與全 Newton 一致？
- **設定**：
  - 剖面：Cell 1、Cell 3 各跑一輪 `arrow_derivs` + `arrow_solve`（核 10 單核）。
  - 加速測試（`lab/gvaq_torch/proto_fast.R` + `lab/gvaq_bench/bench_fast.R`，核 10 單核，Cell 4、1、3）：
    - 路線 1（`lbfgs`）：聯合 $(\psi, \Phi)$ 用 `L-BFGS-B` + 收尾箭頭 Newton + Schur 補數 SE。
    - 路線 2（`profile`）：外層 `L-BFGS-B` on $\psi$ + 內層熱啟動批次每人 Newton（只算 `D`）+ 收尾 Schur SE。
  - 預期 / kill 門檻：對 `base_newt` 須滿足 `dELBO <= 1e-8`、`da <= 1e-6`、`dSE <= 1e-4`，且 Cell 1 與 Cell 3 加速 $\ge 2\times$。
- **結果（第一版：`factr = 1e2, pgtol = 1e-5`）【已驗證】**：
  - 單輪剖面：
    - Cell 1（$K=4, N=500$）：`fwd+grad 0.019s`、`D (14 passes) 0.157s`、`solve 0.064s`、**`A+C (166 passes) 2.302s`（佔 90.6%）**，總計 `2.542s`。
    - Cell 3（$K=4, N=1000$）：`fwd+grad 0.032s`、`D (14 passes) 0.300s`、`solve 0.109s`、**`A+C (166 passes) 4.170s`（佔 90.4%）**，總計 `4.611s`。
  - 路線 1（`lbfgs`，全部只補 1 步 polish）：
    - Cell 4：`6.27s`（**2.47×** vs `15.46s`），`maxgrad 1.0e-9`，`dELBO 1.6e-16`、`da 8.2e-10`、`dSE 5.7e-10`。
    - Cell 1：`5.90s`（**4.86×** vs `28.63s`），`maxgrad 4.0e-10`，`dELBO 0.0`、`da 1.3e-12`、`dSE 8.1e-13`。
    - Cell 3：`13.15s`（**2.42×** vs `31.82s`），`maxgrad 2.1e-9`，`dELBO 1.6e-16`、`da 1.1e-9`、`dSE 8.4e-10`。
  - 路線 2（`profile`）：失敗（外層試探步觸發 NaN 回傳 `g = 0`，提早終止；已棄用）。
- **判定**：路線 1 通過所有精度與加速門檻（精度達 $10^{-10}$–$10^{-16}$，Cell 1 比 `jaba_gvem()` 的 504.3 s 快 85×）。
- **狀態**：已進入 GE05 微調（收緊 `factr = 10, pgtol = 1e-6` 並清理檔案）。

---

### GE05 2026-12-09 實驗 `proto_fast.R` 精簡版（`factr = 10, pgtol = 1e-6`）驗證並啟動續跑
- **問題**：移除失敗的路線 2、只留聯合 `L-BFGS-B`（`factr = 10, pgtol = 1e-6`）+ 收尾箭頭 Newton + Schur SE，實測速度與精度是否穩定？
- **設定**：`lab/gvaq_torch/proto_fast.R` + `lab/gvaq_bench/bench_fast.R`，核 10 單核，Cell 4、Cell 1、Cell 3。
- **結果【已驗證】**：
  - Cell 4（$K=2, N=500$, 高相關）：`6.19s`（**2.48×** vs `15.32s`；`opt 1.97s + polish 1`），`maxgrad 5.9e-11`，`dELBO 3.2e-16`、`da 8.2e-10`、`dSE 5.7e-10`。
  - Cell 1（$K=4, N=500$, 高相關）：`6.30s`（**4.87×** vs `30.69s`；`opt 2.58s + polish 1`），`maxgrad 8.9e-11`，`dELBO 1.6e-16`、`da 3.7e-13`、`dSE 2.5e-13`。
  - Cell 3（$K=4, N=1000$, 高相關）：`13.02s`（**2.36×** vs `30.70s`；`opt 5.64s + polish 1`），`maxgrad 1.0e-9`，`dELBO 0.0`、`da 1.1e-9`、`dSE 8.5e-10`。
- **判定**：`L-BFGS-B` 快速進入二次收斂區（2–5.6 秒），只需 1 步箭頭 Newton 收尾就能把梯度壓到 $10^{-10}$ 並取得精確 Schur SE，穩定且完全通用。
- **狀態**：已完成。

---

### GE06 2026-12-09 實驗 純 torch GVAQ 論文 6 情境 × 100 次完整對標結果
- **問題**：純 torch GVAQ（前 178 次用 `proto.R`，後 422 次用 `proto_fast.R` 聯合 `L-BFGS-B` + 箭頭 Newton 收尾，兩者解一致至 $10^{-10}$）在論文全套 6 情境 × 100 次模擬上，是否全部通過 `plan.md` 事前寫定的 P1–P3 門檻？
- **設定**：`lab/gvaq_bench/run_sim.sh`（核 2–7，6 工作者），續跑 422 次耗時 24 分 48 秒；`summarise.R` 彙整全部 600 份 `.rds` 對照 `imps_poster_rtmb/report/performance.csv`（`GVAQ_hand_start_sumscore` 列與 `GVAQ` 列）。
- **結果【已驗證】**（`lab/gvaq_bench/results/summary.csv`）：
  | Cell | 情境 | MAB（torch vs 論文手寫 / `jaba_vi`） | 95% 涵蓋率（torch vs 論文） | 失敗率（torch vs 論文） | 單次中位時間 | P1 / P2 / P3 |
  |---|---|---|---|---|---|---|
  | 1 | K=4, N=500, 高 | `0.01272` vs `0.01116` / `0.01018` | `0.948` vs `0.950` | `0.00` vs `0.05` | `21.3 s` | TRUE / TRUE / TRUE |
  | 2 | K=4, N=500, 低 | `0.01186` vs `0.01449` / `0.01323` | `0.948` vs `0.947` | `0.00` vs `0.06` | `20.0 s` | TRUE / TRUE / TRUE |
  | 3 | K=4, N=1000, 高 | `0.00904` vs `0.00922` / `0.00900` | `0.948` vs `0.950` | `0.00` vs `0.01` | `145.3 s`* | TRUE / TRUE / TRUE |
  | 4 | K=2, N=500, 高 | `0.01117` vs `0.01055` / `0.01055` | `0.955` vs `0.952` | `0.00` vs `0.00` | `17.0 s` | TRUE / TRUE / TRUE |
  | 5 | K=2, N=500, 低 | `0.01283` vs `0.01111` / `0.01111` | `0.951` vs `0.954` | `0.00` vs `0.00` | `15.9 s` | TRUE / TRUE / TRUE |
  | 6 | K=2, N=1000, 高 | `0.00878` vs `0.00826` / `0.00826` | `0.951` vs `0.953` | `0.01` vs `0.00` | `107.2 s`* | TRUE / TRUE / TRUE |
  （*註：Cell 3 全部與 Cell 6 前 68 次為加速前 `proto.R` 的時間；Cell 1、2、4、5 皆為 `proto_fast.R` 的時間，與論文 RTMB `fit_va` 相當、明顯快於 `jaba_vi`。）
- **判定**：**6 情境 × 3 門檻（18/18）全數通過**。599/600 收斂，MAB `0.0088–0.0128`，95% 涵蓋率 `0.948–0.955`，純 torch（零 RTMB）完整重現論文表 1 的 GVAQ 結果。
- **狀態**：完成。
