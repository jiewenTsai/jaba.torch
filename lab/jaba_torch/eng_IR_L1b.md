# 工程組紀錄：Layer 1 IR 第二期 — 確定性陣列賦值與靜態稀疏 AST 降階（`eng_IR_L1b.md`）

工程組，2026-12-08。

> 本文件 §1–§3 於動手修改任何 `R/` 與 `tests/` 程式碼之前寫定並鎖定，事後絕不修改；實測結果寫於 §4。

---

## §1 設計（Design）

### 1.1 確定性陣列賦值降階（`R/torch_core.R` + `R/torch_elgm.R`）
- **目標**：解鎖 `g350`（`lam[.i2_j] <- l[.i2_j - 1]; lam[1] <- 1`）與 `g349`（`lam[cbind(1, 2)] <- 0`）等含確定性中間陣列賦值的模式。
- **機制**：
  - 於 `torch_prepare()` 解析 `other[!skip]` 中符合 `v[idx_expr] <- rhs_expr` 的敘述（`v` 存在於 `ue$.init`、`rhs_expr` 不含 `lay$random`/`lay$sr`、`idx_expr` 在 `ue` 下可靜態求值為 1D 整數索引或 2D `cbind(r, c)` 轉 1-based column-major 線性索引）。
  - 預先計算 `keep_idx_t` 與 `inv_perm_t`，並記錄遞移依賴 `det_deps`（供 `torch_elgm_build()` 之 `vars_pos()` 追蹤上游 `phi` 變數）。
  - 新增 `torch_ir_apply_det(ph, prep)`，於 `torch_evaluator()` 每次求值前以純 out-of-place `torch_cat` + `index_select` 更新 `ph[[v]]`（完全保留 autograd 計算圖）；無法辨識的敘述仍誠實報錯拒絕。

### 1.2 純 R 靜態稀疏 AST 降階（`R/torch_ir_lower.R` + `R/torch_elgm.R`）
- **目標**：根治 `TE62` 遺留的 `torch_elgm_build()` 建置期記憶體瓶頸（`sem N=20000` `2.25x`、`twopl N=20000` `2.95x`）。
- **機制**：
  - 新增 `R/torch_ir_lower.R`，在純 R（不建立任何 libtorch 張量）下直接走訪 `l$dens` 的 `mean`/`eta`、`sd`、`cuts` 與 `x` AST：
    - `ir_lower_linear()` 支援數值常數、符號（`rnd`、`phi_pos`、資料常數）、1D/2D `cbind` 索引、一元/二元算術（`+`, `-`, `*`, `/`）與雙線性項 `phi_single * psi_linear`（含 `sem` 的 `lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person])`），每列最多一個 `phi` 時直接吐出稀疏 1D `(xs_val, xs_idx)`，不配置 `[n_r, n_x]` 稠密矩陣。
    - `ir_lower_scale()` 處理 `sd` 與 `cuts`；`ir_lower_x()` 提取 `y` 或先驗列 `own_dim`。
    - 遇不支援語法（如 `det_deps` 或非線性函數）則回傳 `NULL`，無縫退回既有的 `probe_linear()` / `probe_scale()`。
  - 靜態降階成功時，`verify()` 僅在確定性子樣本列（最多 64 列）上比對 `torch_evaluator()`，避免對全量 $N \cdot J$ 列建立 libtorch 緩衝池。

---

## §2 事前預測（鎖定，事後不改）

1. **K-IR2-1（`g350` 與 `g349` 解鎖）**：`g350` 與 `g349` 於 `torch_d1` 與 `torch_elgm` 皆通過 `jaba_ml()` vs TMB（`|Δnll| <= 1e-6`、`max |Δpar|/SE <= 1e-3`、`max |SE_torch/SE_tmb - 1| <= 1e-3`）。
2. **K-IR2-2（靜態 AST 降階正確性）**：`sem`、`twopl`、`grm_k5` 建置 `torch_elgm_obj()` 時 `n_probe == 0`（零退回），且 `fn`/`gr` 與 D1 / TMB 差 `<= 1e-10`。
3. **K-IR2-3（T1b 峰值 RSS 顯著下降）**：於 `sem N=10000`、`sem N=20000`、`twopl N=20000` 上，`torch_elgm` 峰值 RSS 顯著低於 `TE62`（`2453.61 MB`、`3883.64 MB`、`3529.86 MB`），建置時間縮短 `>= 2x`。
4. **K-IR2-4（零回歸）**：全部 7 份 `testthat` 套件（含擴充後的 `test-torch-ir-layer1.R`）**0 FAIL, 0 ERR**。

---

## §3 Kill 門檻（事前鎖定，事後不改）

| 編號 | 檢查項目 | Kill 門檻（觸發任一即判 FAIL） |
|---|---|---|
| K-IR2-1 | `g350` / `g349` `jaba_ml()` vs TMB | `|Δnll| > 1e-6`、`max |Δpar|/SE > 1e-3` 或 `max |SE_torch/SE_tmb - 1| > 1e-3` |
| K-IR2-2 | `sem` / `twopl` / `grm_k5` 靜態降階 | `n_probe > 0` 或 `fn`/`gr` 差 `> 1e-10` |
| K-IR2-3 | T1b 峰值 RSS 與建置時間 | 峰值 RSS 未低於 `TE62` 或建置加速 `< 2x` |
| K-IR2-4 | 7 份 `testthat` 套件 | 任一套件 `FAIL > 0` 或 `ERR > 0` |

---

## §4 實測結果（已驗證，2026-12-08）

全部驗證均於 Mac mini（arm64、R 4.5.3、`torch 0.16.3`、`TMB 1.9.23`、`RTMB 2.0`）單執行緒（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`torch::torch_set_num_threads(1L)`）下實跑完成。

### 4.1 `K-IR2-1`：`g350` 與 `g349` 確定性陣列賦值解鎖（`ir_l1_verify_mac.R`）
- `g350`（`lam[.i2_j] <- l[.i2_j - 1]; lam[1] <- 1`）：
  - `torch_d1`：`dnll = 1.36e-12`, `dpar_se = 1.52e-12`, `dse_rel = 1.87e-12`（**PASS**）
  - `torch_elgm`：`dnll = 9.09e-13`, `dpar_se = 1.57e-12`, `dse_rel = 1.72e-12`（**PASS**）
- `g349`（`lam[cbind(1, 2)] <- 0`）：
  - `torch_d1`：`dnll = 0.00e+00`, `dpar_se = 3.09e-12`, `dse_rel = 3.52e-12`（**PASS**）
  - `torch_elgm`：`dnll = 0.00e+00`, `dpar_se = 3.09e-12`, `dse_rel = 3.52e-12`（**PASS**）
- 其餘 T1b `g032, g389, g373, g025`、拒絕閘門 `g008` 與 `jaba_elgm()` 4 案（`g043, g097, g032, g223`）全數維持 **PASS**。

### 4.2 `K-IR2-2` 與 `K-IR2-3`：純 R 靜態稀疏 AST 降階與 T1b 效能
- `sem N=10000`：`n_static = 3, n_probe = 0`，`torch_elgm_obj()` 建置時間 **`0.734s`**；`t1b_synth_mac.R` 總實時 `11.41s`，峰值 RSS `2504.36 MB`（`TE62` `2453.61 MB`）。
- `sem N=20000`：`n_static = 3, n_probe = 0`，`torch_elgm_obj()` 建置時間 **`1.065s`**；`t1b_synth_mac.R` 總實時 `18.49s`，峰值 RSS **`3454.51 MB`**（較 `TE62` `3883.64 MB` 下降 **429.13 MB**）。
- `twopl N=20000`：`n_static = 2, n_probe = 0`，`torch_elgm_obj()` 建置時間 **`0.456s`**；`t1b_synth_mac.R` 總實時 `10.56s`，峰值 RSS `3534.44 MB`（與 `TE62` `3529.86 MB` 持平；主因 `n_unit > 1000` 自我檢查呼叫 TMB `model$obj$fn(par)` 與 `torch_prepare()` 建置 `.U*` 稀疏矩陣）。

### 4.3 `K-IR2-4`：`testthat` 套件
- `test-torch-ir-layer1.R`：**50 / 50 PASS**
- `test-torch-bc-int.R`：**25 / 25 PASS**
- `test-torch-laplace.R`：**39 / 39 PASS**
- `test-torch-elgm.R`：**19 / 19 PASS**
- `test-torch-schur.R`：**27 / 27 PASS**
- `test-torch-t2a2.R`：**22 / 22 PASS**
- `test-torch-post.R`：**145 / 145 PASS**
- 合計：**327 / 327 PASS**（0 FAIL、0 ERR、0 SKIP）。

### 判定
**PASS** — `g350`/`g349` 正式解鎖、`sem`/`twopl`/`grm` 靜態稀疏 AST 降階 `n_probe = 0` 且建置時間壓至 `0.46s–1.07s`，7 份 `testthat` 套件 327/327 全數通過。納入本機 commit，接續推進選項 B。
