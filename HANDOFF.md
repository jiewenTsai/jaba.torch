# jaba.torch 交接（2026-12-08，換到 Antigravity 之前）

這份是給接手的人或代理看的入口：狀態、程式在哪、怎麼跑、下一步。細節都有連到原始檔。

先讀順序：
1. 本檔。
2. `design/leads.md`：所有線索的總表，包括已決定、待測、放棄、風險、等決定。
3. `design/design.md`：設計書。§0 是定位，§7.1 是任務順序和 kill 門檻。
4. `design/libtorch-depth.md`：哪些用 R torch、哪些要進 libtorch。§8、§9 是最新修正。
5. `design/torch-limits.md`：torch 算不了或還不能算的東西。
6. `FORK.md`：分叉版和 jaba 不同的每一個地方。
7. `knowledge/results.md`、`knowledge/gotchas.md`：數字和陷阱。
8. `lab-log/2026-12-07_jaba-torch.md`：完整實驗紀錄，只往後加。編號 TE 是實驗，TD 是討論，TL 是文獻。

## 1. 一句話定位

- jaba.torch 是 jaba 的分叉版，計算核心改用 R torch。
- 主線是 ELGM 三層巢狀估計：內層能力用積分，中層用 Laplace，外層是超參數。
- 招牌菜是 B 加 C：B 是確定性的 cut 後驗，C 是 SMI 的 η 路徑。
- 涵蓋目標是 Mplus 能配的模式。
- 原則：R torch 能做的就用 R torch。量到熱點，而且 C++ 快 3 倍以上，才進 libtorch。libtorch 也沒有的，留給 jaba（RTMB）。

## 2. 狀態總表

### 2.1 已完成並驗證

| 項目 | 結果 | 紀錄 |
|---|---|---|
| D1：jaba 產生的 Laplace 模式在 torch 上求值 | golden 435/435；R1 87/87（TD37 門檻），最大 g023 3.95e-11，是邊界案例 | TE31–TE36 |
| Z1：g040 求積失效改成報錯；依記憶體自動分批 | 記憶體 ≤ 1.19 倍 TMB | TE38、TE40 |
| Z1b：tt() 一律 clone、內層 active set、批數估計、g040 尺度門檻 | N 50000 的 ML 從 270 s 降到 95 s；golden、R1、測試全過 | TE50 |
| Z6：單一 ELGM 樣板的涵蓋率 | D1-87 是 96.6%；心理計量子集是 77.8%，門檻 80%，還沒過 | TE48 |
| 參數複製法算每人分數 | 跟逐人迴圈差 ≤ 7e-16，快 90–450 倍 | TE46 |
| R autograd_function 的二階導數 | 可行 | TE46 |
| AOTInductor | 只快 1.5–2 倍，沒到 3 倍，所以不採用 | TE45、TE47 |
| cut(from = …) 語法 | 已實作 | TE32 |

### 2.2 做到一半就暫停（2026-12-08 使用者要求暫停）

Z7：L0 ELGM 樣板（工程組）
- 預測和 kill 門檻已 commit（280de17），在 `lab/jaba_torch/eng_Z7.md` §1–§3。
- 實作寫了一半，這次交接一起 commit 成 WIP：
  - `R/torch_elgm.R`
  - `tests/testthat/test-torch-elgm.R`
  - `R/torch_core.R`、`R/torch_laplace.R`、`R/torch_louis.R` 有小改動
- 中間結果在 `lab/jaba_torch/z7_r1.log`、`z7_r1.csv`、`z7_time.csv`、`z7_scope.csv`。工程組還沒寫進 eng_Z7 §5，也還沒審查：
  - Z7-1 範圍：87/87 案都在範圍內。R1 全過，最大 c1 3.95e-11（g023）。沒有觸發 kill。
  - Z7-2 速度：golden 案例的加速中位數只有 1.50 倍，範圍 1.16–1.81，低於 5 倍門檻，所以 golden 這一半 **kill 成立**。
    - golden 案例都很小，單位數 6–21，每次求值 0.01–0.03 s，主要是呼叫開銷。
    - 三個合成的 N 10000 模式（SEM、2PL、GRM K=5）還沒量。kill 門檻有兩條，這是另一條。
  - Z7-3（AGHQ、分數的正確性）和 Z7-4（不退步）還沒跑。
- 接手時：
  - 先跑合成的 N 10000 速度，把 eng_Z7 §5 寫完。
  - 再決定 golden 這條 kill 怎麼處理。這要問使用者，因為門檻是事前寫定的，不能事後改。

Z1b 稽核（研究組）：`lab/research/review/audit_Z1b.md`，寫到 §3，§4 g040 還沒寫。
- §1 tt() 的影響：**kill 成立**。工程組說「收斂值不受影響」，這個推論被推翻。
  - 注入損壞時，浮點底停止會繞過 gmax 檢查，回傳沒收斂的眾數，gr 相對差到 1e-8。
  - 修好 tt() 之後，現在的程式碼沒有這個風險。但以前 D1 的數字不能排除受過影響。
  - 建議：浮點底停止時檢查 gmax ≤ √tol；回傳時 gmax > 1e3 × tol 就警告。
- §2 記憶體公式 max(1000, 330W²)：**kill 成立**。
  - GRM K=9 高估 1.53 倍，PCM K=5 高估 3.4 倍，SEM N 30000–50000 低估 0.67 倍。
  - 建議：依分配族分開配，配三個 N 點，或第一次求值時實測峰值。
- §3 active set：kill 沒觸發，讀碼和實測都沒有問題。
- §4 g040：還沒做。要用 TMB 重配 20 點，判斷不穩是模式本身還是 torch 的問題。

P2 模擬（研究組，協定 `lab/research/review/signature_M.md` §3.2）
- 跑了 120 個工作，總數是 6400：A 部分 12 格 × 200 次，B 部分 4 格 × 1000 次。
- 暫停時被一起停掉了。結果存在 `lab/research/review/taskU/p2_out/`，一個工作一個 rds。已存在的會跳過，所以可以續跑，續跑指令見 §4.4。
- 時間：每格前 20 次重複有 M = 2000 的參照臂，最貴，12 格一輪約 73 分鐘 CPU。還剩約 11 輪參照臂，兩個工作者約 7 小時。之後的重複多快還沒量過。
- 跑完後用 `taskU/p2_analyze.R` 分析，再寫 P2 報告。

### 2.3 排好但還沒開始

順序：Z7 → Z8 → T1b → T2a-2 → 後驗物件 → B+C（TD42、TD45）。

| 任務 | 內容 | kill 門檻 |
|---|---|---|
| Z8 | 交叉隨機效果改用 Schur 補數消去的精確 Laplace，不做稀疏 Cholesky。H = [[D_p, B], [Bᵀ, D_i]]，S = D_i − Σ B_pᵀ D_p⁻¹ B_p，log det H = Σ log det D_p + log det S | Z6 判為交叉的 13 案（`taskZ6/z6_verdicts.csv`）對 TMB 過 R1；記憶體 ≤ 1.5 倍 TMB |
| T1b | 大規模的 ML 時間和記憶體 | 時間只記錄（TD38）；記憶體 ≤ 1.5 倍 TMB |
| T2a-2、後驗物件、B+C | 見 design.md §7.1 | 同上 |

修 bug 的待辦（來自 Z1b 稽核）：
- 浮點底停止加 gmax 上限和警告。
- 記憶體公式依分配族重配。

### 2.4 等使用者決定

見 `design/leads.md` §6：
- Colab 方案，以及同不同意上傳原始碼。
- torch-limits.md:67 vmap 的措辭。
- 要不要回報 mlverse/torch：TE44 的 bug，以及請他們匯出 special_*、LDL、LU。這是對外動作，一定要先問。
- Z4：讀 4 篇 2026 年的 Laplace 論文。
- 外層格點批次實驗要不要排。
- 新增：Z7-2 golden 這條 kill 成立之後怎麼辦。

## 3. 程式在哪裡

| 路徑 | 內容 |
|---|---|
| `R/` | 套件原始碼。`torch_*.R` 是 torch 後端，其他是從 jaba a5f2cd6 分叉來的。`torch_elgm.R` 是 Z7 的 WIP |
| `tests/testthat/` | testthat 測試。`test-torch-*.R` 是 torch 的，`test-l1-*`、`test-l2-*` 是 cut 和求積的 |
| jaba-golden repo（`run_golden.R`、`golden/`；2026-12-15 從 `checks/` 搬出） | golden 檢核和凍結的參考值，包括 jaba 快照 `jaba_a5f2cd6`、`jaba_5028497` 和分叉版的參考值 `ref_fork_*` |
| `lab/jaba_torch/` | 工程組的任務報告 `eng_*.md` 和腳本，例如 D1、Z1、Z1b、Z7 的 R1 和時間 |
| `lab/jaba_torch/aoti_probe/` | AOTI 測試，已放棄，只當紀錄 |
| `lab/research/review/` | 研究組的稽核 `audit_*.md`、準備 `prep_*.md`，以及每個任務的資料夾 `task*/` |
| `lab/research/review/taskU/` | P2 模擬：`p2_run.R`、`p2_lib.R`、`p2_fast.R`、`p2_analyze.R`、`p2_out/` |
| `lab/INDEX.md` | 第一天以前的實驗資料夾索引 |

## 4. 怎麼跑

### 4.1 環境

- R 4.5，R torch 0.17.0，libtorch 2.8.0。torch 裝在 `/home/jw/R/x86_64-pc-linux-gnu-library/4.5`。
- 一律用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`ulimit -v 16000000`，用 `taskset -c <核>` 綁核。
- 同時最多 6 個 R 工作者。這台機器是共用的，核 9 是 jaba 對話在用。
- `JABA_SRC` 要指向分叉版本身，也就是這個資料夾。`lab/jaba_torch/run.sh` 的預設值指向舊的 jaba worktree，跑分叉版的腳本前要先 export。
- 不要改正在跑的 Rscript。

### 4.2 測試

```bash
cd jaba.torch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; ulimit -v 16000000
taskset -c 10 Rscript -e 'pkgload::load_all("."); testthat::test_dir("tests/testthat")'
# 只跑一個檔：testthat::test_file("tests/testthat/test-torch-laplace.R")
```

### 4.3 golden 和 R1

```bash
export JABA_SRC=$PWD
JT_ROOT=$PWD taskset -c 10 Rscript ../jaba-golden/run_golden.R rtmb            # golden，對分叉版參考值，435 案
cd lab/jaba_torch && taskset -c 10 bash run.sh z1b_r1.R    # D1 的 R1（TD37 門檻），87 案；輸出 z1b_r1.csv
taskset -c 10 bash run.sh z7_r1.R                          # Z7 樣板的 R1 和時間；輸出 z7_r1.csv、z7_time.csv
```

R1 門檻（TD37），兩條都要成立：
- c1：‖Δg‖∞ / max(‖g‖∞, 1) ≤ 1e-10
- c2：|Δg_i| ≤ 1e-6 · max(|g_i|, 1)

### 4.4 P2 續跑和分析

```bash
cd lab/research/review/taskU
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; ulimit -v 16000000
nohup taskset -c 6 Rscript p2_run.R 1 2 >> p2_run_w1.log 2>&1 &
nohup taskset -c 7 Rscript p2_run.R 2 2 >> p2_run_w2.log 2>&1 &
# 跑完後
taskset -c 8 Rscript p2_analyze.R
```

### 4.5 跑實驗的規則

- 每個主張都要先寫 kill 門檻並 commit，再跑。已驗證和推論分開寫。
- 結果記進 lab-log，只往後加。被推翻的條目保留，新條目寫「推翻 TExx」。
- 原本的分工是兩組互相檢查：工程組實作，研究組稽核。
  - 工程組用核 10，最多 2 個 R 行程。
  - 研究組用核 8。
  - P2 用核 6、7。

## 5. 文件知識庫

| 檔案 | 內容 |
|---|---|
| `design/leads.md` | 線索總表，接手時最該先看 |
| `design/design.md` | 設計書 |
| `design/libtorch-depth.md` | libtorch 深度盤點，L0–L3 |
| `design/torch-limits.md` | torch 的限制 |
| `knowledge/results.md` | 數字彙整，到 12-08 |
| `knowledge/gotchas.md` | R torch 陷阱，到 12-08 |
| `knowledge/links.md` | C2N 筆記和外部連結 |
| `lab-log/2026-12-07_jaba-torch.md` | 完整紀錄，TE01–TE51、TD01–TD46、TL01–TL09 |
| `lab/research/review/audit_*.md` | 每次稽核的報告 |
| `lab/jaba_torch/eng_*.md` | 每個工程任務的設計、預測和結果 |

C2N 筆記（Notion）：
- 第一天前段：https://app.notion.com/p/42fb14bcb6428172a22cc0c2adc6a6b9
- 第一天後段：https://app.notion.com/p/42fb14bcb64281f6b540c52f1fc42dba
- 第二天：https://app.notion.com/p/42fb14bcb64281349bd8e3b4ebea9042
- 線索總表：https://app.notion.com/p/42fb14bcb64281509d7ce952b96bcff5
- TE50、TE51 還沒傳。

## 6. 使用者的規則

- 用中文回覆，寫「模式」不寫「模型」。程式照 tidyverse 風格，用 <-，不用 ;。
- R 的執行緒、工作者數、記憶體上限照 §4.1。
- 每個主張先定 kill 門檻，已驗證和推論分開寫。實驗紀錄另開 lab-log。
- jaba 本身不在這裡改。需要 jaba 開放的東西列在 design.md 第 4 節。動到 jaba 匯出介面或預設值的要先問使用者。
- design.md 第 5 節的介面選擇還沒決定，要先問使用者。
- 文獻先查 PubMed，統計期刊用 Crossref 核對，Consensus 只當備援。
- git 只在本機，不 push。commit 只加自己的檔案，不用 `-am`。
- 對外動作要先問使用者，例如回報 bug、提 PR、上傳原始碼。付費牆的 PDF 不外傳。
