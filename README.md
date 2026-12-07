# jaba.torch 交接包（2026-12-07）

這個資料夾是 jaba.torch 的起點。jaba 的 torch 相關研究、程式、數據和筆記都從 jaba 搬到這裡，在另一個對話繼續做。

## 決定（使用者，2026-12-07）

- 兩個引擎分開：RTMB 對應 jaba，torch 對應 jaba.torch。
- jaba 這邊以 RTMB 為主。和 torch 有關的都移到 jaba.torch。
- jaba.torch 是另一個套件，依賴 jaba（前端、IR、程式產生、外層、ELGM、模組化都用 jaba 的），只換掉計算核心。

## 先讀哪些

2026-12-08 起，入口改成 `HANDOFF.md`（狀態、跑法、下一步）和 `design/leads.md`（線索總表）。下面是第一天的清單。

1. `design/design.md`：設計圖。套件架構、後端契約、jaba 要開放的東西、介面選項、分階段與 kill 門檻、目前進度。
2. `design/torch-limits.md`：torch 算不了或還不能算的模式和估計法，以及 R torch 上實測的特殊函數。
3. `knowledge/results.md`：到目前為止的數字（E42 到 E53，加上這次 T1 的初步結果）。
4. `knowledge/gotchas.md`：R torch 的陷阱和寫法慣例。
5. `knowledge/lablog_torch_excerpt.md`：jaba 實驗紀錄裡和 torch 有關的條目原文。
6. `knowledge/links.md`：C2N 筆記、文獻、jaba 的相關 commit。
7. `lab/INDEX.md`：每個實驗資料夾對應哪一條紀錄、怎麼重跑。
8. `design/backend-torch_jaba-018fffd.md`：原本放在 jaba 的設計筆記（jaba commit 018fffd），這裡保留原文。新的設計以 `design/design.md` 為準。

## 到新對話的第一段話

把 `START_PROMPT.md` 的內容貼給新對話。

## 環境

- R torch 0.17.0，裝在 `/home/jw/R/x86_64-pc-linux-gnu-library/4.5`（一般使用者 library）。libtorch 已下載。
- jaba 原始碼：原型用 `pkgload::load_all(Sys.getenv("JABA_SRC"))`。預設指向 jaba 的 worktree `jaba/.claude/worktrees/api-consolidate`（分支 louis-engine）。那個 worktree 可能被清掉，清掉後把 `JABA_SRC` 設成任何一份 louis-engine 分支（018fffd 之後）的 jaba checkout。
- anvl 和 pjrt 原本裝在 jaba 對話的暫存 library，那裡會被清掉。`lab/research/anvl/` 的腳本要重裝 anvl 才能重跑（E43 的比較用，jaba.torch 本身不需要）。
- 共用機器的規則：R 一律 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，同時最多 6 個 R 工作者，`ulimit -v` 12 到 16 GB。不要改正在跑的 Rscript。

## 這個資料夾不是什麼

- 還不是 R 套件，沒有 DESCRIPTION，也還不是 git repo。要不要 `git init`、要不要放 GitHub，由使用者決定。
- `lab/` 裡的路徑已經從 jaba 對話的暫存區改成這個資料夾。rds 檔裡存的舊路徑沒改，它們只是紀錄。
