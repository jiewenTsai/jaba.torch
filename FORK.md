# 分叉紀錄

- 來源：jaba commit a5f2cd6（2026-12-07，分支 louis-engine，worktree api-consolidate）。快照在 checks/golden/jaba_a5f2cd6。
- 決定：TD03、TD06。實驗階段 jaba.torch 自己維護前端（內嵌式模式介面）、IR，以及外層 ELGM、cut、SMI、SAM。等兩邊成熟再討論要不要把語法和 IR 抽成獨立套件。
- 做法：第一個分叉 commit 原樣複製 jaba 的 R/、NAMESPACE、inst/。之後的修剪和改寫都是另外的 commit，用 `git diff <分叉 commit> -- R/` 就看得到和 jaba 的差異。
- 和 jaba 不同的地方都記在這裡：
  - DESCRIPTION：套件名改成 jaba.torch，Imports 加 torch。
  - 新檔 R/torch_core.R、R/torch_louis.R（TD12 commit 1，從 lab/jaba_torch/jt_core.R、jt_louis.R 搬來）：
    - 名稱 jt_* 改成 torch_*（torch_prepare、torch_layout、torch_evaluator、torch_chunks、torch_scatter、torch_hess_part、torch_louis_obj）；
      統計欄位 jt_stats 改名 torch_stats。
    - 拿掉 `library(torch)` 與頂層的 `dt64 <- torch_float64()`（改成函數 `dt64()`，套件載入時不碰 libtorch）。
    - `registerS3method("[", ...)` 三行改成 NAMESPACE 的 `S3method("[", jpsi)`、`jnode`、`jphi`。
    - NAMESPACE 加 `importFrom(torch, ...)` 22 個函數（codetools 掃出，加 torch_sigmoid、torch_get/set_num_threads）；不用 `import(torch)`。
    - 原型的 options(jt.*) 改名 options(jaba.torch_*)：ridge、debug、debug_inner、inner_tol、trace、warm_h、memo_floor、v_noJ，
      只給比較與除錯用，不寫進文件。批數改由 `control = list(torch = list(chunks = ))` 給（預設 8）。
    - 原型的 jt_install()（assignInNamespace 換掉 louis_dispatch）不搬，改成 louis_dispatch 裡的正式分派（commit 2）。

## jaba 在分叉之後的改動（要不要跟進）

| jaba commit | 內容 | jaba.torch 狀態 |
|---|---|---|
| 58f9b7d（louis-engine，已 push） | louis.R newton_step() 的阻尼尺度從 max(abs(diag), 1) 改成逐元素 pmax(abs(diag), 1)。jaba lab-log E63。 | 已跟進（和 beb9112 一起套用）。原型 jt_louis.R 本來就是逐元素。 |
| beb9112（louis-engine，已 push） | 逐元素 12 次都失敗時，退回 max 共同尺度再試一輪，針對 H 不正定、對角小、非對角大的情況。jaba 第二輪測試 301 區塊 0 失敗，p_bad 仍是 13 步。 | 已跟進：只套用 jaba 58f9b7d~1..beb9112 對 R/louis.R 的 diff，git apply 乾淨，沒有衝突。原型已請工程組補上。 |
