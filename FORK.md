# 分叉紀錄

- 來源：jaba commit a5f2cd6（2026-12-07，分支 louis-engine，worktree api-consolidate）。快照在 checks/golden/jaba_a5f2cd6。
- 決定：TD03、TD06。實驗階段 jaba.torch 自己維護前端（內嵌式模式介面）、IR，以及外層 ELGM、cut、SMI、SAM。等兩邊成熟再討論要不要把語法和 IR 抽成獨立套件。
- 做法：第一個分叉 commit 原樣複製 jaba 的 R/、NAMESPACE、inst/。之後的修剪和改寫都是另外的 commit，用 `git diff <分叉 commit> -- R/` 就看得到和 jaba 的差異。
- 和 jaba 不同的地方都記在這裡：
  - DESCRIPTION：套件名改成 jaba.torch，Imports 加 torch。

## jaba 在分叉之後的改動（要不要跟進）

| jaba commit | 內容 | jaba.torch 狀態 |
|---|---|---|
| 58f9b7d（louis-engine，還沒 push） | louis.R newton_step() 的阻尼尺度從 max(abs(diag), 1) 改成逐元素 pmax(abs(diag), 1)。jaba lab-log E63。 | R/louis.R 還沒跟進。原型 lab/jaba_torch/jt_louis.R 已經是逐元素。 |
| 58f9b7d 之後的下一個（還沒 commit） | 逐元素 12 次都失敗時，退回 max 共同尺度再試一輪，針對 H 不正定、對角小、非對角大的情況。 | 等 jaba 給 hash。 |
