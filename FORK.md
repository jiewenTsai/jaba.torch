# 分叉紀錄

- 來源：jaba commit a5f2cd6（2026-12-07，分支 louis-engine，worktree api-consolidate）。快照在 checks/golden/jaba_a5f2cd6。
- 決定：TD03、TD06。實驗階段 jaba.torch 自己維護前端（內嵌式模式介面）、IR，以及外層 ELGM、cut、SMI、SAM。等兩邊成熟再討論要不要把語法和 IR 抽成獨立套件。
- 做法：第一個分叉 commit 原樣複製 jaba 的 R/、NAMESPACE、inst/。之後的修剪和改寫都是另外的 commit，用 `git diff <分叉 commit> -- R/` 就看得到和 jaba 的差異。
- 和 jaba 不同的地方都記在這裡：
  - DESCRIPTION：套件名改成 jaba.torch，Imports 加 torch。
