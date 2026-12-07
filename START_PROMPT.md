這個專案做 jaba.torch：jaba 的分叉版，計算核心改用 R torch。之前在 Claude Code 做，2026-12-08 起改在這裡接手。

第一步：
- 先讀 HANDOFF.md，它是入口，裡面有狀態總表、程式位置、跑法和下一步。
- 再讀 design/leads.md，所有線索的總表。
- 數字在 knowledge/results.md，陷阱在 knowledge/gotchas.md，完整紀錄在 lab-log/2026-12-07_jaba-torch.md。

目前進度（細節見 HANDOFF.md §2）：
- Z7（單一 ELGM 樣板）做到一半：R1 87/87 全過，但 golden 案例只快 1.5 倍，觸發了 5 倍門檻的 kill。合成的 N 10000 速度還沒量。
- Z1b 稽核做到 §3：tt() 的影響和記憶體公式兩條 kill 都成立，g040 還沒做。
- P2 模擬做了 120/6400，可以續跑。
- 之後的順序：Z8（Schur 消去的精確 Laplace）→ T1b → T2a-2 → 後驗物件 → B+C。

規則：
- 用中文回覆，寫「模式」不寫「模型」。程式照 tidyverse 風格，用 <-，不用 ;。
- R 一律 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1，同時最多 6 個 R 工作者，ulimit -v 12 到 16 GB。不要改正在跑的 Rscript。
- 每個主張都先定 kill 門檻，已驗證和推論分開寫。實驗紀錄記在 lab-log，只往後加。
- jaba 本身不要在這裡改。需要 jaba 開放的東西列在 design/design.md 第 4 節，動到 jaba 匯出介面或預設值的要先問我。
- design/design.md 第 5 節的介面選擇還沒決定，先問我。
- 文獻先查 PubMed，統計期刊用 Crossref 核對，Consensus 只當備援。
- git 只在本機，不 push。對外動作（回報 bug、提 PR、上傳原始碼）要先問我。
