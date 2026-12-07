這個對話做 jaba.torch：jaba 的 torch 計算引擎，是獨立的套件。

背景：
- 我在另一個對話決定把兩個引擎分開。RTMB 對應 jaba，torch 對應 jaba.torch。jaba 以 RTMB 為主，torch 相關的都移到這裡。
- 交接資料在 /home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/jaba.torch/。
- 先讀 README.md，再讀 design/design.md 和 design/torch-limits.md。數字在 knowledge/results.md，陷阱在 knowledge/gotchas.md。

目前進度：
- T1 做到一半。jaba 產生的程式在 torch 上的 fn、gr 已經和 RTMB 一致，記憶體也過門檻。
- 整個 ML 慢，400 × 10 要 190 秒，RTMB 是 43 秒。看起來是內層 Newton 每次走約 25 步。

第一步：
- 先讀 lab/jaba_torch/ 的原型，跑 dbg_inner.R，找出內層 Newton 為什麼走這麼多步。
- 修好之後跑 N 2000 × J 20 的整個 ML，判 T1 的速度門檻。

規則：
- 用中文回覆，寫「模式」不寫「模型」。程式照 tidyverse 風格，用 <-，不用 ;。
- R 一律 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1，同時最多 6 個 R 工作者，ulimit -v 12 到 16 GB。不要改正在跑的 Rscript。
- 每個主張都先定 kill 門檻，已驗證和推論分開寫。實驗紀錄另開 lab-log。
- jaba 本身不要在這個對話改。需要 jaba 開放的東西列在 design/design.md 第 4 節，動到 jaba 匯出介面或預設值的要先問我。
- design/design.md 第 5 節的介面選擇還沒決定，先問我。
- 文獻先查 PubMed，統計期刊用 Crossref 核對，Consensus 只當備援。
