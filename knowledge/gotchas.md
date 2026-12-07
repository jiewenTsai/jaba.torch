# R torch 陷阱與寫法慣例（從 jaba 的實驗整理）

## 精度
- 一律 float64：`dt64 <- torch_float64()`，建張量時明確給 dtype。float32 達不到內層 Newton 的 1e-8 門檻（E47）。
- R 純量乘 0 維 float64 張量會得到 float32。E43 第一次跑 log det 因此差 4.4e-6。常數要先包成 float64 張量。

## 缺的功能
- R torch 0.17 沒有 vmap、jacfwd、hessian。逐列導數要靠批次和 HVP，或對「列加總」反傳再拆。
- 沒有稀疏 Cholesky。一般稀疏 Laplace 留在 jaba（RTMB）。
- 沒有 cbind 矩陣索引，改用 gather。RTMB 密度裡的 `which()` 加 `[<-` 散佈，改成堆疊後 gather（E50）。
- `igamma` 對形狀參數不能微分，沒有不完全 beta（見 design/torch-limits.md）。

## 效能
- 每個運算的 R 呼叫開銷 13 到 19 微秒（E46）。小模式時間主要是開銷，運算要盡量向量化成大張量。
- 按人分批比不分批快，也省記憶體（E53）。8 到 16 批是 2000 人的甜蜜點。
- 多執行緒只再快約 1.4 倍，受記憶體頻寬限制。
- `torch.threshold_call_gc`（GC_MB）影響很小（E53）。
- one-hot 選欄（和資料一樣大的張量）改成直接取欄，記憶體明顯降低（E53 的 TAN=0）。

## 分批的數學（E53）
- 對數概似、ψ 梯度、Louis Hessian 都是各人相加，可以逐批累加。
- log det 的導數：先算整體 H，固定 W = H⁻¹，每批只對 j_c + ½ tr(W H_c) 反傳，各批相加。多算一次 H，但總時間反而短。
- 外層 φ 只在先驗時，交叉項 ∂(∇_ψ J · v)/∂φ 只用先驗算。T1 原型把 φ 也可能出現在單位行的情況一起處理（GRM 的 cut）。

## 和 jaba 的介面
- jaba 產生的列程式（`model$make_unit_f()`）可以原樣 eval，只換它呼叫的函數：
  - `.d_*` 換 torch 版；
  - Laplace 變數包成 jpsi；
  - θ 包成 jnode；
  - 有維度的外層參數包成 jphi；
  - `.U %*%` 換成 index_add（E50）。
- 原型只支援 identity 變換，不支援不加索引的整個陣列。逐列迴圈、邊際化、CDF 直接拒絕。
- log-sum-exp：torch 直接用 `torch_logsumexp`。jaba 的 RTMB 版已改成減平均（E48），原本 `RTMB::logspace_add` 的高階導數很貴（E46）。torch 這邊沒有這個問題。

## 量測慣例
- 計時取 5 個彼此不同的新點，各點 fn 再 gr，取中位數。RTMB 同一輸入會回傳快取，torch 不會，但兩邊用同一套才公平。
- 峰值用 /proc/self/status 的 VmHWM，階段前寫 5 到 /proc/self/clear_refs 歸零。
- 單執行緒用 `taskset -c <核>`，4 執行緒用 `taskset -c 8-11` 加 `torch_set_num_threads(4)`。

## 2026-12-08 補充

- R torch 0.17 的 torch_tensor(暫存 R 矩陣)：當矩陣有一維是 1 時，會借用 R 的記憶體，GC 之後張量變成垃圾值（TE44）。分叉版的 tt()、tl() 一律 $clone()。
- 浮點底停止會繞過 gmax 檢查。只要方向壞掉，就會回傳沒收斂的眾數（audit_Z1b §1）。待修：加 gmax 上限和警告。
- R torch 的張量要等 R GC 才釋放，量記憶體峰值時要定期 gc()（TE47）。
- special_*、LDL、LU 在 R torch 裡只有內部函數，要用 getFromNamespace 取（TE49）。集中寫在一個檔案，加測試。
- R torch 沒有開放確定性演算法的開關（TE41）。
- TorchScript 已棄用，不要當加速路線（TL09）。
- R torch 很小的模式（單位數 < 30）每次求值是 0.01–0.03 s，主要是每個運算 13–19 µs 的呼叫開銷。樣板化在這種規模加速有限（Z7）。
