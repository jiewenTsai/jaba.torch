# louis 演算法在 JAX 的速度上限（研究線，2026-12-07）

目的：量同一個 louis 目標函數在 JAX 能快到哪裡，當作上限。不是要搬家。
程式狀態：louis-engine 的 commit 02d8fbf，worktree api-consolidate，用 load_all 載入，沒改套件檔。
資料：TPPCM 400 人 × 10 題、4 類別，seed 2026（job tmp/louis/x1.R 前 35 行）。p̂ 取自 elgm_fix.R。中心固定在 p̂ 的動差中心，10 點。
環境：R 單執行緒 BLAS，ulimit -v 12000000。JAX 0.10.0，float64，CPU，用 /home/jw/miniconda3/bin/python -I 執行。單執行緒時設 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" 並 taskset -c 0。4 執行緒時 taskset -c 0-3。
檔案（本資料夾）：r_export.R／.log（R 匯出與計時）、louis_jax.py、jax_st1*.json、jax_mt4*.json、rprof.out。
標記：〔測〕實測，〔推〕推論。只在 JAX 才做得到的標【只在 JAX】。

## 1. 結論

- 〔測〕同一個演算法（Louis 結構的 Hessian、隱函數梯度）在 JAX 單執行緒的 fn + gr 是 0.108 秒，R/RTMB 是 0.696 秒，比值 6.4。依決策規則落在 2 到 10 之間。
- 〔測〕R 這邊的時間 83% 在 TMBad 磁帶裡（Rprof 的 .External self time），R 層的編排（迴圈、rowsum、稠密 d_mat）只占約 17%。差距不在 R 的編排，在磁帶求值本身，主要是三階項磁帶 tp_t2（41%）與內層 Newton 每個節點的稀疏 Hessian 磁帶 tp_wh（23%）。
- 〔測〕JAX 若不用 Louis 結構，直接對 J 做 jax.hessian（60 維稠密），fn + gr 是 0.757 秒，比 R 的 louis 還慢。在同一個工具裡，演算法帶來 7 倍。工具本身（XLA 的融合與向量化）再帶來 6.4 倍。
- 判斷：Rcpp 的通用編排核心（log-sum-exp、π 加權的 D、Louis Hessian 的累加）最多省 17%，約 1.2 倍，不值得。留在 RTMB，減少磁帶的工作量。決策規則說中間地帶由 X8 的 Rprof 決定，本次的 Rprof 已經回答了這一點，X8 的完整配適 Rprof 只需確認（見第 5 節 K1）。

## 2. 驗證（P-J1）

| 點 | fn 相對差 | gr 最大相對差 | gr 最大絕對差 | ψ̂ 最大差 |
|---|---|---|---|---|
| p̂ | 9.4e-16 | 6.2e-7 | 2.9e-10 | 0 |
| p̂ + 0.05 | 1.0e-14 | 1.8e-11 | 2.5e-10 | 1.7e-11 |

- 兩點都過門檻（fn 1e-8、gr 1e-6）。p̂ 的相對差 6.2e-7 是因為 gr 本身只有 3e-4 量級，絕對差 2.9e-10。
- Louis 結構的 Hessian 和 jax.hessian 的稠密 Hessian 最大差 3.1e-13。
- 先驗項：louis 的 o 只含 ψ 的分布（log_a ~ N(mu_a, sigma_a)、b ~ N(mu_b, sigma_b)），不含外層參數的先驗。JAX 兩種都算，和 R 的 o = −8.28619745473 比，只含 ψ 的版本相符（差 1e-14），含外層先驗的是 −16.54。
- R 的 u_mat 和 mode + x / sqrt(h) 完全一致（差 0）。

## 3. 時間

所有數字都是 fn + gr，在新點 p̂ + k·0.01（k = 1..5）上，每點都要重解內層，取中位數。

| 實作 | 執行緒 | fn + gr | 只算 fn | 對 R 的比（fn + gr） | jit 編譯加第一次 |
|---|---|---|---|---|---|
| R/RTMB louis | 1 | 0.696 s | 0.238 s | 1 | 建物件 1.59 s |
| JAX，Louis 結構【只在 JAX】 | 1 | 0.108 s | 0.054 s | 6.4 | 3.6 s（只算 fn 1.8 s） |
| JAX，Louis 結構【只在 JAX】 | 4 | 0.068 s | 0.040 s | 10.2 | 1.9 s |
| JAX，稠密 jax.hessian | 1 | 0.757 s | 0.442 s | 0.92 | 4.3 s |
| JAX，稠密 jax.hessian | 4 | 0.562 s | 0.325 s | 1.24 | 2.3 s |

- R 同一點重複（memo 命中，不解內層，只重算 gr）：0.341 s。可以把它看成 R 的 gr 單獨成本。
- JAX 單一元件（單執行緒）：J 1.3 ms、∇J 1.9 ms、Louis Hessian 11.2 ms、稠密 Hessian 146 ms。
- 只看 fn 的比值是 4.4（單執行緒）。ELGM 的節點只要 fn，所以 ELGM 能從工具拿到的上限比 ML 小。

## 4. R 端的時間在哪裡（Rprof，5 個新點的 fn + gr，取樣 10 ms）

| 項目 | total time | 占比 |
|---|---|---|
| .External（TMBad 磁帶呼叫，self time） | 3.03 s | 83% |
| gt$tp_t2（gr 的三階項磁帶） | 1.49 s | 41% |
| tp_wh（內層 Newton，每個節點一次稀疏 Hessian） | 0.85 s | 23% |
| tp_h（逐列 Hessian，gr 補算 s_tp） | 0.46 s | 13% |
| tp_j | 0.24 s | 7% |
| tp_l | 0.06 s | 2% |
| 其餘 R 層（S4 分派、array、rowsum、add_at 等） | 約 0.6 s | 約 17% |

〔推〕JAX 快的原因不是少了 R 迴圈，而是三階導數與逐列 Hessian 由 XLA 編譯成融合、向量化的程式。TMBad 是逐運算的通用直譯磁帶。巢狀 jacfun 的磁帶更大，而且每個節點都要 force.update 再跑一次。

## 5. 內層 Newton 的步數

- 〔測〕新點：R 的 iters 是 3，louis 的 iters 是「在第幾次迴圈判定收斂」，所以實際走了 2 步 Newton，起點是 predict_psi() 的隱函數外推。JAX 從上一個 ψ̂ 直接起步，走 3 步完整 Newton。外推省下一步。
- 〔測〕p̂ + 0.05（R 在 p̂ 之後算）：R 的 iters 是 6，等於 5 步，因為非合併路徑會沿用舊 Hessian，每步較便宜但步數較多。JAX 走 3 步。
- 〔測〕JAX 從 ψ = 0 冷起步、沒有線搜尋時，50 步沒收斂。louis 的阻尼與線搜尋是必要的，JAX 版這裡只在近處起步才可靠。

## 6. 對工程線的建議（依可行性）

- 【RTMB 可做】t2 改成單一純量磁帶（讀書報告困境 2 的 C，Bell & Kristensen §3.3 p.17）。它是最大的一塊（41%）。
- 【RTMB 可做】內層 Newton 少呼叫 tp_wh。非合併路徑每次 hess_xl 要跑 n_t 次稀疏 Hessian。可以讓 eval_x 直接取 tp_h 的逐列 Hessian 再用 π 加總（合併路徑已經這樣做），或者在 Newton 減量很小時沿用舊 Hessian。哪一個比較快，要量。
- 【RTMB 要繞路】把 n_t 個節點放進同一條磁帶（DataEval 一次取整個 u_mat），減少 force.update 與呼叫次數。E37 量過每節點版本差不大，排在後面。
- 不建議：通用的 Rcpp 編排核心。依第 4 節，R 層只占約 17%。
- 【只在 JAX】XLA 的融合與向量化，以及 4 執行緒再快 1.6 倍。代價是 jit 編譯 2 到 4 秒，而且 JAX 版是針對 PCM 寫死的，不是從 BUGS 碼自動產生。〔推〕若要通用，得把 jaba 的 IR 編譯成 JAX 函數，等於另一個後端。

## 7. 新主張與 kill 門檻

- K1（差距在磁帶，不在 R 編排）：工程線 X8 對完整 ML 配適做 Rprof，非 .External 的 self time 若超過 40%，推翻 K1，Rcpp 編排核心重新列入考慮。
- K2（t2 是最大的單項）：t2 改成單一純量磁帶後，gr 的時間應少 30% 以上。少不到 15% 就推翻。
- K3（6.4 倍可重現）：同一台機器重跑 louis_jax.py，單執行緒 fn + gr 中位數和 0.108 s 差超過 30% 就推翻，比值要重算。
- K4（演算法比工具重要）：任何把 louis 搬到別的工具的提案，若不用 Louis 結構的 Hessian，預期不會比現在的 R 快。JAX 稠密版是 0.92 倍。若有人用稠密 AD Hessian 在別的工具做到 R 的 2 倍以上，推翻 K4。

## 8. 限制

- 只有一份資料、一台機器、一個點數（10）。
- JAX 版是手寫的 PCM，針對這個模式專用。louis 是從 BUGS 碼通用產生。這個不公平對 JAX 有利，所以 6.4 倍是上限的一個估計，不是承諾。
- 中心固定，沒有動差換中心。ELGM 每個節點約 0.9 秒，裡面含兩次換中心的內層求解，這次沒有在 JAX 重現。
- 沒有量記憶體。
- R 的 Rprof 取樣間隔是 10 ms（平台不支援 5 ms）。
