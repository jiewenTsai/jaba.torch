# louis 目標函數：RTMB、JAX、anvl、R torch 四方比較（2026-12-07）

目的：接續研究線的 JAX 上限測試（../jax/jax_ceiling.md），加上兩個純 R 的工具：anvl（R 編譯到 XLA）和 R torch（libtorch，即時執行）。
問題、資料、中心、點、計時方式都和 JAX 測試相同：TPPCM 400 × 10，seed 2026，中心固定在 p̂ 的動差中心，10 點。新點 p̂ + k·0.01（k = 1..5），每點重解內層，暖啟動用上一點的 ψ̂，取中位數。
演算法：louis_jax.py 的 Louis 結構版（逐列梯度 D、逐列 6 × 6 Hessian、π 加權得 B 與 C、隱函數梯度）。內層是不帶線搜尋的 Newton，|g| < 1e-8 停。

## 環境

- anvl 0.6.0.9000（GitHub main）、pjrt 0.8.0.9005、stablehlo 0.7.0.9000，裝在 job tmp/rlib。PJRT CPU 外掛 pjrt-cpu-fc31477，快取在 job tmp/research/anvl/cache。
- pjrt 要 protobuf 標頭檔，系統沒有。用 apt download 取同版本（3.21.12-8.2ubuntu0.4）的 libprotobuf-dev、protobuf-compiler、libprotoc32t64，解到 job tmp/research/anvl/proto，編譯時用 PKG_CONFIG_PATH 指過去。沒用 sudo，系統沒動。
- r-universe 只有 Ubuntu resolute 的 Linux 二進位版，noble 加 R 4.5 只能從原始碼編。CRAN 版 anvl 0.6.0 沒有 vectorize、pushforward、pullback，所以用開發版。
- R torch 0.17.0（預設套件庫原本就有）。
- 單執行緒：taskset -c 0；anvl 另設 XLA_FLAGS 和 JAX 那組相同。4 執行緒：taskset -c 0-3。

## 驗證（P-J1 門檻 fn 1e-8、gr 1e-6）

| 工具 | p̂ fn 相對差 | p̂ gr 絕對差 | p̂ + 0.05 fn 相對差 | p̂ + 0.05 gr 絕對差 |
|---|---|---|---|---|
| JAX | 9.4e-16 | 2.9e-10 | 1.0e-14 | 2.5e-10 |
| anvl | 9.4e-16 | 2.9e-10 | 1.0e-14 | 2.5e-10 |
| torch | 7.5e-16 | 2.9e-10 | 1.0e-14 | 2.5e-10 |

三個工具給出同樣的差距，所以剩下的差是 R 參考值本身的誤差。

## 時間（中位數，秒）

| 工具 | 執行緒 | fn + gr | 只算 fn | 對 RTMB（fn + gr） | 對 RTMB（只算 fn） | 第一次呼叫 |
|---|---|---|---|---|---|---|
| RTMB louis | 1 | 0.696 | 0.238 | 1 | 1 | 建物件 1.59 |
| R torch | 1 | 0.255 | 0.165 | 2.7 | 1.4 | 0.11 |
| R torch | 4 | 0.177 | 0.115 | 3.9 | 2.1 | 0.10 |
| anvl | 1 | 0.106 | 0.049 | 6.6 | 4.9 | 3.75（含編譯） |
| anvl | 4 | 0.085 | 0.043 | 8.2 | 5.5 | 2.74（含編譯） |
| JAX | 1 | 0.108 | 0.054 | 6.4 | 4.4 | 3.6（含編譯） |
| JAX | 4 | 0.068 | 0.040 | 10.2 | 6.0 | 1.9（含編譯） |

內層 Newton 步數：anvl、torch、JAX 每個新點都是 3 步。RTMB 是 2 步，起點用 predict_psi 外推。

## anvl 目前的缺口（開發版，2026-12-07）

| 運算 | 缺什麼 | 這次怎麼繞 |
|---|---|---|
| dot_general（矩陣乘法） | 前向規則 | 前向那層只放逐列 PCM，不含矩陣乘法 |
| max（歸約） | 前向規則 | 逐列 log-sum-exp 不減最大值（本資料 logits 不大） |
| scatter（取子集的反向） | 前向規則 | log_a 和 b 分開當參數，不取子集 |
| lu（determinant） | 反向規則 | log det 改用 Cholesky |

另外，形狀不同的陣列不會自動 broadcast，要先 reshape 再 nv_broadcast_to。長度 1 的陣列不等於純量，要用 nv_scalar。

## R torch 的陷阱

R 的純量乘上 0 維的 float64 張量，結果是 float32（`2 * torch_sum(x)`）。第一次跑 log det 因此差 4.4e-6，fn 相對差 1e-8。純量要乘在 1 維張量上，或用 float64 張量（`tt(0.5)`）。

## 解讀

- 〔測〕純 R 的路線也拿得到 JAX 的速度：anvl 單執行緒 0.106 秒，JAX 0.108 秒。
- 〔測〕torch 不編譯，仍比 RTMB 快 2.7 倍。所以 RTMB 慢不只是因為沒有融合，而是 TMBad 的磁帶是純量層級：400 × 10 × 10 × 3 個元素各是磁帶上的節點，三階磁帶更多。張量工具一次運算處理 12 萬個元素。
- 〔推〕XLA 的融合在 torch 之上再快約 2.4 倍（0.255 對 0.106）。
- 〔推〕這指向一個 RTMB 內可以先試的方向：TapeConfig(vectorize = "enable") 讓 TMBad 錄向量化的運算。rtmb-modeling 的實測是快 2 到 3 倍、失去稀疏性。louis 的磁帶本來就是逐列的小塊，代價可能不大。這和研究線提的 t2 純量磁帶、少叫 tp_wh 可以並行驗證。
- 公平性：JAX 版的 Newton 迴圈編進 XLA 的 while，anvl 和 torch 的迴圈在 R。RTMB louis 另有線搜尋、memo 和外推。三個張量版都是針對 PCM 手寫的，RTMB 版是從 BUGS 碼產生的通用程式。所以這些比值是上限估計。

## kill 門檻（新主張）

- A1「anvl 單執行緒和 JAX 同速」：重跑 louis_anvl.R st1，中位數和 0.108 秒差超過 30% 就推翻。
- A2「純量磁帶是 RTMB 慢的主因」：在 louis 的磁帶開 vectorize 之後 fn + gr 少不到 30%，就推翻（或至少說明主因在別處）。
- A3「torch 勝過 RTMB」：換一份較大的資料（例如 N 2000、J 20），torch 單執行緒若比 RTMB 慢，就推翻。

## 檔案

probe.R 到 probe5.R（能力探針與 log）、louis_anvl.R、louis_torch.R、anvl_*.log/.rds、torch_*.log/.rds、install*.log、build_dev.sh、fetch_dev.sh。
