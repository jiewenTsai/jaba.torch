# S2：jaba 產生的程式碼能不能自動在 R torch 上跑（2026-12-07）

協調者通知 S1 已觸發停損，torch 路線停止。本報告依現有結果收尾；books 掃描在進行中被停止（見第 4 節）。
所有檔案在 `research/s2/`。快照 `snap`（commit 02d8fbf），torch 0.17.0，float64，單執行緒，`taskset -c 0`。

## 1. 路線：(a) 可行，已做出來

jaba 為 louis 產生的逐單位函數（`model$make_unit_f()`）每個密度一行：
`.llu <- .llu + as.vector(.U8 %*% .d_dtppcm_cols(x = y[.i8_i], eta = theta[person[.i8_i]], b[cbind(item[.i8_i], 1L)], ..., exp(log_a[cbind(item[.i8_i], 3L)])))`。

`jaba_torch.R` 不改寫這些式子，只讀出 `DENS` 部分，在遮蔽過的環境裡直接 `eval()`：

- `.d_*` 密度換成 torch 版（dnorm、dbern_logit、dtppcm_cols、dpcm_cols、dcatlogit_cols、dordlogit_cols）。
- Laplace 變數（psi）是 `jpsi` 物件：`[` 從一個扁平 psi 張量 gather，在單位列中展開到 θ 節點 [n_t, N]，並登記起來。
  louis 需要的逐（列, 節點）導數由 autograd 對這些登記的張量求得，等同手寫版的 `expand()` 技巧。
- θ 是 `jnode` 物件：`[` 回傳節點值 [n_t, N]。
- 有維度的外層參數（GRM 的 `cut`）是 `jphi` 物件：`[` 用 column-major 線性索引 gather。
- 單位加總用 `.U` 稀疏矩陣的列號做 `index_add`，不用 `%*%`。
- 索引、資料張量依呼叫順序快取（產生的程式碼沒有依資料分支，順序固定），第二次起不再計算 `cbind()`。

擋路的地方（都已繞過）：
1. R torch 沒有矩陣索引（`x[cbind(i, j)]` 會出錯）→ 包裝物件加 gather。
2. RTMB 版密度用 `which(x == k)` 加 `[<-` 散佈（`logit_pick`、`ord_cols`）→ torch 版改成堆疊後 gather（x 是資料，固定）。
3. `.U %*% dens` 是 Matrix 稀疏乘法 → 改成 `index_add`。
4. 沒做到的（原型限制）：只支援 identity 變換（`.tr_log`、`.tr_simplex`、`.tr_pd` 要 torch 版）；不支援不加索引就整個使用的 psi 或矩陣 phi；
   全域（先驗）部分假設逐列可分（psi 的 MVN 先驗要另算稠密 Hessian）；row loop、邊際化、設限 CDF 這幾行會被 `jt_prepare()` 拒絕。

`louis_auto.R` 是 `louis_torch.R` 的副本。演算法相同：Newton 搭配 Louis Hessian、Laplace logdet、伴隨梯度加交叉項。
手寫的 `rows_ll/obj_j/h_louis` 換成泛用版。B 用登記項的 `index_add` 散佈；C 和手寫版相同（D 矩陣、加權外積）。
psi 和 phi 的排列從 jaba 模式讀，不是手寫。

## 2. TPPCM（400 × 10，10 點）：驗證與計時（已執行）

驗證（對 `r_ref.csv`）：

| | fn rel | gr abs max | Newton 迭代 |
|---|---|---|---|
| 自動 p0 | 9.42e-16 | 2.93e-10 | 0 |
| 自動 p1 | 1.05e-14 | 2.52e-10 | 3 |
| 手寫 p0 | 7.54e-16 | 2.93e-10 | 0 |
| 手寫 p1 | 1.04e-14 | 2.52e-10 | 3 |

全部通過（fn ≤ 1e-8，gr ≤ 1e-6）。J 和 logdet 與 R 相同（4770、226）。

計時：新點 fn+gr 的中位數（5 點）。同一個工作階段內，手寫和自動交替執行（機器有其他負載，數字會飄）：

| 執行 | 手寫 (s) | 自動 (s) |
|---|---|---|
| 單次 | 0.28 | 0.256 |
| 第 1 輪 | 0.323 | 0.258 |
| 第 2 輪 | 0.356 | 0.268 |
| 第 3 輪 | 0.359 | 0.317 |

fn only 中位數：手寫 0.204、0.229、0.217、0.307；自動 0.193、0.197、0.205、0.248。
**停損（自動 > 2 × 手寫）：沒有觸發。** 自動版沒有比較慢，每輪都比手寫快 0.03–0.09 s。
推論（未量測）：原因可能是 gather 取代了手寫版的 one-hot [n_p, n_t, n_i, 4] 乘加，而且 B 用散佈，不必 `block_diag` 再重排。

## 3. 第二、第三個模式（已執行）

兩個都套進同一個 louis 演算法，per-model 不寫任何程式；參考值由 jaba 自己的 louis（RTMB）在同樣的固定中心產生（`m2_export.R`）。

| 模式 | 規模 | K（psi） | 驗證 p0 / p1：fn rel；gr abs | 自動 torch fn+gr 中位數 | jaba louis（RTMB）fn+gr 中位數（參考） |
|---|---|---|---|---|---|
| 2PL，隨機題目（log_a、b） | 500 × 20 | 40 | 6.15e-16 / 1.38e-15；5.68e-10 / 4.74e-11 | 0.135 s | 0.345 s |
| GRM，隨機 log_a，固定 cut（24 個外層參數在逐列式子裡） | 500 × 8 | 8 | 3.33e-16 / 7.65e-15；7.18e-12 / 1.86e-09 | 0.151 s | 0.396 s |

RTMB 欄是匯出程序裡跑一次的結果，不是交替執行的對照，只作參考。
GRM 也驗證了 phi 出現在逐列式子時的交叉項路徑；TPPCM 和 2PL 的 phi 只在先驗裡。

## 4. 產生的程式碼有多少會落到 row loop（已執行；books 只有一部分）

做法：`scan_golden.R` 照 `bench/golden/golden.R` 包住 `jaba()`，單一程序跑快照的整套測試，對每個建出的模式分類 `code_text`。
共 434 個模式，386 s。`golden.csv` 有 427 列，這裡多出的是同一測試中的重複建模。

| 結構 | 模式數 | 比例 | 對應 torch |
|---|---|---|---|
| 逐列迴圈（`for (.q in ... .rows)`） | 12 | 2.8% | 不行（要另寫） |
| 依層向量化的遞迴（`_L<lev>`） | 6 | 1.4% | 每層一個 op，可以 |
| 邊際化（`.lzs`/`.kz` 迴圈） | 27 | 6.2% | 類別數小時可以批次，要另寫 |
| CDF（截斷/設限，pnorm/pweibull 等） | 12 | 2.8% | 要 torch 的 ndtr/log_ndtr 等 |
| MVN／Wishart／inverse | 13 | 3.0% | 要 Cholesky 版 |
| `[<-` 散佈（決定性節點寫進陣列） | 80 | 18.4% | out-of-place `index_put`，可以 |
| 上面前五項任一（較難的） | 64 | 14.7% | |

- 有潛在變數的模式（laplace 或 quad）共 271 個，其中只有 2 個有 row loop。
- 12 個 row loop 來自 ar1、`pow`/`min` 例外、Wishart/`inverse`、ddirch、`jaba_register` 的自訂函數、blavaan CFA。
- 變換：`.tr_log` 170 個、`.tr_simplex` 10 個、`.tr_pd` 10 個（原型只支援 identity）。
- 密度：dnorm 335、dbern_logit 143、dgamma 27、dpois 26、其他 31 種各 ≤ 13。

**停損（> 30% 有 row loop）：沒有觸發（2.8%）。**

books（`scan_books.R`，只建不估計，逐敘述執行）在跑完 5 個腳本後依協調者要求停止。
結果：14 個模式（bugs/b06、b10_salm、b10_seeds、b10_surgical，depaoli/d03_bsem_crossload_factorscores），row loop 0 個。
其中 3 個（b06_ordinal 的 BUGS 累加寫法）是依層遞迴。其餘約 35 個 book 腳本沒有掃。

## 5. 若要做成正式功能的工作量（推論，未驗證）

- 泛用 torch 後端（本原型擴充）：補齊約 35 種密度的 torch 版、`.tr_log/simplex/pd`、`[<-`→`index_put`、整體使用的陣列，約 1–2 週。
- 設限 CDF、MVN 先驗的稠密 Hessian、邊際化：再 1 週。
- row loop（2.8%）：繼續用 RTMB。
- 已知風險：快取靠呼叫順序固定；R torch 每個 op 的固定成本約 13–19 µs，小模式不划算。

S1 已觸發停損（torch 4 執行緒對 RTMB 4 worker 只快 1.27 倍），所以以上只是紀錄，不建議投入。

## 檔案

`jaba_torch.R`（後端）、`louis_auto.R`（驅動）、`louis_torch_hand.R`（手寫版副本，只改輸出目錄）、`m2_head.R`、`m2_export.R`、`m2/`、`m3/`（參考值）、
`hand_st1.log`、`auto_*_st1.log`、`pair_*.log`、`run_pair.sh`、`scan_lib.R`、`scan_golden.R`、`scan_golden.csv/.log`、`scan_books.R`、`scan_books.csv/.log`（部分）。
