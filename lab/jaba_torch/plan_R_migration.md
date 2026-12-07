# 計畫：把原型搬進 R/，louis_dispatch 改成套件內部的後端選擇（design.md §5 的 A 案）

工程組，2026-12-07。行號指 jaba.torch commit 54453ff 的 R/（就是 jaba a5f2cd6 原樣）。
**TD12 已照這份計畫搬完**（commit 4c43c80、6949f68、33c0fcc、2440dc0、713b3fe），和計畫不同的地方：
- §2 第 5 點的 fork 保護不成立。已驗證（fork_autograd.log、fork_pkg.log）：父行程反傳過之後，子行程再反傳一定卡死，
  子行程先設 1 個執行緒也一樣。改成：這個行程用過 torch 就不 fork（`torch_cores()`，1 核加警告）。
- 沒有 Laplace 層的模式指定 "torch" 時照原路走，不報錯（層 C 要逐位相同）。
- 設定照使用者的決定放在 `control = list(torch = list(chunks = , threads = ))`。
- 各處改了什麼，記在根目錄的 FORK.md。

## 0. 分叉版的現況（已驗證）

- `pkgload::load_all(<jaba.torch 根目錄>)` 3.3 秒載入，命名空間叫 `jaba.torch`，匯出 24 個。
  原型要的內部函數都在：eng_par_list、sr_unit_info、unit_quadrature、eng_last_par、eng_random_index、eng_inner_hessian、louis_dispatch、eng_dense_block、match_method。
  小 Rasch ML 收斂（`load_fork.log`）。
- golden 抽 20 案（`run_golden_fork.R rtmb n:20`，JABA_SRC = 根目錄）：20 / 20 過，相對差 ≤ 2.9e-15（`golden_fork_n20.log`，
  結果檔 `checks/golden/result_rtmb_20261207_171100.csv`）。
- 但有兩個 runner 的問題，搬之前先修（都不在 R/）：
  1. `checks/run_golden.R` 的 `jaba:::match_method` 在分叉版找不到 jaba 命名空間時，會去載入**另外安裝的 jaba**。
     我另存 `lab/jaba_torch/run_golden_fork.R`，改成從已載入的套件取。原檔可能有人在跑，所以沒改。
  2. 436 案裡有 29 案的 rds 帶著指向 `namespace:jaba` 的閉包（`args[[1]]` 的 `.data@func`，`golden_ns_refs.log`）。
     readRDS 時 R 會載入安裝的 jaba，重播時這些閉包跑的是**安裝版的程式**，不是分叉版。
     抽到的 20 案裡有 g193，數值仍然一致，但原則上這 29 案驗的不是分叉版。
     修法：readRDS 之後，把環境是 `namespace:jaba` 的閉包改指到 `asNamespace("jaba.torch")`；並且用不含 jaba 的 .libPaths 跑，
     讓沒改到的地方直接報錯，不默默用安裝版。

## 1. 檔案怎麼搬

| 原型 | 套件 | 改什麼 |
|---|---|---|
| `jt_core.R` | `R/torch_core.R` | 拿掉 `library(torch)`，改 `torch::` 前綴或 NAMESPACE 的 importFrom（見 §3）。頂層的 `dt64 <- torch_float64()` 不能留：套件載入時就會碰 libtorch，沒裝 lantern 會讓整個套件載不起來。改成函數 `jt_dt64()`，或在 `.onLoad` 裡惰性建立。`registerS3method("[", "jpsi", ...)` 三行改成 NAMESPACE 的 `S3method("[", jpsi)` 等 |
| `jt_louis.R` 的 `jt_scatter`、`jt_hess_part`、`jt_louis_obj` | `R/torch_louis.R` | 名稱改成 `torch_louis_obj()` 等；`options(jt.*)` 改名 `jaba.torch_*`（chunks、trace、debug、inner_tol、ridge、memo_floor、v_noJ、warm_h）。只給比較用的選項（v_noJ、ridge 的 max / diag_only / max_abs、memo_floor）保留但不寫進文件 |
| `jt_louis.R` 的 `jt_install()` | 刪掉 | 改成 §2 的正式分派 |
| `jt_load.R` 的 `jt_adaptive_obj()` | 刪掉 | 套件內直接走 `adaptive_obj()`（casewise.R:798）→ `louis_dispatch()` |
| `jt_load.R` 的 `status_kb()`、`reset_hwm()`、`hwm_gb()` | 留在 lab 或 checks | 量測工具，不進套件 |
| `jt_needs.R` | 刪掉 | 分叉後都是同一個命名空間，不再需要 |

## 2. louis_dispatch 改成後端選擇（A 案）

1. `louis_control()`（R/louis.R:20）：`laplace_engine` 接受 `"torch"`，錯誤訊息同步改。
2. `louis_dispatch()`（R/louis.R:894 起）：
   - `engine == "torch"`：先跑 `torch_capable(model)`。它就是原型 jt_prepare 的拒絕條件：一個求積變數、一維單位、identity 變換、無邊際化、密度在支援清單內、沒有 `jaba.louis_shared`。
   - 不支援就 stop，訊息寫原因（design §5：明確指定就報錯，不退回）。
   - ψ 的 Hessian 不稠密（`eng_dense_block()` 為 FALSE，例如 C1 每人一塊）也 stop。
     TD05 第 3 條：稠密 torch 在 C1 比 TMB 慢 6 倍以上；N 1000 時跑了 12 分 48 秒沒跑完，TMB 是 18 秒。
     訊息建議改用 "tmb"。等 T1b 的批次區塊版做好再放行。
   - `"auto"` 永遠不選 torch（design §5 的建議）。
3. 後端物件加能力欄位：`obj$caps <- list(laplace_is = FALSE, shared = FALSE, casewise = FALSE)`。
   - `laplace_is_correction()`（R/louis.R:956）開頭檢查 `rc$caps$laplace_is`，FALSE 就 stop 並說明原因。現在 torch 物件的 is_corr 錯誤會被 tryCatch 吃掉，只剩一個誤導的 warning（TD05 第 2 條）。
   - casewise 的 `unit_score_hessian` 遇到 torch 物件也直接報錯（研究組 P-M2）。
4. `print.jaba_fit`（R/jaba.R:1555）：torch 後端印 "torch (dense Laplace, k = …)"，不要印 louis 的區塊數（研究組 Q4）。
5. fork 安全（TD05 第 5 條，已驗證：父行程 torch 執行緒 > 1 時，mclapply 的子行程一跑 torch 就卡死）。
   - mclapply 的呼叫點：R/bayes.R:389、:587，R/louis.R:977，R/latent.R:120。
   - 在這些地方，若 `model$laplace_engine == "torch"`，包一層 `function(...) { torch::torch_set_num_threads(1); f(...) }`。實驗證實這樣可行。
   - 另一個做法是 mclapply 之前把父行程設成 1，事後還原。
   - 加一個 L1 測試：父行程設 4 執行緒，`jaba_aghq(cores = 2)` 要在 60 秒內完成。

## 3. NAMESPACE

- NAMESPACE 目前是 roxygen 產生的（「do not edit by hand」）。torch 的函數用 `@importFrom torch ...` 寫在 torch_core.R 的 roxygen 區塊，再 `devtools::document()`。
- 不建議 `import(torch)`：torch 匯出上千個名稱，會蓋掉 RTMB 或 stats 的同名函數。現在已經 `import(RTMB)`，兩個整包匯入衝突的風險更大。
- 用到的 torch 函數大約 30 個：torch_tensor、torch_float64、torch_long、torch_zeros、torch_zeros_like、torch_stack、torch_broadcast_tensors、torch_logsumexp、torch_gather、torch_einsum、torch_matmul、torch_sum、torch_log、torch_expm1、torch_sigmoid、nnf_softplus、nnf_softmax、autograd_grad、with_no_grad、is_undefined_tensor、torch_set_num_threads 等。
  搬的時候用 codetools 掃一次，產生正確的清單。

## 4. 測試（tests/testthat，照 rtmb-testing 的分層）

| 層 | 檔案 | 內容 | 來源 |
|---|---|---|---|
| L1 | test-torch-dispatch.R | "torch" 在不支援的模式報錯；auto 不選 torch；C1 報錯；louis_shared 報錯；laplace_is 報錯 | TD05 2、3 |
| L1 | test-torch-fork.R | 父 4 執行緒、mclapply 2 核不卡 | TD05 5 |
| L2 | test-torch-louis-fixed.R | TPPCM 400 × 10 固定中心：fn 相對 ≤ 1e-10；gr 用 inner_tol 1e-12 對 RTMB 參考 ≤ 1e-8，預設容忍度 ≤ 5e-8 | t1_check、TD05 4 |
| L2 | test-torch-newton.R | 阻尼退路（test_ridge_fallback 的 5 條）；浮點極限停止不寫 memo；E 型案例記步數 | TD09、TE06 |
| L4 | test-torch-ml.R | TPPCM 400 × 10 整個 ML：\|Δnll\| < 1e-6、\|Δpar\| < 1e-3 SE、0 次 > 50 步的求解 | TD05 4 |
| L5 | golden 雙後端 | checks/run_golden.R torch 模式（修好 §0 的兩點之後） | design §6 |

2000 × 20 的速度與記憶體不放進 testthat，留在 checks/，照 TD10 的核分配跑。

## 5. commit 順序（每步都要能 load_all，golden 20 案不變）

1. 加 `R/torch_core.R`、`R/torch_louis.R`：只有內部函數，沒接線，行為不變。同時把 NAMESPACE 的 importFrom、S3method 補上。
2. 接線：louis_control 加 "torch"，louis_dispatch 分派，加能力欄位。L1 dispatch 測試。
3. L2、L4 測試。
4. mclapply 的 fork 保護與測試。
5. print 標示；FORK.md 記下所有和 jaba 不同的地方（louis_control、louis_dispatch、laplace_is_correction、bayes.R 和 latent.R 的 mclapply、print）。
6. lab/jaba_torch/ 的原型凍結，只留作紀錄。

## 6. 要使用者或協調者決定的

- 選項名稱用 `jaba.torch_*` 還是放進 `control = list(torch = list(chunks = 8, threads = 1))`。我建議 control：
  它跟著模式走，ELGM 和 cut 會原樣傳下去；options 是全域的，平行時會漏設。
- C1 要不要在 T1b 做批次區塊版（TD05 第 3 條）。不做的話，C1 永遠交給 TMB。
- 阻尼的預設：逐元素加 max 退路（和 jaba 58f9b7d 之後的版本相同）。研究組的情境 E 顯示軟方向非凸時最多慢 3.2 倍；
  max_abs 在真實的 2000 × 20 邊界點和逐元素差不多（19 對 18 步，dbg_memo）。我建議先和 jaba 一致。

## 7. 搬完之後的優先順序（TD11，對齊研究組 `lab/research/review/prep_T1b_T2a.md`）

研究組查到一件事（已驗證，讀碼）：torch 的掛鉤只在 `adaptive_obj()` 裡，也就是「SR 求積加 Laplace」的模式。
golden 裡的 cut 與 SAM 全部是 C1；多數又是純 Laplace（θ 或因素直接放 laplace()），jaba 在建模時就交給 TMB，現在的掛鉤碰不到。
所以「T2a 第一」要拆成兩段：

| 順序 | 階段 | 內容 | 檢核組（研究組 prep_T1b_T2a） | 依賴 |
|---|---|---|---|---|
| 1 | **T2a-1** | ELGM 逐點在稠密 louis 路徑上跑通：TPPCM 400 × 10，d = 6，product k = 3，729 點；laplace_is 要報錯；cores = 2 不卡（§2 的 fork 保護） | 層 A（P-T2-1、P-T2-1b、P-T2-2、P-T2-3）；層 C（P-T2a-9：torch 不介入的五案要和 RTMB 逐位相同，g189 要報錯） | §5 的 commit 1 到 4。只需要 laplace_engine = "torch" 接線和 fork 保護，不用等 T1b |
| 2 | **T1b** | 區塊對角 Laplace：批次 `linalg_cholesky_ex`（研究組已驗證可以反傳，逐塊回 info）；Hessian 存成 [n_blk, c, c]；同一個求積單位讀到的區塊要合併 | §1.1 的 11 個 golden 加 2 個合成；§1.4 的門檻；P-T1b-1 到 P-T1b-8。**速度與記憶體對 TMB 比（使用者決定）：時間 ≤ 2 倍、記憶體 ≤ 1.5 倍，超過就 kill，C1 留在 TMB** | T2a-1 |
| 2b | **D1** | 使用者決定：要。建模時另開掛鉤，讓純 Laplace 的模式（θ 或因素直接放 laplace()，jaba() 建模時交給 TMB）也能走 torch。現在這種模式指定 "torch" 由 `torch_needs_quadrature()` 報錯，D1 做好後改寫 | T1b 的區塊版加上純 Laplace 的 golden（g238 等） | T1b 之後；T2a-2 的前提 |
| 3 | **T2a-2** | cut ML（g242、g234、g301）、global SAM（g238，含 lavaan 參考值）、C1 的 ELGM（GLMM、g393、g025） | 層 B（P-M1、P-M3、P-M2 的 g289 要報錯） | T1b 與 D1 |

對計畫本身的修改：
- §2 第 2 點「C1 一律 stop」是 T2a-1 期間的行為。T1b 做好後，改成「區塊對角的 torch」。
- 區塊版的 log det 要斷言 dtype 是 Double。研究組又踩到一次 float32 陷阱：`2 * torch_log(diag)$sum()` 是 Float，要寫成 `$sum() * 2`。
- §4 的測試加上 T2a-1 的 ELGM 測試：後驗平均、SD、log p(y) 對 RTMB louis ≤ 1e-6；浮點極限停止 0 次。
- 研究組建議 T1b 的速度與記憶體門檻對 TMB 另訂（torch ≤ 2 倍時間、≤ 1.5 倍記憶體）。使用者已採用（TD12）：超過就 kill，C1 留在 TMB。
  TD11 說速度只當 kill 門檻，我同意他們的預測：C1 上 torch 不會贏 TMB。T1b 的目的是讓 C1 能進 torch 的管線，不是求快。
