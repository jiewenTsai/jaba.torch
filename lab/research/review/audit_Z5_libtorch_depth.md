# 審查任務 Z5：design/libtorch-depth.md（初稿）的深度指派（研究組，2026-12-08）

## 0. 事前預測與 kill 門檻（查證之前寫定，之後不改）

- **kill**：初稿任何一列的深度指派如果錯了，就列出來並附證據。例如某件事 L0 做不到卻標成 L0，或 libtorch 其實有卻標成 L2 或 L3。
- 研究組的事前預測（憑讀初稿與既有知識，尚未查證）：
  - Z5-P1：torchexport 確實是 mlverse 的工具。做法：C++ 部分另外編成共享函式庫，執行時才下載；CRAN 上只編 R 端的包裝。預測初稿 §5 大致對。
  - Z5-P2：Matrix 經由 LinkingTo 開放 CHOLMOD，可以用；CHOLMOD 沒有選擇性反矩陣，要自己寫；TMB 有自己的實作。預測初稿對。
  - Z5-P3：C++ 的 autograd::Function 支援二階，只要 backward 用可微的運算寫。預測初稿對。
  - Z5-P4：初稿漏掉的 Mplus 估計法預測至少有這些：MLR 以外的穩健變體（MLM、MLMV、MLF）、WLSMV／ULSMV 估計法本身（初稿只列了多分格相關）、TYPE = COMPLEX（分層、群集、加權）、多重插補與 plausible values、alignment、ESEM 旋轉、THREELEVEL 與 CROSSCLASSIFIED、缺失資料的 FIML（常態 SEM 逐型態）。
  - Z5-P5（kill 候選）：
    - 「作答時間 gamma 形狀和 beta 用 L2」**標錯**。gamma 和 beta 的密度只要 lgamma、digamma，都可以微分，L0 就夠；只有 CDF（設限、區間）才需要 igamma 或 betainc 對形狀的導數。Weibull 的 CDF 有閉式，也是 L0。
    - 其他列預測沒有錯，但「AGHQ L1」「兩層巢套 L1」是速度上的選擇，不是做不到：現在 L0 已經在做（torch_louis 的批次內層），應該改成「L0 可以，L1 是加速」。
  - Z5-P6：參數複製得每人梯度，在 2PL 上和逐人迴圈相同到 1e-12，記憶體多 U × k 個元素，可以忽略。

（以上 §0 在查證前寫定。以下是查證結果，2026-12-08。腳本和 log 都在 taskZ5/。）

## 1. 結論

- **kill 成立，有 3 列標錯**，另有 2 處要改寫法（見 §2）。
- **附帶發現（嚴重，已另外插報 main）**：R torch 0.17 的 `torch_tensor(<暫存 R double 矩陣>, dtype = float64)` 在矩陣有一維是 1 時（1×20、20×1）會借用 R 的記憶體。R 的 GC 回收來源矩陣之後，張量就變成垃圾值。
  - 機率約 0.5–1.3%（已驗證：taskZ5/z5_uaf3.R、z5_uaf4.R 和 log）。
  - 下列情況 0 次損壞：3×20、50×4、5×5、一般向量、仍被變數持有的矩陣、float32、加上 `$clone()` 的。
  - jaba.torch 的 `tt()`（R/torch_core.R:40）有 20 處呼叫，其中幾處傳的是暫存矩陣，例如：
    - torch_laplace.R:188 和 :193 的 `tt(sc[todo, , drop = FALSE])`、`tt(g_mat[todo, , drop = FALSE])`：active set 只剩 1 個單位時就是 1×d；
    - torch_louis.R:126 的 `tt(uq$log_c[u, , drop = FALSE])`：chunk 只有 1 個單位時是 1×Q。
  - 原因是推論：這類形狀轉置後剛好連續，R torch 少做了一次複製。
  - 建議：`tt()` 一律先 `as.vector()` 再 `$view()`，或加 `$clone()`；之後重跑 golden。
- 本次 §5 實測一開始的失敗就是這個 bug 造成的：Laplace 逐人迴圈 2/500 列錯。換成安全的建法之後，全部吻合。

## 2. 深度指派逐列判定（kill 清單）

| 列 | 初稿 | 判定 | 證據 |
|---|---|---|---|
| 作答時間「gamma 形狀和 beta 用 L2」 | L2 | **錯，應為 L0**。只有設限或區間 RT 要用 CDF 時，才需要 igamma 或 betainc 對形狀的導數 | gamma 對數密度對形狀的一階導數等於 log x − ψ(a)，二階導數等於 −ψ′(a)，兩者都與解析值吻合；beta 密度也可以微分（z5_special.log）。torch-limits.md 第 64 行也記載 lgamma 可微到三階 |
| 三階平均修正「一般情況要 L2」 | L0 或 L2 | **錯，應為 L0**（巢套 autograd） | lgamma、digamma、polygamma 都可以微分（torch-limits.md:64–65）。D1 本來就用 d 次反傳求 Hessian，再多一層 `create_graph` 就能得到三階 |
| 判斷規則「缺導數才到 L2」，以及 L2 定義為 C++ `torch::autograd::Function` | L2 = C++ | **錯**：R torch 本身有 `autograd_function()`，也支援二階導數 | z5_special.log：用 R 寫的 cube 函數，g = 3x²、h = 6x 都正確。只要缺的導數能用張量運算寫出來（級數、求積），就是 L0。C++ L2 只在以下兩種情況需要：導數要自訂迴圈或收斂判斷；或者為了速度 |
| 多分格相關「L2，或 L0 用 Gauss–Legendre」 | L2 / L0 | 對（初稿已經給了 L0 路線）。依上一列，L0 也可以用 `autograd_function` 包現成公式 | — |
| case-wise score 等「參數複製，不需要 vmap」 | L0 | **對（已驗證）**，見 §5 | z5_rep.log |
| AGHQ、內層 Newton「L1」；兩層巢套「L1，R 要補空或逐群迴圈」 | L1 | 不算錯，但要改寫法：「L0 可以做（D1 已經在做批次 Newton；ragged 補空也是 L0），L1 只是加速」 | 初稿自己的判斷規則是「能寫成大張量運算就 L0」，這幾列其實能寫 |
| 交叉隨機效果 L3 | L3 | 對 | §4 |

## 3. 第 1 點：torchexport 與 CRAN 建置（已驗證，讀原始碼，未安裝）

- **torchexport**（github.com/mlverse/torchexport，最後一次 commit 是 2024-12-06，版本 0.0.1.9000，不在 CRAN）是程式碼產生器。它把標了 `[[ torch::export ]]` 的函數包成三樣東西：`extern "C"` 介面、Windows 上的 `__declspec(dllexport)`，以及錯誤處理——所有 C++ 例外都 catch 下來，轉成 `<name>_last_error` 字串（torchexport/R/templates.R:11–61）。
- **CRAN 上確實有連結 torch 的套件**。CRAN torch 頁面的 Reverse linking to 列出 causalOT 和 torchvisionlib（0.8.0，2026-04-15 上架）。所以初稿 §5 說「無法在 CRAN 上編譯」要改寫。它們的做法是分成兩半：
  - `src/`（CRAN 編）：只 include torch 套件附的 `torch.h` 和 lantern 型別，不碰 ATen。張量以 `void*` 經 C 介面傳遞（torchvisionlib/src/exports.h）。
  - `csrc/`（CMake，不在 CRAN 編）：直接 `#include <torch/torch.h>`，連結 `torch::torch_install_path()` 那份 libtorch，編成 libtorchvisionlib.so。`.onLoad` 時用 `dyn.load` 載入（R/package.R:7–35）。
- **(a) Windows ABI**：
  - lantern 本身就是同一種隔離：`LANTERN_API extern "C" __declspec(dllexport)`；執行時用 `LoadLibraryEx` 或 `dlopen(RTLD_DEEPBIND)` 加 `GetProcAddress` 取函數指標；錯誤經 `lanternLastError()` 回傳（include/lantern/lantern.h:21–32、10512–10608）。
  - lantern 在 Windows 連結的是 PyTorch 官方的 `libtorch-win-shared-with-deps`（src/lantern/CMakeLists.txt:38–42）。
  - mlverse 文件把 R 端的工具鏈寫成「RTools on Windows」（modifying-source-code.Rmd:35）。
  - **我沒有找到原始碼或文件明寫「因為 MSVC 和 MinGW 的 C++ ABI 不相容」**。所以「C 介面加上例外轉字串，就是為了這個」是推論。不過證據一致：C++ 例外和 STL 物件都不跨邊界，只有 `void*`、純量和 C 字串跨過去。
  - 另外已驗證：Linux 上可以直接用 g++ 連結 R torch 附的 libtorch，編譯 12 秒，跑得起來（z5_dblbackward.cpp）。
- **(b) 預編二進位檔怎麼發行**（torchvisionlib）：
  - 放在 GitHub Releases，檔名是 `torchvisionlib-<套件版本>+<cpu|cu128>[+arm64|+x86_64]-<Linux|win64|Darwin>.zip`。v0.8.0 有 6 個：Linux 和 win64 各有 cpu、cu128；Darwin 有 arm64、x86_64。
  - CI 矩陣（.github/workflows/R-CMD-check.yaml:25–30）用 CMake 加 torchexport 建置；CUDA 用 Jimver/cuda-toolkit 12.8。
  - 下載：`.onLoad` 時，如果 torch 已裝而本身的 lib 沒裝，就呼叫 `install_torchvisionlib()`。非互動模式下要 `TORCH_INSTALL=1` 才會下載，可以用 `TORCHVISIONLIB_URL` 指向本機 zip（R/package.R:80–123）。
  - CUDA 版本：用 `torch::cuda_is_available()` 和 `torch::cuda_runtime_version()` 組出 `cu128`。
  - **R torch 版本不在檔名裡**，只靠 DESCRIPTION 的 `torch (>= 0.17.0)` 和發行時間對上。torch 升級（libtorch 換版）之後，舊的 zip 可能 ABI 不符，而且沒有檢查。我們的設計要補上：檔名帶 libtorch 版本，載入時比對 `torch:::torch_version` 之類的值。
- **(c) r-universe**：
  - 已驗證：建置在 GitHub Actions 上跑（torchvisionlib 的 `_buildurl` 是 github.com/r-universe/mlverse/actions/runs/…）。torch 0.17.0.9000 和 torchvisionlib 在 linux、mac、win 都建置成功。
  - 但 r-universe 建的只是 `src/` 那一半，csrc 的 zip 還是從 GitHub Releases 來。
  - 文件說建置環境「very similar to CRAN」，不能自訂工具或變數；只有 `bootstrap.R` 或 `.prepare` 會在 R CMD build 之前執行（docs.r-universe.dev/publish/troubleshoot-build.html §13.2–13.4）。
  - 文件沒有寫建置時禁止連網。runner 實體上有網路，但「在 configure 裡下載約 200 MB 的 libtorch 並編譯」沒有先例可循，也違反「不依賴自訂工具」的精神（推論）。
  - 工作量估計（推論）：照 torchvisionlib 的模式，自己維護 csrc、6 組 CI，並且每個 libtorch 版本發一次 Release。r-universe 只省下 R 端那一半。

## 4. 第 2 點：CHOLMOD 經由 Matrix（已驗證，讀標頭檔）

- Matrix 1.7-6 的 `inst/include/Matrix/stubs.c` 用 `R_GetCCallable("Matrix", …)` 開放 55 個函數，包括：
  - `cholmod_analyze`、`cholmod_analyze_p`、`cholmod_factorize`、`cholmod_factorize_p`；
  - `cholmod_solve`、`cholmod_solve2`、`cholmod_spsolve`；
  - `cholmod_updown`、`cholmod_change_factor`、`cholmod_factor_to_sparse`、`cholmod_submatrix`；
  - 還有 `sexp_as_cholmod_*` 轉換函數。
  - 在 DESCRIPTION 寫 `LinkingTo: Matrix` 就能在 C++ 裡用。
- **沒有選擇性反矩陣**：cholmod.h 裡沒有 inverse subset 或 Takahashi 函數，要自己寫。
- **TMB 的做法**：
  - TMB 1.9.25 的 DESCRIPTION 有 `LinkingTo: Matrix, RcppEigen`。TMB.so 只有 `R_GetCCallable` 的未定義符號，加上 80 個 `cholmod_*` 名稱字串，表示它經由 Matrix 的 stubs 呼叫 CHOLMOD。
  - 分解用 Eigen 的 `CholmodSupernodalLLT`；選擇性反矩陣是自己寫的 `SupernodalInverseSubset`（tmbutils/supernodal_inverse_subset.hpp），直接讀 supernodal factor 的內部陣列（super、pi、s、px、x）。
  - **只支援一階**：newton.hpp:1246 寫明「Inverse subset: order 2 not yet implemented」。
- 對我們的意義：
  - L3 的 log det 梯度要用到 inverse subset，要自己寫，或在授權允許下改寫 TMB 的版本。TMB 是 GPL-2，要先確認 jaba.torch 的授權相容（推論）。
  - SE 用 gr 的數值微分，所以不需要二階；但三階修正會需要。
  - CHOLMOD 只吃 double 的 `cholmod_sparse`，要在 at::Tensor 和 CHOLMOD 結構之間複製，而且只能在 CPU 上（推論）。

## 5. 第 3 點：C++ `torch::autograd::Function`（已驗證）

- 用法（torch/include/torch/csrc/autograd/custom_function.h:38–115）：
  - 繼承 `Function<T>`，寫 static `forward(AutogradContext*, …)` 和 `backward(AutogradContext*, variable_list)`，呼叫時用 `T::apply(...)`。
  - ctx 提供 `save_for_backward`、`saved_data`（存 IValue）、`mark_non_differentiable`、`set_materialize_grads`。
  - 預設 `is_traceable = false`。
- **二階導數**：只要 backward 用可微的 ATen 運算寫，二階就自動成立。實測 x³ 的 g = 3x²、h = 6x 都對。如果 backward 裡面 detach，二階時會報「does not require grad」（taskZ5/z5_dblbackward.cpp，連結 R torch 附的 libtorch 2.8 編譯）。
- C++ 沒有 Python 的 `once_differentiable` 裝飾器；要擋二階，就自己 detach。
- R 端的 `autograd_function()` 一樣支援二階（z5_special.log），所以 L2 用 C++ 寫只是為了速度。

## 6. 第 4 點：Mplus 估計法對照

來源：Mplus User's Guide 第 15、16 章（statmodel.com，PDF 建立於 2017-03-25，對應 Mplus 8）。c16 第 51–63 行是 ESTIMATOR 清單，第 18–43 行是 TYPE 清單，第 163–168 行是 INTEGRATION；c15 第 108、1515–1548、1577–1578 行分別是 DATA IMPUTATION、WEIGHT/STRATIFICATION/BWEIGHT、LAGGED/TINTERVAL。

初稿漏掉的項目和建議深度（深度是推論）：

| 項目 | 建議深度 |
|---|---|
| ESTIMATOR：MLM、MLMV（Satorra–Bentler 型的均值、變異數校正）、MLF（一階導數的 SE）、MUML | L0：都是 score 和 Hessian 的組合，靠參數複製得每人 score |
| WLS、WLSM、WLSMV、ULS、ULSMV、GLS 本身：第二階段的加權最小平方和它的卡方校正 | L0。初稿只列了第一階段的多分格相關 |
| TYPE = COMPLEX（WEIGHT、STRATIFICATION、CLUSTER、BWEIGHT） | L0：加權和 sandwich |
| TYPE = THREELEVEL、CROSSCLASSIFIED | 三層是 L0 或 L1（巢套）。交叉分類就是初稿第 4 類，L3 |
| TYPE = RANDOM（隨機斜率、潛在交互作用 XWITH） | 初稿的「非線性潛在」列已涵蓋 |
| TYPE = EFA、ESEM 與轉軸（Asparouhov & Muthén 2009，SEM 16:397–438，doi:10.1080/10705510903008204） | 轉軸是 R 迭代，L0 |
| ALIGNMENT（Asparouhov & Muthén 2014，SEM 21:495–508，doi:10.1080/10705511.2014.919210）和 MODEL = CONFIGURAL、METRIC、SCALAR | R 外層，L0 |
| 多重插補（DATA IMPUTATION、TYPE = IMPUTATION）和 plausible values（SAVE = FSCORES 配合 BAYES） | R 外層加 L0 |
| INTEGRATION = MONTECARLO、GAUSSHERMITE，以及 ALGORITHM = EM | 蒙地卡羅積分是 L0；EM 是 R 外層 |
| BOOTSTRAP、LRTBOOTSTRAP（TECH14） | R 迴圈，或把 B 當批次維度，L0 |
| BAYES：BSEM 的小變異數事前分配（Muthén & Asparouhov 2012，Psychol Methods 17:313–335，PMID 22962886） | 初稿只有 HMC 和 NUTS，沒提到 Mplus 預設的 Gibbs |
| DSEM（Asparouhov, Hamaker & Muthén 2018，SEM 25:359–388，doi:10.1080/10705511.2017.1406803；LAGGED、TINTERVAL） | 初稿已列 |
| 三層 DSEM（SEM 33:281–309，2026，doi:10.1080/10705511.2025.2608122） | 未列 |

文獻來源：PubMed 只收 Psychol Methods 那一篇；其餘 SEM 期刊的論文用 Crossref 核對 DOI、卷和頁碼，沒有用到 Consensus。

## 7. 第 5 點：參數複製得每人梯度（已驗證，核 8，單一 R 行程）

- 2PL，J = 10，k = 20。兩種邊際概似：
  - GH 21 點；
  - 一維 Laplace：先用不帶梯度的 Newton 找眾數，再做一步可微的 Newton，讓 dθ̂/dφ 在眾數處正確。
- 結果（taskZ5/z5_rep.log）：

| U | 路徑 | 複製法 | 逐人迴圈 | 複製法減迴圈的最大差 | 複製法減數值微分的最大差 | 各列加總減總梯度 | 峰值 RSS 增加 |
|---|---|---|---|---|---|---|---|
| 500 | GH | 0.008 s | 0.69 s | 0 | 9.5e-11 | 5e-15 | 15 MB |
| 500 | Laplace | 0.031 s | 3.5 s | 6.7e-16 | 1.3e-10 | 6e-15 | 1.8 MB |
| 2000 | GH | 0.018 s | 2.8 s | 0 | 8.6e-11 | 2e-14 | 25 MB |
| 2000 | Laplace | 0.036 s | 16.0 s | 6.7e-16 | 1.4e-10 | 2e-14 | 2.9 MB |
| 10000 | GH | 0.088 s | 未跑 | — | 5.8e-11 | 4e-14 | 144 MB |
| 10000 | Laplace | 0.066 s | 未跑 | — | 1.1e-10 | 4e-14 | 41 MB |

- 記憶體主要是 [U, Q, J] 的計算圖。複製出來的 [U, k] 本身只有 U × k × 8 B（U = 10000 時 1.6 MB）。
- 速度比迴圈快 90–450 倍。
- 套到 D1 現有程式上（推論，沒有實測）：
  - 每個單位的項（f、½ log det H、隱函數項 w）只依賴自己那一份 φ_i，所以可以直接複製。
  - 但全域項（φ 的事前分配、`glob`）不能複製，要另外加回去。
  - 隱函數梯度 w 已經是逐單位批次計算，所以不用改。
  - 要先修好 §1 的 `tt()` bug，否則每人分數會偶發錯誤。

## 8. 預測對照（研究組自評）

- Z5-P1：大致對，但說錯了一點：CRAN 上其實有連結 torch 的套件，因為 CRAN 只編 `src/` 那一半。
- Z5-P2：對。TMB 有自己的 inverse subset，而且只到一階——這點我事前沒有預測到。
- Z5-P3：對。另外，R 端的 `autograd_function` 也能做二階，這是事前沒想到的，也因此推翻了初稿 L2 的必要性。
- Z5-P4：對，實際漏掉的比預測還多（WLS 家族、BSEM、蒙地卡羅積分、bootstrap）。
- Z5-P5：gamma、beta 那一列預測要被 kill，結果成立。另外多 kill 了「三階修正要 L2」。
- Z5-P6：最後成立，但第一次實測看起來被推翻了（Laplace 的迴圈和複製法差到 1.2）。追查後，錯的是迴圈那一側，原因是 §1 的 R torch 記憶體借用 bug，跟方法本身無關。
