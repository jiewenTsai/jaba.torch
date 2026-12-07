# 心理計量模式與估計要扎根 libtorch 到什麼程度（2026-12-08，盤點初稿）

使用者決定（TD40）：如果要經營這一塊，可以做需要編譯的套件，或提供編譯好的版本。

這份是 Claude 的初稿。標「已驗證」的是本機實測，其餘是推論，等研究組審查。

依據：
- torch-limits.md（golden 434 個模式的掃描、特殊函數探針）。
- TE38、TE40（Z1 與審查：R 端 apply 和 Tensor_slice 佔 40%）。
- prep_T1b（R 呼叫 torch 的開銷約 30% 以上）。
- TE41、TE42、TL09（R torch 沒開放的 libtorch 功能，TorchScript 已棄用）。

## 0. 已知事實（已驗證）

- R torch 0.17.0 附完整 libtorch 2.8.0：`lib/` 有 libc10.so、libtorch_cpu.so，`include/` 有 ATen、torch、c10 標頭檔。編譯套件可以直接連結這一份。
- jit_trace 在 2PL 內層 Newton 小測快 4 倍，結果相同。但 TorchScript 已棄用，只能當可選加速。
- CPU 上沒有稀疏求解：`aten::_spsolve` 在 SparseCPU 報錯。libtorch 本身就沒有稀疏 Cholesky。
- igamma 和 gammainc 對形狀參數不能微分。沒有 betainc。
- R 端沒有 vmap、前向 AD 的層級管理，也沒有確定性演算法開關。這些 libtorch 裡有，但我們不打算用（見第 3 節）。

## 1. 四個深度

| 深度 | 內容 | 用什麼寫 |
|---|---|---|
| L0 | 少數大張量運算就能表達的計算 | R torch |
| L1 | 熱點迴圈：小運算多、每輪要判斷收斂。只用 ATen 現有運算，不加新數學 | C++ 擴充，連結 libtorch，呼叫 at::Tensor 和 at::linalg_* |
| L2 | libtorch 缺的導數或函數：自訂 autograd Function | C++，torch::autograd::Function |
| L3 | libtorch 沒有的結構化線性代數：連結外部程式庫，自己寫反傳 | C++，例如經由 Matrix 套件的 LinkingTo 呼叫 CHOLMOD |

判斷規則：
- 先問「能不能寫成少數幾個大張量運算」。能，就留在 L0。
- 不能，而且 R 端開銷是瓶頸（每輪很多小運算、要判斷收斂），就到 L1。
- 缺導數才到 L2。缺結構化分解才到 L3。

## 2. 模式盤點

| 模式 | 例子 | 結構類別（TD40） | 深度 | 理由 |
|---|---|---|---|---|
| 二元 IRT | Rasch、2PL、3PL、4PL | 1 線性預測量 | L0，內層 Newton 用 L1 | η = ν + Λz，Hessian 是 Λᵀ diag(w) Λ，一個 einsum |
| 多元計分 IRT | GRM、GPCM、PCM、NRM | 1 | L0，內層 L1 | 序位切點用 cumsum。NRM 每題 K 維，W 是 K×K 區塊，仍是 einsum |
| CFA、SEM、MIMIC、多群組、DIF | 常態指標 | 1 | L0 | 常態時有閉式邊際概似，不需要 Laplace。結構路徑放進 Σ(φ) |
| MIRT、bifactor、testlet | d ≤ 8 | 1 | L0 求積，內層 L1 | bifactor 和 testlet 要降維求積（二層求積），張量形狀固定，L0 可以做 |
| 潛在類別、CDM、混合 IRT、ZIP | LCA、DINA、G-DINA、混合 Rasch | 1 加離散潛在 | L0 | logsumexp 對類別加總，向量化 |
| 作答時間 | 對數常態 RT、Weibull、設限 | 1 | L0 | gamma 和 beta 的密度對形狀可微到二階（Z5）。只有設限 RT 要用 CDF 時缺導數，用 R 的 autograd_function 自己寫 backward，仍是 L0 |
| 有序類別多變量 probit（WLSMV 的多分格相關） | tetrachoric、polychoric | 有限資訊 | L2，或 L0 用 Gauss–Legendre 組 | 要二元常態 CDF 和導數，libtorch 沒有。Mplus 預設會用，涵蓋目標要有 |
| 非線性潛在 | 潛在交互作用、二次項 | 2 每人非線性 | L0（D1 的 d 次反傳），內層 L1 | 每人一塊 d×d，autograd 可以 |
| 兩層巢套 | 多層次 SEM、多層次 IRT | 3 箭頭形 | L0 可以做，L1 是加速 | 每群人數不同（ragged），批次 Schur 補數在 R 要補空或逐群迴圈 |
| 縱貫與狀態空間 | 潛在成長、AR、DSEM | 2 或 3 | 潛在成長 L0；遞迴型 L1 | Kalman 類遞迴是逐時間點迴圈，R 端開銷大 |
| 交叉隨機效果 | 隨機題目、評分者、CCREM | 4 交叉 | L3，或留在 jaba（RTMB） | 要稀疏 Cholesky、log det 和選擇性反矩陣，libtorch 沒有 |
| 神經網路延伸 | μ = g(x)、NN 反應函數、VAE 計分 | 1 或 2 | L0 | nn_module、luz 都在 R torch |

## 3. 估計法與工具盤點

| 估計法或工具 | 深度 | 理由 |
|---|---|---|
| 固定節點求積（GH） | L0 | [U, Q, J] 一次運算 |
| 適應性求積（AGHQ，每人置中） | L0 可以做，L1 是加速 | 每人要先找眾數，是迴圈加收斂判斷 |
| 內層 Laplace Newton，含 active set（只算未收斂單位） | L0 可以做，L1 是加速 | Z1 審查量到 R 端佔 40%，這是最大的熱點 |
| log det 的隱函數梯度 w | 第 1 類 L0 閉式；一般情況 L0 的 d 次反傳，可移到 L1 | 第 1 類只需要 f 對 η 的三階導數，逐元素純量 |
| 外層最佳化（nlminb）、眾數閘門 | R | 每次求值才呼叫一次，R 開銷可以忽略 |
| ELGM 和 AGHQ 外層格點 | R 安排，求值 L0 加批次維度 | torch 的優勢在把 G 個格點當一個維度（TD40 第 3 點） |
| SE（gr 數值微分）、Louis | L0 | 已在 R torch 做，k² 項向量化 |
| case-wise score、sandwich、IPCR、分數檢定 | L0 | 把全域參數複製成每人一份 [U, k]，一次反傳就得到每人梯度。Z5 已驗證：GH 和 Laplace 與逐人迴圈差 ≤ 7e-16，快 90–450 倍，N 10000 記憶體 41–144 MB |
| cut、SMI、SAM、B+C、後驗物件 | R 加 L0 | 邏輯在 R，計算是格點求值 |
| 變分估計 | L0 | 一階、向量化 |
| HMC、NUTS | L1，或留在 jaba（tmbstan） | leapfrog 是很多小步的迴圈 |
| 混合精度（f32 主體、f64 收尾） | L0 加 L1 | dtype 切換在 R；f64 累加放在 L1 的迴圈裡 |
| 三階平均修正（TL 的 Chok 2026、Lai 等人 2026） | L0 | 第 1 類有閉式；一般情況用巢套 autograd 即可（Z5） |

## 4. 不用的東西

- vmap、functorch 內部 API：C++ 端不是公開穩定 API。我們用「參數複製」和閉式 kernel 代替。
- TorchScript：已棄用（TL09）。只當 L0 的可選加速，不當交付格式。
- torch.compile、torch.export：要 Python 前端，R 用不到。
- 確定性演算法開關：CPU 單執行緒不需要。上 GPU 時，L1 可以順便呼叫 at::globalContext()。

## 5. 編譯與發行（推論，要查證）

- 編譯時連結 R torch 附的 libtorch，所以 jaba.torch 的二進位檔跟 R torch 版本綁在一起。每個 R torch 版本都要重編。
- CRAN 的困難：libtorch 是 R torch 第一次載入時才下載的，CRAN 建置機上沒有，所以連結 libtorch 的套件無法在 CRAN 上編譯。mlverse 的做法好像是把 C++ 部分編成獨立的共享函式庫，執行時才下載（類似 lantern），工具叫 torchexport。這要查證。
- 「提供編譯好的版本」可以走 r-universe 或 GitHub Releases，依 作業系統 × R torch 版本 × CPU/CUDA 出二進位檔。
- 退路：C++ 擴充載入失敗時，退回 L0 的純 R torch 路徑。L0 一直保持完整，也是對照答案。

## 6. 建議順序與 kill 門檻

1. L1 內層 Newton 加 active set（排在 Z1b 之後）：
   - 在核獨占下量 N 50000 合成 SEM 的 ML 總時間。
   - 要比 Z1b 的 R 版快至少 3 倍，golden 435/435、R1 87/87 照過。
   - 如果只快不到 1.5 倍，就停掉整條 C++ 路線，留在 L0。
2. L2 缺的導數：gamma 形狀、betainc、二元常態 CDF。
   - 每個函數的梯度要跟高精度數值微分或 TMB 相差 ≤ 1e-8（相對）。
3. L3 CHOLMOD：
   - 在 golden 一個交叉案例（例如 VerbAgg 交叉寫法）上過 R1。
   - 時間 ≤ 2 倍 TMB，否則第 4 類留在 jaba。
4. 第 1 類閉式 kernel 和格點批次實驗（TD40）：L0 就能做，可以跟 1 平行。

## 7. 待研究組查證

- torchexport 的機制和現況，CRAN 上連結 libtorch 的套件怎麼處理建置。
- Matrix 套件經由 LinkingTo 開放的 CHOLMOD API，能不能在我們的 C++ 裡用，以及選擇性反矩陣（Takahashi）要不要自己寫。
- torch::autograd::Function 在 libtorch 2.8 C++ API 的用法和限制，含二階導數。
- 對照 Mplus 的估計法清單（ML、MLR、WLSMV、Bayes、TWOLEVEL、MIXTURE、DSEM），檢查本表漏掉哪些。
- 「參數複製得每人梯度」在 D1 現有程式上能不能直接用，記憶體多少。

## 8. 研究組審查後的修正（2026-12-08，Z5，audit_Z5_libtorch_depth.md）

kill 成立，初稿有三列標錯，上面的表已經改正：
- gamma 形狀和 beta：密度可微到二階，改成 L0。
- 三階修正：巢套 autograd 就能做，改成 L0。
- 「缺導數才到 L2，要用 C++」不對。R torch 有 autograd_function，二階已實測正確。所以 C++ 的 L2 只是為了速度，不是為了能不能做。

連帶修正：
- AGHQ、內層 Newton、兩層巢套改成「L0 可以做，L1 是加速」。
- 第 5 節的 CRAN 部分要照下面改寫。研究組查到的做法：
  - CRAN 上已經有連結 torch 的套件，例如 torchvisionlib、causalOT。
  - 套件分成兩半：
    - src/ 只用 C 介面，用 void* 傳張量，在 CRAN 上編。
    - csrc/ 用 CMake 連結 libtorch，預編檔放在 GitHub Releases，.onLoad 時下載。
  - 預編檔依 套件版本 × cpu/cu128 × 作業系統 分成 6 個 zip。檔名不含 R torch 版本，也沒有 ABI 檢查，這是我們要補強的地方。
  - lantern 和 torchexport 都用 extern "C"，例外轉成 last_error 字串。至於這是為了 MSVC 和 MinGW 不相容，沒有文件明說，是推論。
  - r-universe 只會建 src/ 那一半。csrc/ 要自己用 CI 加 Releases 發行。
- L3：Matrix 經由 LinkingTo 開放 55 個 cholmod 函數，可以用，但沒有選擇性反矩陣。TMB 是自己寫 SupernodalInverseSubset，而且只到一階，授權是 GPL-2，要注意。
- 初稿漏掉的 Mplus 功能：MLM、MLMV、MLF、WLS 家族本身、COMPLEX 加權、THREELEVEL、CROSSCLASSIFIED、ESEM、alignment、多重插補和 PV、MONTECARLO 積分、bootstrap、BSEM。
- AOTInductor 實測（TE45）：在 L0 型 kernel 上只快約 1.5 倍，沒達到 3 倍門檻。熱點迴圈還沒測。

## 9. 交叉隨機效果改走 Schur 消去（2026-12-08，TD44、TD45）

- 第 2 節表中「交叉隨機效果用 L3 或留在 jaba」改成：先用 Schur 補數消去做精確 Laplace，L0 就能做（Z8）。
- 消去人之後，剩下大小只跟題數或評分者數有關的稠密矩陣 S，用稠密 Cholesky。log det H = Σ log det D_p + log det S。
- L3（CHOLMOD）只剩兩邊都很大或三向以上交叉時需要。這類模式留給 jaba，所以 L3 目前不做。
