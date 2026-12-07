# 任務 Z2：ξ-torch（Kasim & Vinko 2020）能不能用在 jaba.torch，或可以借鏡哪些地方（研究組，2026-12-08）

## 資料與做法

- 論文：arXiv 2010.01921v1。從 uploads 的 PDF 用 pdftotext 轉成文字，逐頁讀，頁碼是 PDF 的頁碼。
- 程式碼：`git clone --depth 1 https://github.com/xitorch/xitorch`，放在 scratchpad 的 xitorch/。HEAD 是 ad9eec1（2024-05-24）。
- 沒有開 R 行程，沒有動專案。
- 行號都是這個 clone 的行號。
- 標記：「已讀」附頁碼或檔案:行號；「推論」是沒有直接看到的判斷。

## 0. kill 門檻與判定

- **門檻**：ξ-torch 如果同時有下面兩樣，就判定「我們手寫的部分有現成的做法」：
  - 批次的小區塊 minimize；
  - 能給到 log det 外層梯度的高階隱函數微分。
- **判定：沒有到 kill，只符合一半。**
  - 隱函數微分加高階導數：有，而且做法和我們一樣。
  - 批次的小區塊 minimize：沒有。它把所有未知數攤平成一個向量、用一個全域的停止條件，反傳時也把 Hessian 當成一整個線性算子來解。
- 推論：拿 ξ-torch 的 minimize 去解「每人一塊」的內層，可以得到正確的梯度。但會失去三樣東西：區塊結構（批次 Cholesky）、逐單位判停、精度（反傳的線性解預設只到 1e-6）。

## 1. 批次：minimize 和 rootfinder 能不能一次解 N 個獨立的小問題？

| 問題 | 答 | 依據 |
|---|---|---|
| 輸入可以是任意形狀的張量嗎？ | 可以，y0 的形狀是 `(*ny)` | 已讀 `xitorch/optimize/rootfinder.py:207-208`；論文 p.7 C.3、C.4「in practice, it can be a tensor of any size」 |
| 會把它當成 N 個獨立問題嗎？ | **不會**。求解器先把 x 攤平成一維（`_ravel = lambda x: x.reshape(-1)`），整個當成一個問題 | 已讀 `xitorch/_impls/optimize/root/rootsolver.py:69-74` |
| 停止條件是逐單位的嗎？ | **不是**。用全域的 `x.norm()`、`y.norm()`、`dx.norm()`，要求 dx_norm < x_tol 而且 y_norm < f_tol | 已讀 rootsolver.py:359-380 |
| Newton 法的 Jacobian 怎麼解？ | 精確 Jacobian 的線性算子（`jac(...)`），預設方法是 `exactsolve`；exactsolve 先 `A.fullmatrix()` 建出**稠密的 n × n**，再 `torch.linalg.solve` | 已讀 `_jacobian.py:26-45`、`xitorch/_impls/linalg/solve.py:497-498` |
| fullmatrix 怎麼建？ | 對單位矩陣做 mm，等於 n 次 matvec，也就是 n 次反傳。不利用區塊結構 | 已讀 `xitorch/_core/linop.py:347-354` |
| linalg.solve 支援批次嗎？ | 支援：A 有批次維度時，可以解 `(..., na, ncols)` | 已讀 `xitorch/linalg/solve.py:32-34` |

- 推論：要用 ξ-torch 解 [n_unit, d, d]，得自己寫一個帶批次維度的 LinearOperator，並且自己寫逐單位停止的求解器。剩下能用的只有它的 `solve`，而這等於直接用 `torch.linalg.solve`。
- 對照我們的做法（已讀，我們的程式）：`R/torch_laplace.R` 第 134–143 行用 d 次反傳取得所有單位的區塊，`newton_dir_batch()` 逐單位阻尼。ξ-torch 的稠密路徑要 n_unit × d 次反傳，外加 (n_unit·d)³ 的分解。
- 預設 minimize 方法是 `broyden1`，也就是對梯度求根，找的是駐點，不保證是極小（已讀 rootfinder.py:214、:380-384）。真正的最佳化方法只有 `gd`、`adam`（:390）。

## 2. 隱函數梯度怎麼做，有沒有高階導數

- **公式（已讀，論文 p.7 C.4 式 (22)、(23)）。** minimize 的 VJP 是 hᵀ = (∂L/∂y)(∂²f/∂y²)⁻¹，∂L/∂θ = −hᵀ ∂²f/∂y∂θ。
  - rootfinder 也一樣（p.7 C.3 式 (18)、(19)），把 f 換成 ∂f/∂y。
- **程式（已讀，`rootfinder.py:330-366`）。**
  - backward 用 `jac(fcn)`（minimize 時 fcn 是梯度，所以這是 Hessian 算子）的共軛轉置，對 −grad_yout 解一次線性方程（:346-348）。
  - 再對 `fcn(yout, θ)` 以這個解當 grad_outputs 反傳一次（:358-362）。
- **用的是迭代法還是直接分解（已讀，`xitorch/linalg/solve.py:96-104`）？**
  - 預設：A 是 MatrixLinearOperator，或維度 ≤ 5，用 exactsolve（直接解）；否則對稱用 `cg`、不對稱用 `bicgstab`。
  - `jac()` 建出來的算子 `is_hermitian=False`（`xitorch/grad/jachess.py:100`），所以 minimize 的 backward 在 n > 5 時預設走 **bicgstab**。
  - cg 與 bicgstab 的預設 `rtol = 1e-6`、`atol = 1e-8`（`xitorch/_impls/linalg/solve.py:75-76`、`:202-203`）。
  - 可以用 `bck_options` 改（rootfinder.py:211-212、:347-348）。
- **二階以上（已讀，論文 p.2 §2.1、p.3 §2.3）。** 一階的 backward 寫成解析式，它本身是可以 AD 的運算（`create_graph=torch.is_grad_enabled()`，rootfinder.py:361），高階導數就由 AD 對一階的實作再微分得到。作者用 gradgradcheck 檢查過二階（p.2）。
- **能不能給我們要的 log det 外層梯度？**
  - 推論：可以，而且算出來的式子和我們一樣。
  - 用 ξ-torch 寫的話：b̂ = minimize(−ℓ, b0, θ)，H = hess(−ℓ)(b̂, θ)，J = f(b̂) + ½ logdet H，再對 θ 反傳。
  - logdet 對 b̂ 的部分會經過 minimize 的 backward，得到 hᵀ = (∂½logdet/∂b)H⁻¹，就是我們的 w = H⁻¹ ∂(½ log det H)/∂b（我們的程式 `R/torch_laplace.R:9-11`、`:371-386`）。
  - 需要的三階導數（∂H/∂θ、∂H/∂b）來自 AD 對 H 的再微分，ξ-torch 不需要提供這部分。
  - ξ-torch **沒有** logdet 的函數：grep `logdet`、`slogdet` 都沒有結果。log det 還是要用者自己做。
- **判定：** 我們手寫的隱函數微分，就是 ξ-torch 對 minimize 的 VJP 公式（p.7 式 22、23）特化成區塊對角、直接分解的版本。概念不是新的。可以在文件裡引 Kasim & Vinko (2020, p.7) 當作同一個做法的出處。

## 3. 精度

| 項目 | 依據 | 能不能到我們的等級 |
|---|---|---|
| 前向停止條件 | 預設 `f_tol = 1e-6`、`x_tol = 1e-6`，是全域範數，maxiter = 100 × (n + 1)（已讀 rootsolver.py:45-46、:361-366） | 預設不行。我們的內層是逐單位 max\|g\| ≤ 1e-8，算 SE 時 1e-12。f_tol 可以調，但它是全域 2-範數，大的 n 時每個單位的 \|g\| 標準不一樣（推論） |
| 反傳的線性解 | n > 5 時是 bicgstab，rtol 1e-6、atol 1e-8（已讀，見 §2） | **預設不行**。R1（TD37）要求 ‖Δgr‖∞ / max(‖gr‖∞, 1) ≤ 1e-10，反傳只解到 1e-6 時，外層梯度的相對誤差大約就在 1e-6（推論）。要改成 `bck_options = {"method": "exactsolve"}` 或收緊 rtol |
| float64 | 測試裡有 10 處用 float64（grep 計數，已讀到計數）；dtype 跟著輸入走（fullmatrix 的單位矩陣用 `self._dtype`，linop.py:353） | 可以（推論） |
| 眾數閘門 ν ≤ 1e-5 | ξ-torch 沒有 decrement 這個量，也沒有閘門 | 要自己算，和現在一樣 |

## 4. 有沒有更省記憶體或更穩的寫法可以搬到 R torch？

1. **「backward 寫成解析式，不對前向迭代反傳」**（論文 p.3 §2.3、p.4 §4）。
   - 我們已經這麼做：內層 Newton 在計算圖外跑，只在 b̂ 上建一次圖（torch_laplace.R:365-386）。
   - 沒有新的東西可以搬。
2. **LinearOperator 加迭代解（CG），不建矩陣**（p.2 §2.2，附錄 B 的 adjoint trick）。
   - 對我們的 d ≤ 8 小區塊沒有好處，批次 Cholesky 比較快也比較準（prep_T1b_T2a §1.3）。
   - 推論：對 C2（稠密、≤ 500）或 C3（稀疏交叉，例如 g330、g338）可能有用。H 不需要建出來，用 Hessian-vector product 加 CG 解 w，記憶體從 k² 降到 k。但 log det 本身還是要分解，或用隨機 trace 估計；後者精度到不了 R1。所以只對 w 這一步有幫助。
3. **純函數化與 EditableModule**（p.2 §2.1）。
   - 用在高階導數的正確性：確保所有影響輸出的參數都列為輸入。
   - 我們的 φ 經 `phi_t()` 明確傳入，求值器是純函數，已經滿足。
4. **gradgradcheck 當檢核**（p.2）。
   - 可以借：R torch 沒有 gradgradcheck。但我們可以對 gr 做中央差分，對照 SE 用的 Hessian。這就是 D1 R3 在做的事，已經有了。
5. **不建議直接依賴 ξ-torch。**
   - 它是 Python 套件，R torch 不能直接呼叫，只能把公式搬過來，而公式我們已經有了。
   - 它的維護也已經停了，見 §5。

## 5. 維護狀態（已讀）

- 最近一次 commit：ad9eec1，2024-05-24，"Merge pull request #33 from xitorch/mfk/speedup_optimize"。
- 最新的 tag 是 v0.5.1，指向 2023-02-23 的 commit（`git log -1 v0.5.1`）。
- repo 裡的 `xitorch/version.py:5-8` 寫 0.5.1，`ISRELEASED = False`。
- 推論：2024 年 5 月之後沒有新的 commit，到今天（2026-12-08）已經兩年半，應該視為不再維護。

## 6. 總結

| 我們手寫的部分 | ξ-torch 有沒有 | 判斷 |
|---|---|---|
| 內層 Newton 求眾數 | 有 newton／broyden，但全域攤平、全域停止、稠密 Jacobian | 不能取代：沒有區塊批次，也沒有逐單位判停或阻尼 |
| 外層梯度的隱函數微分（w = H⁻¹ ∂½logdet/∂b） | 有，公式相同（p.7 式 22、23） | **概念上有現成的**，可以引用。實作上我們的區塊直接分解更準 |
| log det 對外層的梯度（三階） | 靠 AD 對一階 backward 再微分（p.2），沒有 logdet 函數 | 我們也是靠 AD 對 H 微分，等價 |
| 反傳線性解的精度 | 預設 bicgstab rtol 1e-6 | 我們用直接分解，精度到浮點底 |
| 批次小區塊 | 無 | 我們的核心貢獻還在 |

**一句話：** ξ-torch 證實「對極小值做隱函數微分、高階導數交給 AD」是已知做法，我們不是發明者，文件裡應該引用它。但它沒有批次小區塊，預設精度也不夠，D1 和 T1b 的區塊批次 Laplace 不是重做現成的東西。可以搬的只有 §4 第 2 點：C2、C3 的 w 用 CG，排在 T1b 之後再評估。
