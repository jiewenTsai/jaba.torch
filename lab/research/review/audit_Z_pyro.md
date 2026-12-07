# 任務 Z：Pyro 能不能直接用在 jaba.torch，或拿來借鏡（研究組，2026-12-07）

做法：
- 來源：`git clone --depth 1 https://github.com/pyro-ppl/pyro`，放在 scratchpad 的 pyro/ 下。HEAD 是 a31bc17（2026-10-03，tag 1.9.2）。
- 沒有開 R 行程，沒有動專案。
- 下面的行號都是這個 clone 裡的行號。
- 「已讀」附檔案:行號；「推論」是沒有在原始碼裡直接看到的判斷。

## 0. 先定的 kill 門檻與判定

- **門檻**：如果 Pyro 同時有下面兩樣，就判定「我們重做了現成的東西」：
  - 外層可微的巢狀 Laplace（固定 φ，把內層 b 用 Laplace 積掉，算 J(φ) 和 dJ/dφ，含 ½ log det H 的梯度）；
  - 批次的區塊 Hessian 或批次 Newton。
- **判定：沒有到 kill。** Pyro 只有第二樣的一部分，第一樣沒有。
  - 有的：批次 Newton，每個單位的維度 D ≤ 3。
  - 沒有的：組好的巢狀 Laplace 目標函數、log det 項、對外層的梯度。
- **Claude 憑記憶說的那句，已證實（已讀）。** 原話是「Pyro 的 Laplace 近似只對整個事後分配做一次，不是把內層積掉的巢狀 Laplace」。
  - `AutoLaplaceApproximation` 先用 Delta guide 對**全部**潛在變數求 MAP，再對整個 loc 向量取一次 Hessian，反矩陣當成常態事後分配的共變異數（`pyro/infer/autoguide/guides.py:1135-1141, 1168-1192`）。
  - 整個套件裡沒有其他 Laplace 近似的實作。`grep -i laplace` 其餘的命中，不是 Laplace 分配（dist.Laplace），就是 OED 的 `LinearModelLaplaceGuide`。後者同樣是 MAP 加 MVN 的事後近似（`pyro/contrib/oed/glmm/guides.py:95, 195-211`）。

## 1. Laplace 近似

| 問題 | 答 | 依據 |
|---|---|---|
| AutoLaplaceApproximation 是不是對全部參數做一次？ | 是。loc 是整個無約束潛在空間的一個向量，H = hessian(loss, self.loc) | 已讀 guides.py:1159-1160, 1176-1179 |
| Hessian 怎麼算？ | `pyro.ops.hessian.hessian` 對每個梯度元素反傳一次，迴圈長度等於參數總數。註解自己寫「slow in high dimensions」 | 已讀 pyro/ops/hessian.py:7-22 |
| 有沒有「固定外層、內層用 Laplace 積掉、對外層微分」？ | 沒有。沒有任何函數回傳 f(b̂) + ½ log det H，也沒有 TMB 式的 Laplace 邊際概似 | 已讀：grep 全套件（見上）。「沒有」本身是對 grep 結果的推論 |
| log det 對外層的梯度有沒有算？ | 沒有現成的。laplace_approximation() 在 `torch.no_grad()` 裡取反矩陣與 Cholesky，結果 detach 成 buffer | 已讀 guides.py:1180-1192 |
| 能不能用零件拼出來？ | 可以拼。`newton_step` 回傳的 `Hinv` 是在 create_graph=True 下算的，所以 log det 可以對 φ 反傳；最後一步 Newton 的 x_new 對輸入可微（docstring 引 Christianson 1994）。但 Pyro 沒有把這些組起來 | 已讀 newton.py:16-21, 149-156, 176-180；「拼得出來」是推論 |

## 2. 批次 Hessian 與批次 Newton

- **已讀，`pyro/ops/newton.py:11-74`。** `newton_step(loss, x)` 的 x 形狀是 (N, D)，N 是批次，D 是「small number」（:51-52）。只實作 D = 1、2、3，D ≥ 4 會丟出 `NotImplementedError("newton_step_nd is not implemented")`（:66-74）。
- **Hessian 的算法，已讀 :149-156（2d）、:213-219（3d）。** 對 `g[..., j].sum()` 反傳 D 次，每次得到所有單位區塊的第 j 欄。
  - 這和我們 `R/torch_laplace.R` 第 134–143 行的做法**是同一招**：對「每個單位第 j 個元素的梯度總和」反傳，次數等於最大的 d，和單位數無關。
  - 差別（已讀我們的程式）：
    - 我們支援不同單位有不同的 d（`ch$groups`，d ≤ 8）；Pyro 要求所有單位的 D 相同，而且 D ≤ 3。
    - 解法不同：Pyro 用 `rinverse`（2×2、3×3 的閉式反矩陣，:176、:240），我們用批次 Cholesky。
  - 推論：閉式反矩陣在 D ≤ 3 時可能比 Cholesky 快，但不給正定性檢查，也拿不到 log det 的穩定算法。
- **信賴域，已讀 :162-174。** 用梯度範數除以半徑、減去最小特徵值，當成對角正則化。我們用的是回溯加阻尼。
- **誰在用它，已讀。** 只有 `pyro/optim/multi.py:144-168` 的 `Newton` 最佳化器，加上測試。沒有任何推論演算法用它做內層 Laplace。
- **判定：** 演算法的核心概念（d 次反傳取區塊 Hessian）Pyro 已經有，我們算是「同一個想法」，不是發明。但我們的版本更一般：d 可以不等、可以到 8，有逐單位判停、有 log det、有外層梯度。可以直接拿來借鏡的只有信賴域正則化這一條。

## 3. 離散列舉能不能當內層 θ 的求積

- **已讀 `pyro/infer/enum.py:126, 147`。** TraceEnum 只對 `has_enumerate_support == True` 的分配列舉，也就是離散分配，用 `enumerate_support()`（`pyro/poutine/enum_messenger.py:120`）。
- **推論：** 不能直接拿來做連續 θ 的求積。
  - 要用，得把 θ 改寫成「離散格點 + 權重」的 Categorical。這等於固定格點（非適應性）的求積，格點不會隨每個單位的眾數與曲率移動。
  - 精度會比我們的適應性 GH 差，尤其在單位資訊多、事後很窄的時候。
  - 好處是 TraceEnum 的張量收縮（`pyro/ops/einsum`、`contract.py`）可以做多個離散變數的變數消去。這對 jaba 的 `marginalize` 層（離散潛在類別）可能有參考價值，沒細讀。
- **已讀，`pyro/ops/special.py:160-183`。** Pyro 有 Gauss-Hermite 的權重函數 `get_quad_rule`，但只用在 `LogNormalNegativeBinomial` 的固定點求積（`pyro/distributions/log_normal_negative_binomial.py:93`），不是適應性的。

## 4. 模組化推論（cut、SMI、兩步估計）

- **已讀，grep。** 全套件與 tutorial 找 `cut`、`semi-modular`、`modular inference`、`two-stage`、`cutting feedback`、`stop_gradient`、`feedback`，都沒有相關功能。
  - 唯一的 "cut" 命中是 `pyro/ops/einsum/torch_sample.py:57` 的註解 "Cut down samples"，和這裡要找的無關。
- **已讀。** `poutine.block`（`pyro/poutine/handlers.py:141`、`block_messenger.py:96`）是把 site 從外層 handler 藏起來，不是切斷資料對參數的回流。
- **推論：** 使用者可以自己用 `.detach()` 或 block 拼出 cut。效果會是「抽樣式的 cut」（SVI 或 MCMC 的近似），需要自己寫兩階段。Pyro 沒有內建的確定性兩步估計、修正 SE 或三明治。
  - 這一點我沒有在 Pyro 的論壇或 issue 上核對，不下「社群從未做過」的結論。

## 5. 精度

- **推論，未逐檔核對。** Pyro 跟著 torch 的 dtype，`torch.set_default_dtype(torch.float64)` 或在建張量時指定 float64 都可以；tutorial 與 examples 裡有 10 處提到 float64 或 set_default_dtype（grep 計數，已讀到計數，沒有逐一看內容）。
- **推論。** 預設的推論是 SVI 加 `pyro.optim` 包裝的一階最佳化器（Adam 等），用 ELBO 的隨機梯度，沒有 Newton decrement 或 ν ≤ 1e-5 這種閘門。
  - 要達到我們的 decrement 水準，只能自己用 `Newton` 最佳化器（D ≤ 3）或 torch 的 LBFGS，再自己檢查。
  - Pyro 本身沒有眾數閘門的概念：grep `decrement` 沒有結果。

## 6. 維護狀態（已讀）

- HEAD：a31bc17，2026-10-03 13:44（-0400），訊息是 "Bump to version 1.9.2 (#3493)"。
- `git ls-remote --tags` 顯示 tag 1.9.2 指向同一個 commit，所以最近一次 release 和最近一次 commit 是同一天。
- `pyro/__init__.py:31` 寫 `__version__ = "1.9.2"`。
- 上一個 tag 是 1.9.1，日期沒有查。

## 7. 對 jaba.torch 的建議

| Pyro 的東西 | 可以直接移植到 R torch？ | 建議 |
|---|---|---|
| `newton_step` 的 d 次反傳區塊 Hessian | 我們已經有，而且更一般 | 不用移植。在 eng_D1 或論文寫清楚「同一招，Pyro 的 newton_step 也用」，引 newton.py |
| 2×2、3×3 閉式反矩陣（`rinverse`） | 可以 | 推論：d ≤ 3 的單位用閉式解可能省時間，但要另外處理正定性與 log det。值得量一次，不急 |
| 信賴域正則化（newton.py:162-174） | 可以 | 可以當成內層 Newton 阻尼的替代方案，和現在的回溯比收斂次數 |
| 「最後一步 Newton 對輸入可微」（Christianson 1994） | 已經用了等價的隱函數微分 | 不用。我們切斷計算圖、用 H⁻¹ 算一次反傳，比把整個迭代連起來省 |
| AutoLaplaceApproximation | 不適用 | 是整體事後的 Laplace，不是巢狀的 |
| TraceEnum 的張量收縮 | 間接 | 推論：離散潛在類別（marginalize 層）的變數消去可以參考，沒細讀 |
| cut、SMI | 沒有 | 沒有可以借的 |

**一句話：** 用 PyTorch 的人有把「批次小區塊 Newton」做出來（Pyro 的 newton_step），但沒有把它組成「外層可微的巢狀 Laplace 邊際概似」，也沒有確定性的 cut。jaba.torch 的 D1 不是重做現成的東西。
