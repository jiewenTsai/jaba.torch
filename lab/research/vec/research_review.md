# 研究線審查：E41–E45 的速度實驗、下一步排序、torch 與 torch-tmb（2026-12-07）

研究線執行。worktree 沒有動。新腳本與 log 都在 job tmp/research/vec/：
colored.R、col_debug.R、run_col.sh、col_*.log、col_*.rds、col_cmp.log、torch_opcost.R、torch_opcost.log。
全部單執行緒（taskset -c 0、BLAS 1 執行緒、ulimit -v 14 GB），10 個 GH 節點，時間是 7 次中位數。

## 0. 先說最大的發現

E45 說「jaba 產生的列磁帶約是手寫的 2 倍」，並把 t2 的 0.287 秒歸給「每列一個輸出的三階磁帶」。
這兩件事背後是同一個原因：jaba 的 log-sum-exp 用 `RTMB::logspace_add`（R/densities.R:261 的 `logit_pick()`）。
它是 atomic 函數，每多微分一階就多包一層，二階、三階磁帶特別貴。

證據（colored.R，手寫 PCM 列，400 人 × 10 題，10 節點，一樣的 louis 結構）：

| 手寫列的 log-sum-exp 寫法 | 加權 Hessian（tp_wh） | 逐列 S（tp_h） | t2（逐列三階） |
|---|---|---|---|
| 一般運算 `log(1 + exp(c1) + exp(c2) + exp(c3))` | 0.027–0.030 | 0.033 | 0.081–0.084 |
| 穩定的兩兩寫法 `max + log1p(exp(-|a-b|))`（用 abs） | 0.063 | 0.073 | 0.164 |
| `Reduce(logspace_add, ...)`（jaba 的寫法） | 0.087 | 0.086 | 0.300 |
| jaba 實際的 louis 磁帶（E45） | 0.081 | 0.084 | 0.287 |

- 三種寫法數值相同：H 相對差 2.2e-16，t2 相對差 3.8e-16（col_cmp.log）。t2 另用有限差分核對，四個分量全對（col_debug.R）。
- 手寫列只要換成 logspace_add，時間就幾乎等於 jaba（0.300 對 0.287、0.087 對 0.081）。
  所以「產生的磁帶比手寫胖」幾乎全是 logspace_add，不是 unpack、gather 或 0 * eta。
- logspace_add 在 jaba 裡到處都有：`.lse`（build.R:43，SR／求積的對數和）、ordered logistic（densities.R:216–218）、
  混合（build.R:320、343）、零膨脹 Poisson。所以這不只是 louis 的問題，TMB 路徑的 Laplace 梯度（也是三階）一樣付這筆錢。

這一點改寫了 E43 的解讀：torch 單執行緒快 2.7 倍，大部分是手寫 torch 用了 `torch_logsumexp`，RTMB 版用了 atomic。

## 1. E44／E45 的推理對不對

### 1.1 E44（vectorize 直接開）
推理大致對。補一個依據：Bell & Kristensen（2021，arXiv:2111.05207，研究線之前讀過全文，notes_A.md）p.8 說 TMBad 的 Jacobian
是逐輸出的 subgraph 反向掃描，不用著色。向量化之後每個輸出的 subgraph 是整條磁帶，所以 4400 個輸出 × 整條磁帶，記憶體爆掉。
另一個小錯：louis.R 的註解說 tp_wh「用著色，掃描次數約等於區塊大小」。實際上是 60 個輸出、每個走 400 列的 subgraph，
總工作量和 tp_h 的逐列做法相同（所以 0.081 對 0.084 幾乎一樣）。註解要改。

### 1.2 E45 的轉置比較公不公平
對 TMBad 能做的事來說是公平的，但結論的理由要改。
- 轉置版做了多餘的事：jac_hz 是 36 次稠密掃描（對稱只要 21 次），每次走整條巢狀磁帶（g → 梯度 → 6 次掃描 → 再 36 次）。
  就算剪到 21 次，tr_vec 約 0.176 × 21/36 ≈ 0.10 秒，仍是 plain 0.047 的 2 倍。所以 kill 成立。
- 真正的原因不是「plain 已經很省」，而是轉置版把「每列」的工作換成「每個輸出方向掃整條磁帶」，掃描次數 42 對 plain 的等效 7。
- 比較好的轉置寫法是「區塊座標 y（60 維）+ 手動著色 + 純量輸出」：G = ∇g 一次反向，HV_k = ∇(V_k·G) 6 次，
  T = Σ_k M_k·HV_k = Σ_b tr(W_b H_bb)，t2 = ∇T 一次反向。全部是純量輸出，所以 vectorize 不會爆。我量了：

| 寫法（一般運算的 log-sum-exp） | 加權 Hessian | t2 | RSS |
|---|---|---|---|
| sub：louis 現在的做法 | 0.027–0.030 | 0.081–0.084 | 0.78 GB |
| col_plain：著色純量，不開 vectorize | 0.056 | 0.101 | 0.78 GB |
| col_vec：著色純量，開 vectorize | 0.038 | 0.074 | 0.72 GB |
| all_vec：10 個節點放同一條磁帶，開 vectorize | 0.026 | 0.059 | 3.96 GB，錄帶 6.3 秒 |

- 這推翻研究線自己之前的 P8（「t2 改純量磁帶，時間降一半」）。不開 vectorize 反而慢 20%。
  原因：純量 T 的磁帶裡面要有 Hessian，反向掃一次 T 的成本是 Hessian 磁帶的 2–3 倍，和逐列 t2 同一個量級。
  兩種做法都是 O(列數 × 常數)，只是常數不同。
- vectorize 加著色只省 12%（每節點）到 30%（全部節點，記憶體 5 倍）。在 logspace_add 修掉之後 t2 只剩約 0.08 秒，省 0.01–0.025 秒，不值得改 louis 的結構。
- 判定：轉置、純量 t2、vectorize 三條都停。kill 依據：col_vec 的 t2 少不到 30%（實測 12%）。

### 1.3 E45 量測本身的兩個問題
- RTMB 的磁帶在輸入不變、沒有 force.update 時會直接回上一次的結果。我在 all_vec 第一次量到 0.000 秒，
  輸入交替換之後才是 0.026 秒。split.R 的 `tp_o_og = 0.000` 是同一個 x 重複呼叫，可能是快取，不是真的不到 1 毫秒。
  （tp_o 只有先驗，本來就小，不影響結論。但以後的計時要交替輸入。）
- fn_fresh 0.218、gr_after_fn 0.545 都是單次量測。plain 臂的 7 次重複從 0.044 到 0.129 秒，波動很大。
  gr_after_fn − gr_repeat = 0.217，但 eval_x 帶 S 只要 0.104，多出的 0.11 秒沒有解釋。要像 E42 那樣用 5 個新點取中位數。
- 我自己的腳本也犯過一個錯：迴圈裡的 DataEval 閉包抓到迴圈變數 i，force.update 時 i 已經是最後一個值，結果錯 1.5%。
  louis.R 的 DataEval 沒有用迴圈變數，所以沒這個問題。但新寫的 DataEval 要用 local() 固定變數。

## 2. 下一步的排序（每項附預測與 kill 門檻）

基準：E45 的點，fn + gr 約 0.73–0.76 秒；E39 的 ML 全程 60.8 秒。

1. **log-sum-exp 換掉 logspace_add（先在 logit_pick，再到 .lse 與 ordered）**。成本最低，影響最大。
   - 寫法選一：(a) PCM 的 logit 以第一類為 0，直接 `log(1 + Σ exp(c_k))`；(b) 一般情形用 `max + log1p(exp(-|a-b|))` 兩兩加總（穩定，量到約是 (a) 的 2 倍、logspace_add 的一半）；
     (c) 用 DataEval 給的常數平移 m（louis 的磁帶永遠在 z = 0 求值，所以平移用目前點的最大值就精確又穩定）。
   - 預測（寫法 a 或 c）：S 0.084 → 約 0.035，tp_wh 0.081 → 約 0.030，t2 0.287 → 約 0.085。
     fn + gr 0.73 → 0.29–0.40 秒（1.8–2.5 倍）。ML 全程 60.8 → 30–40 秒。
   - kill：fn + gr 少不到 30%（> 0.51 秒），或 fn 相對差 > 1e-12、gr 差 > 1e-8，或 ML 全程 > 45 秒。
   - 還要測：bench/books 裡用 SR 的模式（d07、r12_trolley、kp07_pisa_grm_school）換掉 .lse 之後的時間。預測一半以上的模式快 30% 以上；做不到就說明 TMB 路徑的瓶頸在別處。
   - 安全條件：(a) 在 |c_k| > 700 會溢位，要有退回 logspace_add 的檢查，或直接用 (b)／(c)。

2. **收斂點只算一次 S**。內層收斂時改呼叫 eval_x(need_s = TRUE)，H 用 s_tp 加總（hess_xl 已有這條分支），gr 不再補算 S。
   - 預測：每對 fn + gr 省一次 tp_wh 加上 gr 的重算；修 1 之前約省 0.08–0.10 秒，修 1 之後約 0.03–0.04 秒（約 10%）。
   - kill：修 1 之後 fn + gr 少不到 5%，或只算 fn 的呼叫（線搜尋）變慢超過 10%。
   - 先把那 0.11 秒的謎查清楚（重複 5 點量 gr_after_fn）。若它是真的（例如 memo 複製大物件），省得更多。

3. **行程層級平行（ML 用）**：持久的 fork 工作者，每個帶自己那一批人的磁帶（按人切，不是按節點切）。
   每次呼叫只傳 x 與 W（60 × 60），收回 k × k 的 H 貢獻、g、t1–t4 的加總。單位之間獨立，所以是乾淨的 map-reduce。
   這等於 TMB 的 parallel_accumulator 在 R 層的版本。
   - 預測：修 1 之後 4 個工作者，fn + gr 再快 2.5–3 倍（0.3 → 約 0.12 秒）。
   - kill：4 個工作者少於 2 倍，或每個工作者的私有記憶體 > 1.5 GB（共用機器上限 6 個工作者）。
   - ELGM 已有 cores 參數：在 ELGM 節點之間平行的粒度比較大，優先用那個；這一項只對單一 ML 配適有用。

4. **Hessian 在 ELGM 節點之間或內層步之間重用**：價值有限。log det 需要眾數上精確的 H，至少一次。
   內層平均 2–3 步，最多省 1 次 hess。修 1 之後一次 hess 約 0.03 秒。kill：內層平均步數 < 3 就不做。

5. **再修剪產生的列磁帶**（logspace_add 之外）：預測修 1 之後 jaba 對手寫的差距 ≤ 1.3 倍。
   量法：修 1 之後跑 split.R 和 colored.R 的 sub。差距 < 1.3 倍就停；> 1.5 倍才查 unpack 與 0 * eta。

6. **停掉**：轉置寫法、純量 t2（P8）、vectorize。依據見 1.2。

## 3. 使用者的問題：jaba 的底層 AD 換成 torch？

### 3.1 先修正比較的基準
- E43 的 2.7 倍是「手寫 torch + torch_logsumexp」對「產生的 RTMB + atomic logspace_add」。
  修 1 之後預測 RTMB 0.29–0.40 秒，torch 單執行緒 0.255 秒，只剩 1.1–1.6 倍。
- torch 4 執行緒只再快 1.44 倍（0.255 → 0.177），因為張量太小。RTMB 用第 2 節第 3 項的 4 個工作者，預測 0.12 秒左右，可能反超。
- R torch 每次運算的開銷（torch_opcost.log，單執行緒，float64）：長度 1 的張量 16 µs、長度 6 的 13 µs、長度 4000 的 19 µs，
  含反向 18–27 µs。也就是說在這個大小，torch 的時間幾乎全是呼叫開銷，不是計算。TMBad 的純量運算是奈秒級。
  所以 torch 只有在「整個模式寫成少數幾百個批次運算」時才快；逐列、逐單位產生的程式碼會慢上千倍。

### 3.2 GPU
- 這台機器沒有 GPU（12 核）。
- 一般消費級 GPU 的 float64 只有 float32 的一小部分算力（常見說法是 1/32 到 1/64，未核對特定型號）。
- 這個問題大小（每個運算約 1e4–1e5 個元素）時，每個 kernel 的啟動延遲和 R 的呼叫開銷會蓋過計算。
  我預期 GPU 要到每個運算 1e6 以上的元素才划算（推論，未量）。jaba 近期的資料量（幾百到幾千人）用不到。

### 3.3 A3 這個 kill 門檻太弱
「N 2000、J 20 時 torch 比 RTMB 慢就推翻」幾乎不可能觸發：torch 的開銷固定，RTMB 隨列數線性增加，資料越大 torch 越有利。
改成：修 1 之後，在 N 2000 × J 20（列數 10 倍）比
（i）torch 單執行緒對 RTMB 單執行緒，（ii）torch 4 執行緒對 RTMB 4 個工作者。
預測 (i) torch 快 2–4 倍，(ii) 1–2 倍。kill（torch 路線）：(ii) torch 快不到 2 倍。

## 4. 更大膽的版本：在 torch 上重建 TMB 計算層（「torch-tmb」）

### 4.1 jaba 實際需要的 TMB 部分
看 bench/books 的 28 個例子（README）與 tutorials：
- 主要是 SR 的 θ（1–2 維，最多 4 維的 AR(1)）加上小區塊的 Laplace（題目、群組效果，幾十到幾百維），也就是 louis 這一型。
- 交叉效果（verbagg、crossed_nq）用 SR 處理人、Laplace 處理題目；全 Laplace 版和 glmer 只是比較基準。
- 混合、LCA、序位、ZIP 等用 logspace_add 做邊際化。
- 清單裡沒有空間（GMRF、SPDE）模式，INLA 書的例子是 iid 與 AR(1)。
所以近期 jaba 不需要大型稀疏 Laplace，大型稀疏 Laplace 只是「其他都不行時」的退路。這對 torch 有利：小型稠密的 louis 路徑最容易搬。

### 4.2 難的地方（逐項，可核對的我都核對了）
- **稀疏 Cholesky 與它的導數**：R torch 0.17 只有稠密的 linalg_cholesky、torch_cholesky_solve，稀疏只有 COO 張量，沒有稀疏分解（我查了 export 清單）。
  要自己寫稀疏 Cholesky、log det 的 adjoint、選擇性反矩陣（Takahashi）。這是 TMB 最核心、最難的一塊，以月計。
- **高階導數**：R torch 沒有 vmap、jacfwd、hessian 這類函數式 API（export 清單裡沒有）。只有 autograd_grad(create_graph = TRUE)。
  逐列 Hessian 要靠「區塊座標 + 著色 HVP」，louis_torch.R 就是這樣做的。這要求 codegen 知道區塊結構，louis_plan() 已經有這個資訊。
- **每次運算 13–19 µs**（實測）：torch 只能吃批次張量程式。這裡要看 jaba 現在的前端（協調者更正：前端是向量化 DSL
  jaba_model({ ... })，不是 BUGS；BUGS 已分到 jabaBugs）。我讀了 R/dsl.R、R/ir.R、R/codegen.R、R/build.R 的結構：
  - DSL 敘述本來就是向量化的（`y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))`）。
    IR 把它降成迴圈格點（ir_decl 的 grid、refs），codegen 再向量化回來：索引換成向量或 cbind 矩陣索引（vectorize_expr、expand_ranges），
    序位、部分給分、類別 logit 拆成每欄一個引數（split_cols），分配用 vec_dist（`.d_*`）。
  - 這條向量化路徑和 torch 幾乎一對一：cbind 索引 = gather（index_select／advanced indexing），逐元素函數 = torch 逐元素運算，
    `.lse` = torch_logsumexp，enumerate（邊際化離散變數）= 多一個類別軸再 logsumexp。最便宜的做法不是新編譯器，
    而是讓同一段產生的程式文字在另一個環境（cenv）裡求值，環境裡的 vec_fun、vec_dist、`[`、`[<-` 對到 torch。
  - 還要做的：(1) 不能向量化時的退路是逐列迴圈（build.R:279 的 `for (.q in ...)`，強連通分量、ar1／random_walk 的遞迴、
    範圍含迴圈索引的 1:K[i]），在 torch 上每列每運算 13–19 µs，會慢上千倍，要改成分組批次或時間軸上的 scan；
    (2) `[<-`（ADoverload）的散佈指定要改 index_put，注意 autograd 與原地修改；(3) 缺失值目前在 codegen 裡把列拿掉、
    censor() 換成 log F，這些要 torch 有對應的 cdf（常態 cdf 可用 erf；gamma、beta 的不完全函數對形狀參數的導數我沒有核對 torch 有沒有）；
    (4) 每列不同分配（混合、zero-inflated）在 DSL 是不同敘述或 logspace_add，批次沒問題；
    (5) SR 的求積與 louis 的 Laplace 層不在 codegen 裡，是 R 包在磁帶外面（DataEval 換節點）。torch 版要加一個節點軸，這反而比 RTMB 自然；
    (6) DSL 裡標成 laplace() 但不符合 louis_plan() 的模式，現在退回 TMB 的稀疏 Laplace，torch 沒有對應。
  - 結論：前端不是障礙，codegen 已經做完「向量化」最難的部分。障礙在逐列退路、分配與 cdf 的覆蓋、以及 TMB Laplace 的退路。
- **float64 陷阱**：E43 已經遇到 R 純量乘 0 維 float64 張量變 float32。codegen 每個常數都要明確給 dtype。
- **tmbstan**：它讀 obj$env$DLL、ADFun、f、random、random.start、last.par.best（我在已裝的 tmbstan 裡查過）。
  它讓 Stan 直接呼叫 TMB 的 C++，torch 物件接不上。要在 torch 上做 NUTS，就是重寫一個取樣器。
- **aghq::marginal_laplace_tmb**：只讀 ff$env$last.par、random、spHess（已查）。做一個 TMB 形狀的外殼（fn、gr、he、env$spHess）就能接，可行。
- **sdreport、checkConsistency**：delta method 要外層 Hessian 與報告量的 Jacobian，torch 做得到，但要重寫；checkConsistency 要模擬，codegen 要另產模擬程式。
- **安裝**：這台機器上 torch 套件加 libtorch 836 MB，RTMB 181 MB。第一次使用要下載 libtorch。對心理計量使用者是明顯的門檻，CRAN 上只能放 Suggests。

### 4.3 有沒有前例（未核對，只列名字，不能當依據）
Stan 近年加了內建的 Laplace 邊際化、NumPyro／JAX 生態有一些 Laplace 與 INLA 風格的實驗套件、TMB 自己的 parallel_accumulator。
這些我這次沒有核對版本與文獻，報告裡不引用。若要寫進論文，先查 Crossref 或原始碼。

### 4.4 分階段的路徑與 kill 門檻
- **S0（1 天）**：第 2 節第 1 項（換掉 logspace_add），重量 E42 的 5 個點。
  kill（torch 路線）：修完後 RTMB 單執行緒在 torch 的 1.5 倍以內 → torch 只剩多執行緒的好處，進 S1 才知道值不值得。
- **S1（2–3 天）**：改過的 A3（第 3.3 節），加上 RTMB 4 個 fork 工作者的版本。kill：torch 4 執行緒對 RTMB 4 工作者快不到 2 倍 → torch 路線停。
- **S2（2–4 天）**：不寫新編譯器。拿 codegen 對 TPPCM 產生的列函數文字（make_unit_f 用的那段），在一個 torch 版的 cenv 裡求值
  （vec_fun、vec_dist、`[`、`[<-`、`.lse` 換成 torch），先只算 ll 與對區塊的梯度，和 louis_torch.R 的手寫版比。
  再做 GRM 加 SR θ、verbagg 交叉兩個模式。順便統計 bench/books 的模式有幾個敘述會掉到逐列退路。
  kill：產生的 torch 比手寫 torch 慢 2 倍以上；或比修完的 RTMB 慢；或 bench/books 的模式有三成以上含逐列退路的敘述。
- **S3（只有 S1、S2 都過才做）**：torch 只接 louis 的熱路徑（列的 ll、D、S、t2），包在 louis_obj() 的介面後面，
  其他全部（TMB Laplace、sdreport、tmbstan、aghq、casewise）留在 RTMB。kill：完整 ML 配適快不到 2 倍，或維護兩套 codegen 的測試失敗率上升。
- **torch-tmb 完整版**：不建議開始。重新評估的條件：jaba 真的需要 GPU 規模的資料（每個運算 1e6 元素以上），
  或出現一個能用的 torch 稀疏 Cholesky 加 adjoint。

### 4.5 建議
- 現在不換底層，也不做 torch-tmb。理由：(1) 最大的差距是 logspace_add，RTMB 內一天就能修；(2) 修完之後 torch 的單執行緒優勢只剩 1.1–1.6 倍；
  (3) 多執行緒可以用行程層級在 RTMB 做到；(4) torch-tmb 要重寫稀疏 Cholesky、tmbstan 的取樣介面、sdreport、模擬，以月到年計，而 jaba 近期的模式用不到大型稀疏 Laplace。
  向量化 DSL 讓「codegen 對到 torch」比我原先想的便宜（S2 只要幾天），所以 S2 值得在 S1 之後做，但它只回答「熱路徑能不能搬」，不回答「整個 TMB 能不能搬」。
- 保留一個便宜的選項：S1 的結果若顯示 torch 在大資料、多執行緒下有 2 倍以上的優勢，再做 S3（只接熱路徑）。

## 5. 給工程線的檢查清單
- 改 logit_pick()、.lse、ord_cols 的 log-sum-exp；每個改法都要和舊版比 fn（1e-12）與 gr（1e-8），並測極端 logit（±50、±700）。
- louis.R 的 tp_wh 註解（「著色」）改成 subgraph。
- 以後的計時交替輸入，避開 RTMB 的結果快取；單次量測改成 5 個新點的中位數。
- 新寫的 DataEval 閉包不要直接用迴圈變數。

## 限制
一份資料（seed 2026 的 TPPCM 400 × 10）、一台機器、手寫 PCM 的小例。第 2 節的整體預測是用小例的比值推到 jaba 的磁帶，還沒有在 jaba 上實際跑。
torch 的每次運算開銷只量了 a * b + a 這種簡單運算。GPU 的部分是推論。
