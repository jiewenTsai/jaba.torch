# 快速 Laplace 路徑改用 torch_program 前端（做法 b，2026-12-15）

## 問題

jaba.torch 現在有兩套前端，把模型變成 torch 運算：

1. **torch_program**（torch_program.R）：IR → 編譯步驟（determ / stoch），在變數環境裡求值。通用 Laplace、求積（路徑 1、2）、enumerate、GVA 都用這套。
2. **舊前端**（torch_core.R 的 torch_prepare、torch_layout、torch_evaluator，以及 casewise.R 的 unit_labels）：吃舊 jaba 程式產生器的輸出，再翻成 torch。
   - 程式產生器是 build.R 前半段 + codegen.R；torch 用 jaba_build(tape = FALSE) 呼叫它。
   - 輸出是 make_unit_f 產生的 R 程式文字，裡面有 `.U<k>` 單位矩陣、`.i<k>_<x>` 索引符號、`RTMB::AD(.init...)`。
   - 快速路徑全部用這套：elgm 樣板（torch_elgm.R，含 TE91 精度區塊）、Schur（torch_schur.R）、純 Laplace 的 D1（torch_laplace.R）。

只要舊前端還在，build.R、codegen.R、engine_tmb.R、casewise.R 就刪不掉。jaba.torch 也就一直帶著一份 jaba 的程式產生器。

## 改走的路（TE94 之後，使用者同意 P1–P4，12-15）

原計畫要寫轉接層，把 elgm、Schur 樣板搬到 torch_program 上（見下方「原計畫」）。TE94 量過之後發現不必：通用 AD Laplace（torch_laplace_prog_obj）本來就建在 torch_program 上，也處理三層。它慢只因為 Hessian 是一次一個方向反傳。

- **P1**：通用 Laplace 的 Hessian 改用一次批次反傳（lumos 0.5.3 的 lumos_batched_grad；vmap 不支援的運算會自動退回逐次反傳）。屬於精確改寫。
- **P2**：通用 Laplace 加上交叉結構 is_schur。
  - 在 ψ 變數的子集裡找 p 側（自成小塊）與 q 側（少量交叉元素）。
  - H 存成 (B, C, D)，Newton 步、log det、IFT 求解與事後標準差都走 Schur 補數。
  - 測試：test-torch-laplace-schur.R，和稠密 Hessian 比。
- **P3（做完，結論和原先預期相反）**：旗艦 a、b、c 完整估計時，AD 批次 Hessian 比 Louis 慢 1.6、1.5、1.2 倍，估計值一致到 1e-13。
  - 原因：K 組餘切向量要穿過整個求積的計算圖；Louis 用每人的後驗動差加 Bernoulli-logit 閉式，不必做二階 AD。
  - 處置：**Louis 保留為預設，當成 A 類加速器**；AD 是參照答案（options(jaba.torch.louis = FALSE)）。
  - 新測試 test-torch-louis-vs-ad.R 比對兩者。P4 不封存 Louis。
- **P4**：快速路徑改走通用版。elgm 與 Schur 樣板、Louis、舊前端，以及 build、codegen、casewise、engine_tmb，都**移到 jaba-golden 封存**，不直接刪（使用者 12-15 指示）。
  - torch_cut、診斷、lq_schur_*、laplace_check 改接通用版。
  - elgm 的內層 AGHQ（quad_points > 1）與 TE91 精度區塊怎麼處理，刪除前再請使用者決定。
- **P4a（做完，12-15）**：jaba_fit() 與 torch_cut 的純 Laplace 只走通用版，不再呼叫樣板，也不再用 jaba_build(tape = FALSE) 重建模型。
  - backend 標籤改成通用版偵測到的結構：torch_laplace_block、torch_laplace_schur、torch_laplace_dense。jaba_fit() 把標籤寫進 report$backend（每個 backend 都寫）。
  - 「快速路徑不適用」的提示改成只在 Hessian 是稠密時出現：K > 50 提示，K > generic_laplace_max_dim（500）停下。
  - options(jaba.torch.laplace_dense = TRUE) 強制稠密 Hessian，當參照答案。改寫的測試（test-torch-laplace-mvn、-laplace-logit、-step4-signature、-outer-opt）都是「結構化對稠密」。
  - 找到並修好一個缺口：通用版的 scores() 回傳 NULL，jaba_scores() 原本會出錯。torch_cut 的夾心 SE 靠 jaba_scores()，若 stage 2 是純 Laplace，會默默退回 Murphy-Topel SE。現在改用 unit_ll_t，每批 256 個單位一次批次反傳，和逐單位迴圈一致到 4e-17。
  - elgm 的內層 AGHQ：jaba_fit() 一直是用 quad_points = 1 呼叫樣板，所以 jaba_fit() 沒有失去功能；要內層求積就用 |> quadrature()。TE91 的精度區塊（multi_normal(prec = Q)）在通用版裡由 AD 處理，test-torch-laplace-mvn 和稠密比對通過。
  - 樣板檔（torch_elgm.R、torch_schur.R）暫時不封存：舊入口 jaba_elgm(control = list(laplace_engine = "torch")) 經由 torch_laplace.R 仍在用（test-torch-t2a2、test-torch-schur）。和 P4b 一起移到 jaba-golden。

## 原計畫（已改走上面的路，保留作紀錄）

## 目標

快速路徑只透過一個抽象介面拿模型結構。這個介面由 torch_program 實作，舊前端整個刪掉。

## 三層結構（使用者提醒，12-15）

jaba.torch 是三層，不是兩層：

- **個人層 θ**：逐單位求積，integrate() / quadrature()，也就是 IR 的 sr 層。
- **內層 ψ**：題目、評分者、群集的隨機效果，用 laplace()；可能交叉。
- **外層 φ**：用 ML、MAP、ELGM、GVA 處理。

現況：

- 快速路徑（elgm 樣板、Schur）只處理 ψ + φ 兩層。路徑 4 的入口要求沒有 sr。
- 三層模型走路徑 1：torch_laplace_quad，也就是 torch_quad 加 Louis。三型旗艦 CCREM 都在這裡。路徑 1 已經建在 torch_program 上，這次改寫不動它。

設計要求：介面不能把兩層寫死。每條敘述的每一列都要能同時標出 θ 單位與 ψ 單位，每個潛在變數都要標出所屬的層。這樣以後路徑 1 的內層 ψ 也能換成塊對角或 Schur 的結構化 Newton，不用再改一次前端。路徑 1 的內層現在是通用 Newton 加 Louis，是旗艦模型最慢的部分（TE85–TE89）。

## 介面：torch_fast_frontend(prog)

回傳一個清單：

| 欄位 | 內容 | 舊前端的對應 |
|---|---|---|
| `layers` | 每個潛在變數屬於哪一層：θ（sr）、ψ（random）、離散（marginalize） | model$layers |
| `lines` | 每條會進目標函數的隨機敘述，各含：分配族（elgm_fams 的名稱）、引數運算式（具名清單）、反應值、列數 n_r。每列的單位分層標出：`unit_theta`（θ 的求積單位）、`unit_psi`（ψ 的 Laplace 單位；交叉時有兩欄，例如人與題目），NA 表示不依賴該層，n_unit + 1 表示全域 | prep$lines 的 dens、unit、glob、n（舊前端只有一種單位） |
| `units` | 每層各自的單位標籤：θ 與 ψ 各一組 elem_unit、n_unit；ψ 交叉時另給二部圖的兩側 | unit_labels()（只有一層） |
| `pos` | 每個 Laplace 變數的元素在 ψ 向量的位置（NA = 不估計，補在尾端） | torch_layout(prep)$info[[v]]$pos |
| `phi` | 外層參數排列、轉換（identity / log / logit）、map、起始值 | eng_par_list(model$obj)、torch_ir_phi_spec(…, tmb, …) |
| `eval_arg(psi, ph, line, expr, rows)` | 給定 ψ 與 φ，算某條敘述某個引數在指定列的值（tensor） | torch_evaluator(prep, lay, …)$eval_arg |
| `det` | 決定性敘述：給 φ 的清單，算出依賴 φ 的決定性變數（例如 lkj 的 R） | torch_ir_apply_det(ph, prep) |

elgm 與 Schur 的探測邏輯（probe_linear、probe_scale、二部圖分塊）不改，只把資料來源換成這個介面。

## 里程碑

每一步都獨立 commit；每一步都跑全套測試（NOT_CRAN=true）與 test-m4-zero-rtmb。

1. **M1 介面與新前端**：寫 torch_fast_frontend()，舊前端包一層同樣的介面（legacy adapter）。
   - 驗證：對所有走快速路徑的測試模型，兩邊的 lines、pos、phi 逐項相同；eval_arg 在隨機 (ψ, φ) 的值相同到 1e-12。
2. **M2 elgm 樣板改走介面**：torch_elgm_build 只讀介面；options(jaba.torch.fast_frontend = "prog" | "legacy") 切換，預設 legacy。
   - 驗證：兩種設定下結構張量（offset、x、g0、a、gidx、vs、…）完全相同；fn、gr、SE 相同到 1e-10。測試：test-torch-elgm、-elgm-mvn、-fast-logit、-laplace-check、-ranef-ks-and-elgm-k4。
3. **M3 Schur 改走介面**：同上。測試：test-torch-schur、-schur-loglik、-fast-logit。
4. **M4 切預設為 prog**：全套測試；TE92 的 9 組計時，logLik 與係數不變，時間不變差。
5. **M5 刪舊前端**：
   - torch_prepare、torch_layout、torch_evaluator、torch_num_consts、torch_ir_apply_det 的舊版；
   - torch_laplace.R 的 D1：它服務 jaba_ml(laplace_engine = "torch")，屬舊入口，和第 6 步一起拿掉；
   - jaba_build(tape = FALSE) 的呼叫。
   - 之後 build.R、codegen.R、engine_tmb.R、casewise.R 對 torch 都不再必要。
6. **M6 刪舊 RTMB 引擎與舊入口**：分類表第 5 節的 R 類檔案，與 jaba_ml、jaba_elgm、jaba_mcmc、jaba_rtmb、jaba_rtmb_build 的匯出。
   - 刪之前，逐檔和 jaba repo 比對，把分岔的修正列成清單給使用者看。
   - DESCRIPTION 拿掉 Suggests 的 RTMB、TMB、tmbstan（對照答案改由 jaba 產生）。

7. **M7（之後，選做）路徑 1 的內層換成結構化 Newton**：θ 求積在外，ψ 的 Hessian 用塊對角或 Schur。目標是旗艦 CCREM 的內層。M1–M6 完成後另外評估。

## 風險

- **單位標籤**：舊前端從單位矩陣讀「每列屬於哪個單位」。torch_program 要從 IR 的邊（ir_row_elems、ir_lat_row_units）推。觀測列只碰一個單位的 Laplace 元素時直接對應；碰多個單位（交叉）時，是 Schur 的情況，要另外標成「人 × 題目」兩種單位。
- **決定性敘述**：舊前端只接受「x[idx] <- 不含潛在變數的式子」，其他就報錯。torch_program 的 determ 步驟更一般，新前端要保留同樣的限制，不能悄悄放寬（elgm 要求 G 對 φ 線性）。
- **索引常數的快取**：舊前端的 num_consts 會把索引轉成 long 張量並快取。新前端要用 torch_program 的 static env，否則會重演 TE85 修過的「每次求值都重建索引」。
- **TE92 時間**：新前端求值若比舊的慢，快速路徑會變慢；M4 要量。
