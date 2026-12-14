# 快速 Laplace 路徑改用 torch_program 前端（做法 b，2026-12-15）

## 問題

jaba.torch 現在有兩套前端，把模型變成 torch 運算：

1. **torch_program**（torch_program.R）：IR → 編譯步驟（determ / stoch），在變數環境裡求值。通用 Laplace、求積（路徑 1、2）、enumerate、GVA 都用這套。
2. **舊前端**（torch_core.R 的 torch_prepare、torch_layout、torch_evaluator，以及 casewise.R 的 unit_labels）：吃舊 jaba 程式產生器的輸出，再翻成 torch。
   - 程式產生器是 build.R 前半段 + codegen.R；torch 用 jaba_build(tape = FALSE) 呼叫它。
   - 輸出是 make_unit_f 產生的 R 程式文字，裡面有 `.U<k>` 單位矩陣、`.i<k>_<x>` 索引符號、`RTMB::AD(.init...)`。
   - 快速路徑全部用這套：elgm 樣板（torch_elgm.R，含 TE91 精度區塊）、Schur（torch_schur.R）、純 Laplace 的 D1（torch_laplace.R）。

只要舊前端還在，build.R、codegen.R、engine_tmb.R、casewise.R 就刪不掉。jaba.torch 也就一直帶著一份 jaba 的程式產生器。

## 目標

快速路徑只透過一個抽象介面拿模型結構。這個介面由 torch_program 實作，舊前端整個刪掉。

## 介面：torch_fast_frontend(prog, rnd)

回傳一個清單：

| 欄位 | 內容 | 舊前端的對應 |
|---|---|---|
| `lines` | 每條會進目標函數的隨機敘述，各含：分配族（elgm_fams 的名稱）、引數運算式（具名清單）、反應值、列數 n_r、每列的單位 `unit`（1..n_unit；n_unit + 1 表示全域） | prep$lines 的 dens、unit、glob、n |
| `n_unit`、`elem_unit` | Laplace 元素的單位標籤 | unit_labels() |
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

## 風險

- **單位標籤**：舊前端從單位矩陣讀「每列屬於哪個單位」。torch_program 要從 IR 的邊（ir_row_elems、ir_lat_row_units）推。觀測列只碰一個單位的 Laplace 元素時直接對應；碰多個單位（交叉）時，是 Schur 的情況，要另外標成「人 × 題目」兩種單位。
- **決定性敘述**：舊前端只接受「x[idx] <- 不含潛在變數的式子」，其他就報錯。torch_program 的 determ 步驟更一般，新前端要保留同樣的限制，不能悄悄放寬（elgm 要求 G 對 φ 線性）。
- **索引常數的快取**：舊前端的 num_consts 會把索引轉成 long 張量並快取。新前端要用 torch_program 的 static env，否則會重演 TE85 修過的「每次求值都重建索引」。
- **TE92 時間**：新前端求值若比舊的慢，快速路徑會變慢；M4 要量。
