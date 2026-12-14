# jaba.torch 元件分類表（2026-12-15，merge/path1-jit 9f0b425）

這份表的用途：

1. 寫論文時決定每個元件怎麼寫：放方法節、實作節帶一句，還是放附錄。
2. 找出該用「常態近似 + 加權點（求積或 IS）」取代、或該凍結的元件。
3. 盤點 R/ 裡舊 RTMB 引擎的殘留，決定搬到哪裡。

## 0. 分類

**類別**

- **A 等價改寫（加速器）**：換算法，但答案和直接算的版本相同，只差數值誤差。不改變估計量。
  - 論文寫法：實作節一句帶過，附出處和「與直接算的版本一致到多少」的測試。
  - 每個 A 都要有一條「直接算的版本」當對照：通用 Laplace（autograd 稠密 Hessian）、直譯求值、乘積格點。
- **B 近似選擇**：會改變估計量，論文一定要寫清楚。
  - 貝氏近似的兩處誤差各有一個旋鈕，轉到極限就收斂到全貝氏：
    - 內層：Laplace，可加 IS 修正，旋鈕是 K。
    - 外層：放點規則，旋鈕是格點層級 k 或抽樣數 S。
  - 全貝氏的金標準由 jaba.ir → jaba → tmbstan 產生，不在 jaba.torch 裡做。
- **C 診斷**：只回報，不改估計值。
- **D 介面、防呆**。

**MADL 欄**：能不能只用 MADL 的四塊講清楚——矩陣運算、梯度與二次近似、常態分布與加權平均、VAE/IWAE。

**歸屬欄**

- **T**：torch 引擎自己的程式（`R/torch_*.R` 等）。
- **S**：torch 引擎借用的舊程式，要搬家。
- **R**：舊 RTMB 引擎，torch 沒用到，屬於 jaba。

## 1. 推論方式（jaba_fit 的 method 與 cut）

| 元件 | 類 | 內容 | MADL | 論文寫法 | 建議 |
|---|---|---|---|---|---|
| ML（method = "ml"） | B | 最大化 p̃(y \| φ)；SE 來自 Hessian | 是：梯度與二次近似 | 方法節 | 保留 |
| MAP（"map"） | B | 最大化 p̃(y \| φ) p(φ)；用 Laplace 給後驗 SD | 是 | 方法節，標明是貝氏近似 | 保留 |
| ELGM（"elgm"） | B | 內層 Laplace × 外層格點：稀疏網格 mvQuad nHe 層級 k = 3，或乘積 GHe（Stringer 等 2023） | 大致是：格點加權和；稀疏網格的負權重比較難講 | 方法節 | 外層改成放點規則可選：格點或 IS（TL12，待實驗）。成功後可拿掉 aghq/mvQuad 依賴 |
| GVA（"gva"） | B | 高斯變分近似：箭頭形聯合 Newton；ELBO 用 1D/2D GH 或對偶 MC；EM 備援 | 是：MADL Ch 14 | 方法節 | 保留主線，變體（見第 4 節）要收斂成一種 |
| GVEM（"gvem"） | B | 變分 EM（Cho 等 2021 系） | 部分 | 與 GVA 重疊 | 候選凍結：只留 GVA |
| cut 兩階段 ML/MAP | B | 先由測量模組估 ψ，固定後估結構模組 | 是 | 方法節 | 保留 |
| cut 的 SE 修正（修正、三明治、Mancl–DeRouen） | B | 頻率學派兩階段 SE | 否：三明治與小樣本修正超出 MADL | 方法節要寫，引用即可 | 保留，但貝氏 cut 改走 IS（第 4 節） |
| 貝氏 cut（確定性 ELGM cut、"mc"、"draws" + SIR） | B | ψ 的階段一後驗 → 條件於 ψ 擬合階段二 | 是：抽樣加權 | 方法節 | 統一成「階段一後驗樣本 + 重要性權重」，k̂ 已有 |
| SMI | B | η 路徑（Carmona & Nicholls 2020） | 否 | 不寫 | TD51 已凍結；從 NAMESPACE 拿掉 |

## 2. 內層與潛在層的計算

| 元件 | 檔案 | 類 | 對照與驗證 | MADL | 論文寫法 |
|---|---|---|---|---|---|
| Laplace（內層 ψ） | torch_laplace_prog.R | B | — | 是：二次近似 / 常態近似 | 方法節 |
| 通用 Laplace（autograd 稠密 Hessian） | torch_laplace_prog.R | A 的對照（直接算的版本） | 它本身就是參照答案；超過 500 維停下（jaba.torch.generic_laplace_max_dim） | 是 | 方法節的「定義」 |
| elgm 樣板（塊對角批次 Newton、閉式 g、H、grad_closed） | torch_elgm.R | A | 對照通用 Laplace：test-torch-elgm、-elgm-mvn、-fast-logit（fn 1e-6、gr） | 實作細節（著色、三階導數）超出 MADL，但不必講 | 實作節一句 |
| 精度區塊（潛在 multi_normal：½ rᵀQr − ½ log\|Q\|） | torch_elgm.R | A | 對照通用 Laplace：test-torch-elgm-mvn（fn 4e-8、SE 3e-6） | 是 | 實作節一句 |
| 快速路徑的 logit 轉換 | torch_core.R、torch_elgm.R | A | test-torch-fast-logit | 是 | 不寫 |
| Schur 補數消去（二部圖、箭頭結構） | torch_schur.R | A | 對照通用 Laplace：test-torch-schur、-schur-loglik、-fast-logit | 是：分塊消去（MADL Ch 2） | 實作節一句，引用 Schur 補數 |
| AGHQ 求積（θ 逐單位，乘積 GH，適應性中心） | torch_quad.R | B | 點數是旋鈕；q 對 2q 檢查（C） | 是：在常態近似周圍放加權點 | 方法節 |
| Stroud-7（d = 3–6） | torch_quad.R | B | 只在 options(jaba.torch.test_stroud7) 時啟用 | 部分 | 不寫；確認不用就刪 |
| 換中心迴圈（最多 50 輪，起始值先凍結一次） | torch_api.R、lumos_recentre_loop | A（只改最佳化路徑，收斂後是同一個 AGHQ 估計量） | test-torch-quad-checks；freeze_start：test-torch-control | 是 | 方法節一句：「中心更新到收斂」 |
| Louis 恆等式（integrate × laplace 的內層 Hessian） | torch_quad.R、torch_louis.R | A | 對照 autograd：TE87（差 3e-13）；test-torch-louis-fixed 走的是別的後端 | 否（推導），但不必講 | 實作節一句，引用 Louis (1982) |
| Louis 的閉式局部導數（dbern_logit、dtppcm） | torch_quad.R | A | **缺單元測試**：只有 lab 驗證（TE88 fn 不變、TE90 logLik 相同）。要補一個「閉式開/關」比較 | 否，但不必講 | 不寫 |
| 連續區段索引（jtp_range、narrow） | torch_program.R | A | 全套測試間接驗證；TE85 fn 不變 | — | 不寫 |
| TorchScript JIT（預設關） | torch_quad.R | A | 追蹤時和直譯比對 1e-10 | — | 不寫；考慮移除（PyTorch 已 deprecated） |
| enumerate（離散潛在變數） | torch_enum.R | 精確求和 | test-torch-enum | 是 | 方法節 |
| 判別度上界 \|a\| ≤ 10 | torch_api.R | B（限制條件） | test-torch-discrimination-bound | 是 | 方法節一句 |

## 3. SE 與 Hessian

| 元件 | 類 | 對照與驗證 | 論文寫法 |
|---|---|---|---|
| quad_exact_hessian（autograd 精確 Hessian，torch_quad 系後端） | A | 內建兩方向 H·v 抽查，不一致就退回差分 | 實作節 |
| 差分 Hessian（lumos_fd_hessian_central，步長按尺度縮放） | 數值近似 | E44 | 實作節 |
| fd_hessian_inner（同上，加內層眾數熱啟動，路徑 1） | A（只改 Newton 起點） | **缺專門測試**：要補「有無熱啟動 SE 相同」 | 不寫 |
| BFGS 逆 Hessian 沿用（換中心時） | A（只改最佳化路徑） | NEWS：nll 不變 | 不寫 |
| GVA 的 Schur 補數 SE | A | test-torch-gva | 實作節一句 |

## 4. 後驗摘要、修正與診斷

| 元件 | 檔案 | 類 | MADL | 建議 |
|---|---|---|---|---|
| jaba_ranef 的三階 TMC 偏誤修正後驗平均 | torch_ranef.R | B | **否**：Tierney–Kadane 三階展開 | **用 IS 取代的第一候選**：以 Laplace（或 defensive t6）為提議，對每個單位抽 S 點，直接給後驗平均、SD 和 k̂。只需要函數值，不需要對 φ 微分 |
| jaba_ranef 的 Kass–Steffey 外層變異修正 | torch_ranef.R | B | 部分 | 貝氏下改成「外層 φ 樣本 × 內層條件後驗」的混合（latent.R 的 Stringer 等 2023 §3.3 做法）；ML 下保留，引用即可 |
| laplace_is（ELGM 每個格點的 Laplace IS 修正，共同亂數） | torch_api.R | B | 是 | 保留；這是內層旋鈕 K |
| jaba_laplace_check（逐單位 IS、defensive t6、Δ、k̂） | torch_laplace_quad_ll.R | C | 是 | 依 TE80 改報 Δ 對 φ 的斜率，不要只報 Δ |
| q 對 2q 求積檢查 | torch_api.R | C | 是 | 保留；旗艦模型在 5 點時會警告（TE93），要另外跟進 |
| ELGM 的 k 對 k + 1 檢查、負權重比 | torch_api.R | C | 部分 | 外層改成 IS 後，換成 k̂ 與 ESS |
| PSIS、CPO、loo、coda、posterior 橋接 | psis.R、torch_diagnostics.R | C | 是 | 保留 |
| scores、score test（strucchange） | torch_diagnostics.R | C | 部分 | 保留，附錄 |
| jaba_icc、jaba_boundary_lrt（Self & Liang 混合卡方） | torch_ranef.R | B（推論） | 否，但屬標準方法 | 保留，引用 |
| GVAQ（逐項 1D 投影 GH + sigma points）、對偶 MC ELBO、EM 備援 | torch_gva.R | B | 部分 | 收斂成一種 ELBO 近似；其他凍結 |

## 5. 舊 RTMB 引擎的殘留（R/ 裡不是 torch_* 的檔案）

背景：jaba.torch 在 12-07 從 jaba 複製出來，torch 引擎在裡面長出來。M4（cf9bd27）只把 RTMB/TMB 移到 Suggests，並證明 M0–M3 的通用路徑不載入 RTMB；舊程式一行都沒刪。

和 jaba repo 比，有 16 個檔完全相同；其他都已分岔，例如 cut.R 差 573 行，build.R、jaba.R、casewise.R 各差 150–180 行。

下表的「torch 用到」是靜態掃描（找 `名稱(` 的呼叫），不含 do.call、S3 分派與匯出給使用者的入口。

| 歸屬 | 檔案 | torch 用到的函式 | 處理 |
|---|---|---|---|
| S | build.R | jaba_build（快速 Laplace 路徑用 tape = FALSE）。更正（12-15）：不只取參數排列，make_unit_f 產生的程式文字是 torch_prepare 的輸入，快速路徑整個建在這個舊前端上 | 改寫到 torch_program 上，見 design/frontend-unify.md |
| S | engine_tmb.R | eng_par_list、eng_map、eng_dense_block | 同上 |
| S | casewise.R | gh_rule、stroud7_rule、unit_labels、sr_unit_info、unit_quadrature、weighted_ml | 求積規則與單位標籤搬進 torch_quad.R 或 lumos；其餘屬 R |
| S | cut.R | dsl_has_cut、cut_split、cut_peel、cut_modules、cut_data1、paired_names | DSL 層的模組切分，搬到 jaba.ir |
| S | frontend.R | auto_layers、default_quad_points、product_factors、fill_inits | auto_layers 屬於 IR 分析，搬到 jaba.ir；其餘搬進 torch_api.R |
| S | priors.R | prior_roles、prior_scale | 搬到 jaba.ir |
| S | bayes.R | outer_transform、is_check、pareto_k、grid_normalize | pareto_k、is_check 併入 psis.R；其餘屬 R |
| S | codegen.R | expand_ranges、vectorize_expr | 搬進 torch_program.R |
| S | louis.R、torch_louis.R | louis_dispatch、louis_obj、louis_warmup | 這是「RTMB 引擎改用 torch Laplace」的接口，屬於 jaba；torch 自己的路徑不需要 |
| S | jaba.R、api.R | jaba、jaba_ml、ml_one、check_start_objective、jaba_elgm | 舊入口。fd_hessian_inner 是這次合併放進來的，要搬到 torch_api.R |
| S | lca_classify.R、blavaan2bugs.R、mcmc.R（local_seed） | 各一個 | 個別搬家 |
| R | vi.R、nested.R、simulate.R、oracle.R、mcse.R、converge.R、inference.R、structure.R、latent.R、recentre.R、rtmb_front.R、sr_spacing.R、wald_check.R、fit_indices.R、efa.R、elgm_checks.R、densities.R、methods.R | 無（靜態） | 屬於 jaba。刪除前逐檔確認：(1) 沒有動態呼叫，(2) 這邊的修正已經搬回 jaba |

整理順序的建議：

1. **先把 S 搬家。** 每搬一個，跑全套測試和 test-m4-zero-rtmb。
2. **再刪 R。** 刪之前，把分岔的修正和 jaba 對過。
3. **最後拿掉舊入口的匯出。** 先在 NEWS 寫清楚，再從 NAMESPACE 拿掉。

做完之後，jaba.torch 應該完全不需要 Suggests RTMB/TMB；對照答案由 jaba 產生。

## 6. 論文的骨架（從這張表推出來）

- **方法節**（全部 MADL 程度）：
  - 三層模型；
  - 內層常態近似（Laplace）；
  - 潛在層與外層在常態近似周圍放加權點（求積或 IS），兩個旋鈕（K、k 或 S）收斂到全貝氏；
  - ML、MAP、GVA、cut 是同一個框架的不同用法；
  - 可靠度用 k̂、q 對 2q 檢查回報。
- **實作節**（一段）：
  - 列出 A 類加速器與出處：Schur 補數、Louis (1982)、閉式局部導數、塊對角批次 Newton；
  - 說明每個都和直接 autograd 的版本一致到 1e-6（附測試名稱）。
- **驗證節**：
  - 對 jaba → tmbstan 的全貝氏金標準比較；
  - 模擬研究的偏誤與涵蓋率；
  - 貝氏部分做 SBC。
- **不寫**：SMI、JIT、Stroud-7、GVA 的其他變體。

## 7. 這張表找到的待辦

- [ ] 補測試：Louis 閉式局部導數開/關（dbern_logit、dtppcm 在路徑 1）；fd_hessian_inner 有無熱啟動
- [ ] jaba_ranef：TMC 換成逐單位 IS（第 4 節）
- [ ] 外層 IS（TL12）實驗：外層 4–6 個超參數的模型，比較 ELGM 格點、外層 IS、jaba → tmbstan
- [ ] 貝氏 cut 統一成「階段一樣本 + 權重」
- [ ] GVA 變體收斂；GVEM、SMI 凍結並拿掉匯出
- [ ] 第 5 節的整理（S 搬家 → R 刪除 → 舊入口拿掉）
- [ ] 旗艦模型的點數（q 對 2q 在 5 點時警告，TE93）
