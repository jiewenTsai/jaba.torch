# P4b 盤點：舊 RTMB 入口與引擎檔（工程組，2026-12-15）

只盤點，不刪檔。比對對象：jaba.torch `R/` 與 jaba `R/` 的 12 個同名檔。
engine_tmb.R、nested.R、recentre.R 兩邊完全相同。codegen.R 與 latent.R 只有註解差異，外加 torch_cores()。

舊入口的位置：jaba_ml 與 jaba_rtmb_build 在 R/jaba.R，jaba_elgm 與 jaba_mcmc 在 R/api.R，jaba_rtmb 在 R/rtmb_front.R。
所以 api.R、rtmb_front.R、mcmc.R 也會跟著動，雖然不在 12 檔的名單裡。
直接呼叫舊入口的測試檔有 6 個：test-torch-api-and-quad、-dispatch、-elgm、-ir-layer1、-post、-t2a2。

## A. jaba.torch 有、jaba 沒有的修正（可能要回送 jaba）

「修正」指的是行為更正或防呆。純 torch 的接線（laplace_engine = "torch"、torch_cores()、torch 專用的報錯）列在 A3，不建議回送。

### A1. 建議回送

| 檔案 | 函式 | 修了什麼 |
|---|---|---|
| jaba.R | `ml_one` | nlminb 自己回報收斂時也補一步 Newton，記下 `opt$polish`。jaba 只在 conv ≠ 0 時補，眾數閘門判不了（TD30 V1） |
| casewise.R | `adaptive_ml` | 最後一輪的估計值補一步 Newton，有現成的 outer_hess 就沿用；`fit$opt$polish` 給眾數閘門用（TD30 V1） |
| casewise.R | `weighted_ml` | 加權 ML 也補一步 Newton，補步後在新點重算 nll、Hessian、score（TD30 V1） |
| converge.R（名單外） | `ml_polish`、`mode_gate`、`polish_trace_*` | 上面三項需要的輔助函式，jaba 沒有 |
| bayes.R | `jaba_aghq` | 補步被接受後，格點尺度改用新眾數的 Hessian；jaba 沿用補步前的 Hessian。TPPCM 400×10 的誤差從 2.1e-7 降到 2.4e-9（TD30 V2） |
| bayes.R | `is_sample` | pareto_k 改用 `jaba_psis(lw)`。jaba 的 `pareto_k(lw[is.finite(lw)])` 會先丟掉 −Inf 的權重，k̂ 偏樂觀 |
| jaba.R | `summary.jaba_fit` | logit 轉換的參數在原尺度欄位回 plogis(est)，SE 用 delta 法 p(1−p)·se，標籤去掉 `logit()`。jaba 在原尺度欄位印的是 logit 值 |
| jaba.R + build.R | `jaba_build_code`、`jaba_build` | `logit_par` 從 jaba_build 傳進 `model$layers`，default_bounds 與 summary 共用。jaba 的做法是在 bounds 迴圈裡另外查 ir transform，summary 不知道這個參數是 logit 轉換 |
| jaba.R | `jaba_register` | 設 `options(jaba.ir.custom_funs = )`，jaba.ir 剖析時才認得使用者註冊的確定性函式。要先確認 jaba 的 jaba.ir 路徑有沒有同樣的需要 |
| louis.R | `louis_obj` | tp_tau 與 tp_ot 磁帶裡改用 `RTMB::rowSums(RTMB::matrix(...))`（套件內 advector 的寫法）。可能是修正，要在 jaba 驗證 base 版會不會掉成數值 |
| cut.R | `cut_bayes` | 第二步的配適傳 `check_draws = 0`（每個 ψ 抽樣不再重跑抽樣檢查），並記下 `polish` |
| cut.R | `cut_se_auto` | `cut(from =)` 時，只算第二步分數不為 0 的單位。校準群的單位不算進 SE 規則的單位數（研究組 audit_X §3.2）。只有搭配 from= 回送才有意義 |

### A2. 新功能，不是修正（要不要回送由使用者決定）

- cut.R：`cut(from =)`（`cut_from_sources`、`cut_from_check`、`cut_from_rows`、`cut_name_roles`、`cut_rename`、`cut_from_info`、`cut_from_print`、`cut_empty_units`、`cut_data1`）。
- cut.R：第一步允許一個 categorical 潛在變數（`cut_n_classes`、`cut_modules` 的 cat_latent 分支）。
- cut.R：`cut(mode = "deterministic")`（`cut_bayes_deterministic`、`cut_det_mixture_summary`、`cut_det_orig_summary`、`smi_lazy_inputs`）。這組要用 lumos。
- build.R：`jaba_build(tape = FALSE)`，不錄 RTMB 磁帶，回傳只帶 par、env、parList 的空殼（`rtmb_cenv_parent`）。
- jaba.R：`fd_hessian_inner`，差分 Hessian 時內層眾數熱啟動（TE88）。只對 torch 的 inner_u 有用。
- casewise.R：`gh_rule` 與 `stroud7_rule` 改由 lumos 提供，數值差在 1e-16。這是重構，不是修正。

### A3. 只跟 torch 有關（不回送）

louis_control 接受 "torch"、torch_dispatch、torch_laplace_engage、torch_laplace_restore、torch_needs_quadrature、`check_start_objective` 的 torch 報錯、adaptive_ml 的 `torch_quad_tol` 與 `torch_quad_recheck`、cut_fit 的 torch 預檢、unit_score_hessian 的 torch 防呆、jaba_vi 的 torch 防呆、print 的 Laplace 引擎列、torch_cores()。

### A4. 反方向：jaba 有、jaba.torch 沒有（供參考）

- build.R `jaba_build_code`：`ir_validate(ir)`，以及「transform kind not implemented in the RTMB backend」的檢查。
- build.R 逐單位對數概似（`.llu`）：bayes = TRUE 時把 `.jac` 加進最後一格。jaba.torch 沒有這一行。要確認是 jaba 新加的修正，還是 jaba.torch 刻意拿掉的。
- louis.R、casewise.R：anvl 後端（`backend = "anvl"`、anvl_louis、anvl_schur_obj）。
- jaba.R：`jaba.internal_bugs` 入口，以及指向 jabaBugs 的錯誤訊息。

### A5. jaba 自己的錯誤（2026-12-15 型 c 金標準找到）

- `RTMB::dmvnorm` 遇到奇異的共變異（`lkj_corr()` 的 S_cpc 在 logit 尺度 −41，plogis 下溢，z = −1）回傳 +Inf 的對數密度。
  - tmbstan 暖身時一步跳到那裡、接受、之後卡死（`jaba-golden/golden/posterior/flagship_c_N300/README.md`）。
  - 建議：log det 不是有限值時回 −Inf；或 dsl_lkj 把 z 夾在 (−1 + ε, 1 − ε)。
  - ML、MAP 不受影響（轉換參數有 ±15 的盒限制）。
  - jaba.torch 沒有這個問題（2026-12-15 查）。`dmnorm` 用 `linalg_cholesky`，S_cpc = ±41 時直接報錯，不回傳有限或 +Inf
    的值；`lumos_outer_optimize()`（qn 與 nlminb）把報錯當成退回的一步，照常收斂。`|> laplace()` 與 `|> integrate()`
    在 r 到 0.9993 都平滑；常態觀測下 integrate 1、2、3、10 點和精確的 Laplace 逐位相同。
  - 測的時候要注意：`as_objective()` 的 integrate 格點中心會凍結（`mode_cache$frozen`），換 φ 後要先
    `obj$refresh_centers(p)` 才是那一點的 AGHQ。沒重設時在 r = 0.76 就差 30，看起來像錯，其實是中心還在起始值。
    `jaba_fit()` 每輪都重設中心，不受影響。

## B. torch 端仍依賴舊檔的函式（封存前要先搬）

用 codetools::findGlobals 掃已安裝的命名空間，再加上字串形式的參照。`*` 表示 torch_*.R 直接呼叫，其他是它們往下的遞移閉包。

### B1. torch_*.R 直接呼叫（23 個）

| 舊檔 | 函式 | 呼叫端 |
|---|---|---|
| casewise.R | `unit_labels`* | torch_laplace_prog_obj、torch_laplace_schur_split、torch_elgm_build、jaba_gva、jaba_gvem、torch_quad_obj、torch_laplace_obj、schur_partition、jt_ul_cache、torch_fast_laplace_obj |
| casewise.R | `gh_rule`*、`stroud7_rule`* | torch_quad_obj、jaba_gva、jaba_gvem（已是 lumos 的薄包裝） |
| casewise.R | `sr_unit_info`* | torch_prepare |
| casewise.R | `unit_quadrature`* | torch_louis_obj（RTMB 橋，P4b 可能一起刪） |
| codegen.R | `expand_ranges`*、`vectorize_expr`* | torch_prog_compile_decl、torch_enum_obj、torch_enum_item_fastpath、torch_quad_obj、jaba_gva、jaba_gvem、jaba_icc |
| build.R | `positive_dists`* | torch_prog_phi_spec（frontend.R 也用） |
| build.R | `jaba_build`* | torch_fast_laplace_obj（`tape = FALSE`，只為了拿 IR、bounds 與 parList） |
| engine_tmb.R | `eng_map`*、`eng_par_list`* | torch_ir_phi_spec、torch_elgm_build、torch_elgm_obj、torch_schur_obj、torch_laplace_obj、torch_louis_obj |
| engine_tmb.R | `eng_dense_block`* | torch_dispatch（RTMB 橋） |
| bayes.R | `outer_transform`* | jaba_fit、jaba_torch_cut、torch_draws |
| bayes.R | `grid_normalize`* | jaba_fit |
| cut.R | `dsl_has_cut`*、`cut_peel`*、`paired_names`*、`cut_modules`*、`cut_split`*、`cut_data1`*、`cut_det_mixture_summary`* | jaba_fit、discrimination_bounds、lkj_inits、jaba_torch_cut、jaba_smi |
| jaba.R | `fd_hessian_inner`* | jaba_fit |
| louis.R | `louis_control`* | torch_laplace_engage（RTMB 橋） |

### B2. 遞移閉包（不含 jaba_build 時 40 個，含 jaba_build 時 82 個）

不含 jaba_build 時，B1 之外還要一起搬：

- casewise.R：`elem_data_counts`，以及 unit_quadrature 用到的 `inner_rule`、`unit_chol`。
- build.R：`call_args`。
- jaba.R：`real_matrix`。
- cut.R：`bugs_cut_emit`、`bugs_cut_parse`、`cut_from_check`、`cut_from_rows`、`cut_n_classes`、`cut_normal_args`、`cut_wrap`、`uses_any`、`cut_args`、`cut_inside`、`cut_from_sources`、`cut_name_roles`、`cut_rename`。cut.R 前半的 DSL 拆模組那一段，幾乎要整段搬。

torch_fast_laplace_obj 還在呼叫 `jaba_build(tape = FALSE)` 時，要再加 42 個：

- build.R：`censor_lines`、`check_latent_support`、`check_sr_memory`、`check_start`、`marg_mask`、`parse_model`、`put_random`、`rtmb_cenv_parent`、`sr_grid_of`、`trunc_log_mass`、`dist_cdf`、`decl_support`、`latent_decls`、`sr_memory_gb`、`loop_size_names`。
- codegen.R 幾乎全部：link_*、subst_*、mvn_group_plan、ordlogit_vec_dens、dcat_vec_dens 等。
- casewise.R：`sr_max_unit_dim`、`available_memory_gb`、`memory_limit_gb`。
- engine_tmb.R：`eng_sr_integrate`。
- jaba.R：`.jaba_reg`。

建議先讓 torch_fast_laplace_obj 改從 jaba_torch_program 的 IR 取得 bounds 與 parList，切掉 jaba_build，B2 就縮成約 35 個。
不過 `jaba.torch.fast_laplace = FALSE` 已經能整條繞過 elgm/Schur 樣板；如果 P4 最後連樣板都刪，這條依賴也就跟著消失。

### B3. 名單外、會留下的非 torch 檔對舊檔的依賴（要決定這些檔的去留）

- frontend.R：call_args、positive_dists、unit_labels
- structure.R、ir_contract.R：unit_labels；ir_contract.R 另有 eng_par_list
- psis.R：pareto_k（jaba_psis 的備援）
- converge.R：outer_hessian
- elgm_checks.R：grid_normalize
- jaba_post_adapter.R：outer_transform
- inference.R：eng_par_list、fit_cov、jaba_values、outer_labels
- methods.R：eng_last_par、jaba_draws、jaba_moment、outer_labels、unit_labels
- simulate.R：fit_values、.jaba_reg
- priors.R：call_args、loop_size_names
- efa.R：jaba_values、outer_labels
- fit_indices.R：all_discrete_data
- oracle.R：eng_map、eng_parameters、.jaba_reg
- wald_check.R：eng_with_state、outer_labels
- sr_spacing.R：eng_inner_hessian、eng_last_par、eng_random_index、sr_grid_of、unit_laplace
- 舊入口本身（api.R、mcmc.R、rtmb_front.R、blavaan2bugs.R）：跟著入口一起處理

可以重現的腳本：/tmp/claude-1000/s/429508689046/scratchpad/eng/deps2.R（從 worktree 根目錄執行）。

## 完成（2026-12-15）

- A（e848943）：拿 RTMB 當參考值的 9 個測試檔改讀凍結值（`helper-rtmb-ref.R`、`fixtures/rtmb_ref.rds`）；t2a2 與
  ir-layer1 的模式改成 `test-torch-generic-vs-rtmb.R`（通用引擎對 TMB）。順手修 `jaba_post(include_latent = TRUE)`
  在 torch ELGM 上失敗。
- B–D：e848943 的 R、tests、man、NAMESPACE、DESCRIPTION、inst 整棵複製到
  jaba-golden/archive/jaba.torch-p4b-e848943/。從這裡刪 35 個 R 檔與 9 個測試檔（control、dispatch、elgm、schur、
  t2a2、ir-layer1、l1-follow-jaba、l1-dsl-partly-data、layer1-contract），再加三個測舊 Louis 物件或 RTMB
  `aghq_summary` 的（torch-newton、torch-louis-fixed、l2-aghq-quantiles）；bc-int 去掉前兩項，l1-cut-from 去掉
  `se = "auto"` 那項，helper 去掉 `dispatch_obj`。torch-cut 第一項的 RTMB cut 值、smi-tempering、fork、l1-cut-from
  其餘改走 `jaba_fit()` / `as_objective()`。還要用的 helper 逐字搬到 `R/torch_shared.R`（bayes、build、casewise、codegen、jaba、mcmc、
  torch_elgm、torch_louis 的 17 個）與 `R/dsl_cut.R`（cut.R 的 19 個加 `cut_args`）；frontend、priors、torch_core、
  torch_smi 刪掉沒人呼叫的定義（呼叫圖從保留的匯出與 S3 方法走，codetools）。`jaba()` 只寫模式（`R/jaba_dsl.R`）。
- 沒有 torch 替代、跟著封存的功能：`surrogate_from_cg`（Neural-GLMM 接口，只在舊 Schur 物件裡）、`map` 的共用因子、
  cut 的 `se = "auto"` 等 RTMB 選項，以及第 3 節列的 RTMB 才有的事後工具。要的話從封存搬回來改寫成 torch 版。
- 重凍參考值：設 `JABA_TORCH_FREEZE_RTMB=1` 跑，helper 改用 jaba 套件（`jaba_rtmb_build` 等接到 `jaba::`）。
  用 jaba 0.9.1 重凍到暫存檔對照：108 個鍵相同（求值點逐位元一致），最大相對差 1.2e-5（LSAT7 ML 的估計值，
  最佳化容忍度）；凍結檔沿用。
