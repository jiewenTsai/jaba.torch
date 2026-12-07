# 分叉紀錄

- 來源：jaba commit a5f2cd6（2026-12-07，分支 louis-engine，worktree api-consolidate）。快照在 checks/golden/jaba_a5f2cd6。
- 決定：TD03、TD06。實驗階段 jaba.torch 自己維護前端（內嵌式模式介面）、IR，以及外層 ELGM、cut、SMI、SAM。等兩邊成熟再討論要不要把語法和 IR 抽成獨立套件。
- 做法：第一個分叉 commit 原樣複製 jaba 的 R/、NAMESPACE、inst/。之後的修剪和改寫都是另外的 commit，用 `git diff <分叉 commit> -- R/` 就看得到和 jaba 的差異。
- 和 jaba 不同的地方都記在這裡：
  - DESCRIPTION：套件名改成 jaba.torch，Imports 加 torch。
  - 新檔 R/torch_core.R、R/torch_louis.R（TD12 commit 1，從 lab/jaba_torch/jt_core.R、jt_louis.R 搬來）：
    - 名稱 jt_* 改成 torch_*（torch_prepare、torch_layout、torch_evaluator、torch_chunks、torch_scatter、torch_hess_part、torch_louis_obj）；
      統計欄位 jt_stats 改名 torch_stats。
    - 拿掉 `library(torch)` 與頂層的 `dt64 <- torch_float64()`（改成函數 `dt64()`，套件載入時不碰 libtorch）。
    - `registerS3method("[", ...)` 三行改成 NAMESPACE 的 `S3method("[", jpsi)`、`jnode`、`jphi`。
    - NAMESPACE 加 `importFrom(torch, ...)` 22 個函數（codetools 掃出，加 torch_sigmoid、torch_get/set_num_threads）；不用 `import(torch)`。
    - 原型的 options(jt.*) 改名 options(jaba.torch_*)：ridge、debug、debug_inner、inner_tol、trace、warm_h、memo_floor、v_noJ，
      只給比較與除錯用，不寫進文件。批數改由 `control = list(torch = list(chunks = ))` 給（預設 8；任務 Z1 起預設依記憶體估計）。
    - 原型的 jt_install()（assignInNamespace 換掉 louis_dispatch）不搬，改成 louis_dispatch 裡的正式分派（commit 2）。
  - laplace_engine = "torch" 的接線（TD12 commit 2）：
    - R/louis.R `louis_control()`：接受 "torch"；多回傳 `torch = torch_control(control$torch)`（chunks 預設 8、threads 預設 NULL；
      未知元素、非正整數報錯）。`jaba_control_names` 加 "torch"（不傳給 nlminb）。
    - R/louis.R `louis_dispatch()`：engine == "torch" 時交給 `torch_dispatch()`（R/torch_louis.R）。auto 永遠不選 torch。
      torch_dispatch 明確指定就不退回 TMB：沒有 Laplace 層、`jaba.louis_shared`、沒裝 libtorch、ψ 不稠密（C1，ψ ≥ 10 且
      `eng_dense_block()` 為 FALSE）、torch_prepare 不支援的模式，都 stop 並寫原因。
      沒有 Laplace 層（只有求積）時回 NULL 照原路走（jaba 的 "louis" 在這裡報錯，torch 不跟；研究組 P-T2a-9 層 C）。
    - R/louis.R `louis_recentred()`：回傳多帶 `caps = lo$caps`。`laplace_is_correction()`：`caps$laplace_is` 為 FALSE 時直接報錯
      （jaba 的 louis 物件沒有 caps，行為不變）。torch 物件 `caps = list(laplace_is = FALSE, shared = FALSE, casewise = FALSE)`。
    - R/casewise.R `adaptive_ml()`：`model$torch_control`（control 有給就換，同 louis_max_block 的規則）；
      `fit$laplace_engine` 多一個值 "torch"（`obj$jaba_louis$backend == "torch"`）。
    - R/casewise.R `unit_score_hessian()`：`model$laplace_engine == "torch"` 時報錯（研究組 P-M2，不混用 torch 與 RTMB 的數字）。
    - R/jaba.R `ml_one()`、R/api.R `freeze_adaptive()`：有 Laplace 層、但沒有適應性 quadrature 層的模式指定 "torch" 時報錯
      （`torch_needs_quadrature()`），不默默用 TMB。adaptive_ml() 內部每輪的固定格點估計（skip_grid_check）不算。
      D1 的建模掛鉤做好後改寫。
    - R/api.R `jaba_mcmc(method = "stan")`：laplace_engine "torch" 也報錯（同 "louis"）。
    - R/jaba.R `print.jaba_fit()`：torch 印 "Laplace layer: torch (dense Laplace, k = …, … chunks)"；`?jaba_ml` 的 control 說明加一段。
    - R/torch_core.R：`torch_state$used`（這個行程建過 torch 物件）、`torch_local_threads()`（TD-P：control$torch$threads 只在
      torch 物件的 fn、gr、換中心等函數裡生效，離開時用 on.exit 還原，不改全域設定）。
    - TD-P（研究組 TE15）：R/louis.R `louis_control()` 遇到 "torch" 配 laplace_is > 0 直接報錯；R/api.R `jaba_elgm()` 一開始就呼叫
      `louis_control(control)`，所以在找眾數之前就停（原本 TPPCM 400 × 10 要 78 秒才報錯）。`?jaba_ml` 補上：沒有 Laplace 層時
      "torch" 照原路走、數字相同、不報錯。
  - fork 保護（TD12 commit 4）：R/bayes.R 的 `is_sample()`、`grid_normalize()`（jaba_elgm 的兩個 mclapply）與
    R/latent.R 的 `jaba_latent()`，fork 之前先 `cores <- torch_cores(cores, caller)`：這個行程建過 torch 物件就改成 1 核並警告。
    原因（已驗證，lab/jaba_torch/fork_autograd.log、fork_pkg.log）：父行程跑過 torch 反傳之後，子行程再反傳就卡死，
    父行程 1 個執行緒、子行程先設 1 個執行緒都一樣（R torch 的反傳在自己的執行緒池跑，fork 後池子不在）。
    R/louis.R 的 laplace_is mclapply 不改：torch 物件在那之前就被 caps 擋掉。
  - 眾數補步（使用者 TD30，任務 V；和 jaba 的行為分岔）：
    - V1 R/jaba.R `ml_one()`：nlminb 回報收斂（conv = 0）時也補一步 Newton（R/converge.R `ml_polish()`：
      `outer_hessian()` 加 `newton_polish()`）。jaba 只在 conv ≠ 0 時經 `newton_check()` 補。
      `adaptive_ml()` 每一輪的估計（skip_grid_check）不補，最後一輪結束後補一次（用點數檢查已算好的 Hessian）。
      `fit$opt$polish` 記補步前後的 decrement、是否接受、梯度是否有限。代價：每次 ML 多一個外層 Hessian
      （有 Laplace 層時 2p 次梯度）。blavaan 的兩步沒有改。
    - V1 補（1b13564）R/casewise.R `weighted_ml()`（`jaba_ml(weights = )`）：最後一輪結束後也補一步 Newton
      （用加權磁帶的 AD Hessian，界限上的參數不動），補步後在新點重算 nll、Hessian 與逐單位 score；
      `fit$opt$polish` 同上。jaba 的加權 ML 不補步。0f8fbdc 漏了這條，加權案例（g294 等）的閘門因此判不了。
    - 補步算不出 decrement 時照實記下、閘門不過：g288（HolzingerSwineford1939 的完整模式，未加權）補步後
      ν = NA（`newton_polish()` 沒有得到有限的 decrement），1b13564 的凍結把它記成閘門不過。
    - V2 R/bayes.R `jaba_elgm()`：補步被接受後在新眾數重算 Hessian（`hess_classify()`），格點尺度用它。
      jaba 沿用補步前那一點的 Hessian。研究組 U3 §2：TPPCM 400 × 10 對參考值的差 2.1e-7 → 2.4e-9。
      ELGM 的結果多一欄 `polish`；cut bayes 每個 ψ 抽樣的 `stage2[[m]]` 也留 `polish`。
    - R/converge.R：`mode_gate()`（TD29 的眾數閘門）；`options(jaba.polish_trace = TRUE)` 記下每一次補步，
      `polish_trace_take()` 取出（給凍結與檢核的 log）。
    - R/torch_louis.R `torch_needs_quadrature()`：blavaan 來源、有殘差共變的模式指定 torch 時專門報錯（研究組 U3 §3.2）。
    - 參考值：checks/golden/ref_fork_<hash>/（tools/freeze_fork.R、tools/ml_ref.R 的 ML_OUT_DIR），run_golden.R 的 ref=fork。
  - cut(from =)（任務 2，使用者 TD28 選語法 (b)，當實驗；和 jaba 的語法分岔）：
    - 需求見 lab/research/review/req_cut_U1.md；設計、預測與結果見 lab/jaba_torch/eng_U1_cut_from.md。
    - R/cut.R：
      - `cut_args` 加 "from"。寫法有三種：`cut(from = y)`、`cut(from = y[cond])`、`cut(from = c(y1, y2[cond]))`。
      - 模組 1 只用這些觀測與列；其餘用到 ψ 的觀測只進第二步。
      - 新函數：`cut_from_sources()`、`cut_from_check()`、`cut_from_rows()`、`cut_name_roles()`、`cut_rename()`、
        `cut_data1()`、`cut_from_info()`、`cut_from_print()`。
      - 選列的做法：模組 1 裡 y 的敘述換成新的資料名 `y_from`，長度等於 y、又不是索引底的資料也一起切。
      - 第二步、聯合模式、完整模式都不動。
      - 有寫 from 時，ML 第一步、cut bayes 第一步、`jaba_pbmi()` 的第一步用 `c(data, 切好的列)`。
      - `fit$modular$from` 與 print 多印「module 1 uses only …」兩行，只在有寫 from 時出現。
    - 沒寫 from 時走原路，`mods` 和 `fit$modular` 都不加欄位。golden 與 print 的驗證見 eng_U1 §5。
    - 和需求的差距：
      - 需求 2.3 要求「只出現在第二步觀測裡的 θ 元素不進模組 1」，第一版沒有做到。這些元素留在模組 1，沒有資料，所以不改估計，但要多花求積時間。
      - 這樣做的好處是兩步的單位數相同，`cut_unit_map()`、三明治、MD、`jaba_pbmi()` 都不用改。
    - jaba 沒有 from：同一個模式在 jaba 會報 `cut() takes se =, draws =, feedback =, seed =`。
    - R/dsl.R：`jaba_model()` 文件的 cut 段加一段說明 from。測試在 tests/testthat/test-l1-cut-from.R。
    - 任務 Y（研究組 audit_X §3.2）：
      - `cut_se_auto()` 在寫了 from 時，只數第二步逐單位分數不是 0 的單位。理由文字也寫出全部的單位數（`se_auto$n_unit_all`）。
        - 原本把只在模組 1 有資料的校準群也算進去：預試 15 人時選了 315 個單位的三明治。
      - `cut_empty_units()`：print 加印「module 1 also integrates N of its M units with no data」。
        - 判斷方式是用 `jaba_casewise()`，模組 1 逐單位分數全為 0 的單位就算沒有資料。
        - torch 的配適算不出逐單位分數，所以不印這一行。
      - 沒寫 from 時這兩處都走原路。
  - 任務 Y（研究組 audit_X §2.2；eng_D1 §6）：
    - R/torch_core.R：
      - make_t_dist() 補上 `dbin_logit`。jaba 的版本呼叫 RTMB::dbinom_robust，張量進不去。
      - 二項的 size 引數當資料，留在 R。
      - 二維數值常數改成 `jconst` 類別：`[.jconst` 在 R 裡取子集（含 cbind 索引）再轉成張量。NAMESPACE 加 `S3method("[", jconst)`。
      - torch_prepare() 檢查每個密度都有 torch 版，沒有的話在建物件時報錯。
    - R/torch_laplace.R `torch_laplace_engage()`：建好物件後在 φ₀ 求一次 fn，出錯時照實報原因。
    - R/jaba.R `check_start_objective()`：torch 物件求值出錯時報引擎的原因，不報「起點是 NaN」。TMB 的路徑不變。
  - 任務 Z1、Z1b（eng_Z1、eng_Z1b；研究組 audit_Z1）：
    - R/casewise.R `adaptive_ml()` 一維求積點數檢查，只有 torch 走這些規則，TMB 不變：
      - |nll_2q − nll| > max(1, 1e-3 × 單位數)（`torch_quad_tol()`）時也重配 2q。
      - 2q 求不出值時報錯（TMB 照樣回 q 點的結果）。
      - 重配出錯時報錯（TMB 退回 q 點）。
      - `torch_quad_recheck()` 對**所有** torch 的 2q 重配都會跑，包括 shift_se 觸發的正常重配。重配結果過不了眾數閘門，或 2q 與 4q 的差超過同一個門檻時報錯。這比 TMB 嚴格：同一個案例 TMB 回數字，torch 可能報錯。
      - 門檻的校準：golden 一維檢查的 |Δ| 分布（研究組 z1a_qcheck），以及「每單位 1e-3」的推論。大 N 的真實案例沒有驗過。
    - 批數：`control$torch$chunks` 沒寫時由 `torch_auto_chunks()` 決定。
      - 估計 = 列數 × 類別數 × 節點數 × 1200 B，稠密 Louis 另加 k 項。
      - 預算是可用記憶體（MemAvailable 與 ulimit -v）的 1/4，或 `options(jaba.torch_chunk_bytes)`。
      - 批數因此會隨機器狀態改變，加總順序也跟著變；大問題的結果在捨入誤差內可能不同。
    - R/torch_laplace.R `inner_chunk()`：內層 Newton 只算還沒收斂的單位（子批，`torch_chunk_build()`）。
  - tests/testthat/（jaba 的測試沒有搬，這裡只有 torch 引擎的測試）：helper-torch.R、test-torch-dispatch.R（L1）、
    test-torch-louis-fixed.R、test-torch-newton.R（L2）、test-torch-ml.R（L4，JABA_TORCH_SLOW=1 才跑），
    fixtures/tppcm400.rds（研究組 jax 的固定中心參考值與 RTMB ML 參考值）。

## jaba 在分叉之後的改動（要不要跟進）

| jaba commit | 內容 | jaba.torch 狀態 |
|---|---|---|
| 58f9b7d（louis-engine，已 push） | louis.R newton_step() 的阻尼尺度從 max(abs(diag), 1) 改成逐元素 pmax(abs(diag), 1)。jaba lab-log E63。 | 已跟進（和 beb9112 一起套用）。原型 jt_louis.R 本來就是逐元素。 |
| beb9112（louis-engine，已 push） | 逐元素 12 次都失敗時，退回 max 共同尺度再試一輪，針對 H 不正定、對角小、非對角大的情況。jaba 第二輪測試 301 區塊 0 失敗，p_bad 仍是 13 步。 | 已跟進：只套用 jaba 58f9b7d~1..beb9112 對 R/louis.R 的 diff，git apply 乾淨，沒有衝突。原型已請工程組補上。 |
| 467eb7c（louis-engine，已 push） | aghq_summary()：只有上界的參數，q025 和 q975 不再對調。加了 tests/testthat/test-l2-aghq-quantiles.R。這是研究組 TE10 找到、轉給 jaba 的。 | 已跟進：git apply 套用 bayes.R 和測試，沒有衝突。 |
| cc9dffa（louis-engine，已 push） | cut_modules() 被 cut 的參數沒有自己的分配時，明確停下並點名參數（原本是 R 內部錯誤，研究組 TE09 回報）；jaba_model() 文件的 cut 段加上「共變項缺失和 y 有關時不要用 cut」。 | 已跟進（TD-O）：R/cut.R、R/dsl.R 用 git apply 套用，沒有衝突；jaba 在 test-l4-cut.R 的測試搬到 tests/testthat/test-l1-jaba-entry.R。man/ 不適用。 |
| a54007f（louis-engine，已 push） | louis 的 DataEval 讀值函數改在頂層建（le_getter()），斷開磁帶與閉包的循環參考；TMB 建稀疏 Hessian 失敗、RTMB 錄帶情境沒關時，outer_nlminb()、check_start_objective() 明確停下（tape_left_open()）。 | 已跟進（TD-Q）：R/ 的 diff git apply 乾淨；jaba 在 test-l1-engine-tmb.R 的兩個測試搬到 tests/testthat/test-l1-follow-jaba.R（命名空間改用 topenv()）。NEWS 不適用。torch 版的類似檢查（lab/jaba_torch/mem_cycle2.R，TPPCM 400 × 10，在 p0 建 Laplace 層物件、算 fn 與 gr、刪掉、gc()，12 輪，torch_stats 環境掛 finalizer 計數）：torch 12 個物件全部收走（louis 也是 12 / 12）；RSS 0.62 → 1.02 GB（第 1 輪）→ 第 4 輪起停在 1.17 GB（第 12 輪 1.20），是 libtorch 配置器留著的快取，不隨輪數增加。沒有 jaba 修掉的那種循環參考。 |
| c92881c（louis-engine，已 push） | BUGS 讀取器：迴圈裡的資料矩陣索引（beta[sid[i, k]]）逐列讀，不再取 n_rows² 的子矩陣。 | 已跟進（TD-Q）：R/ir.R 的 diff git apply 乾淨；測試搬到 test-l1-follow-jaba.R（BUGS 入口在分叉版是內部路徑，用 jaba.internal_bugs）。 |
| adc85fa（louis-engine，已 push） | cut(se = "auto") 是預設：100 個獨立單位以上堆疊三明治、20 到 99 MD（槓桿 > 0.75 退回兩步修正）、不到 20 兩步修正。 | 已跟進（TD-Q）：R/cut.R、R/dsl.R 的 diff git apply 乾淨；jaba 的 301 人選三明治測試搬到 test-l1-follow-jaba.R。man/、README、NEWS 不適用。golden 只比目標函數值，不受影響（n:20 20 / 20 逐位元相同；6 個 cut 案例的 fn 也和改前相同）。ML 參考值（checks/golden/ml_ref/full，a5f2cd6）的 SE 受影響：g238、g242、g304 的 cut 沒寫 se，預設改了 SE 就變（相對差 1.0、0.27、0.66）。ml_ref.R 加了 CUT_SE=corrected：所有 cut 都沒寫 se 時補上 se = "corrected"，這三案的 nll、par、SE 和舊參考值逐位元相同。g289、g293 已寫 se（"sandwich"、"md"），不受影響。**改不回的：g234**（BUGS 碼的 cut(x) 沒有 se 引數，cut_modules() 的 BUGS 分支一律用預設 "auto"，30 校選 MD，SE 和舊參考值差 27%）。 |
| 9af88bf、ef17e7d、c85c301（louis-engine，已 push） | louis.R 的註解（共用格點不當預設的原因）；版本號 0.7.0 與 golden 重錄；quick start。 | 跳過（TD22）：註解、jaba 自己的版本號與 golden、分叉版沒有的教學檔，對分叉版的程式沒有影響。 |
| 5028497（louis-engine，已 push） | newton_polish()：外層眾數用已算好的 Hessian 補一步 Newton，decrement 下降才接受。jaba_aghq()（ELGM）每次都補；jaba_ml() 在 nlminb 沒回報收斂、newton_check() 之後補。 | 已跟進（TD26）：R/converge.R、R/bayes.R 的 diff git apply 乾淨；bayes.R 那段用 prep_mode$ff 的 fn、gr，Laplace 層是 torch 時一樣適用。NEWS、bench/golden 不適用。參考值另凍結一份：checks/golden/jaba_5028497/（快照）、tools/freeze.R、tools/build_ref.R、golden_5028497.csv、elgm_5028497/tppcm400_louis.rds；run_golden.R 加 ref=5028497，預設仍是 a5f2cd6。分叉版照預設（a5f2cd6）跑 golden 時，g159 會不過（這一步改了它的值），用 ref=5028497 才過。 |
| 07d6907、9ca3a73、12c5ba2（louis-engine，已 push） | 移除使用者端的 BUGS 前端：jaba() 只收 jaba_model()，BUGS 專用引數一律停下；完整建模函數改名 jaba_build_code()（內部）；options(jaba.internal_bugs = TRUE) 讓測試與 golden 照舊用 BUGS 碼；blavaan2bugs() 等三個不再匯出。9ca3a73、12c5ba2 只改 README、NEWS、tutorials。 | 已跟進（TD-O）。07d6907 對 R/、NAMESPACE、inst/ 的 diff 用 git apply 套用，乾淨，和 torch 程式沒有衝突（R/jaba.R 裡 jaba_ml 文件的 torch 段落保留）。沒套的部分：DESCRIPTION 的標題與說明（分叉版有自己的，本來就沒提 BUGS）；man/（分叉版沒有 Rd）；bench/golden（分叉版用 checks/run_golden.R，已另外改成打開 jaba.internal_bugs、用 jaba_build_code() 的引數表，並修掉 `jaba:::match_method`；TD-R 補：重播改呼叫 jaba_build_code()，因為 golden 裡 jaba_cut() 的 60 個模組呼叫是「內嵌語法配 constants」，07d6907 之後 jaba() 拒收，TD-O 的 n:20 抽樣沒抽到，修完 61 / 61 通過）；jaba 的 test-l1-dsl.R 新測試用到分叉版沒有的 helper，改寫成 tests/testthat/test-l1-jaba-entry.R；helper-bugs.R 原樣加入。9ca3a73、12c5ba2 的檔案分叉版都沒有，不適用。 |
| e0e33da（louis-engine，已 push） | 內嵌語法裡部分給成資料的變數：auto_layers() 只在缺的元素的隨機子節點全是資料時才積掉（否則照整個沒給時的規則分層，外層的 mu_b 不再被放到固定格點上）；jaba 自己加進求積層的變數沒有 grid() 時改用適應性求積（原本 SR(-7, 7, 0.2)）；\|> quadrature() 可以用在部分給資料的變數上，作用在缺的元素。 | 已跟進（TD33）：R/dsl.R、R/frontend.R、R/jaba.R 的 diff git apply 乾淨，和 D1 的 ml_one() 改動沒有衝突；tests/testthat/test-l1-dsl-partly-data.R 原樣加入（3 / 3 通過），其餘 10 個測試檔逐檔全過（lab/jaba_torch/e0e_tests.log）。NEWS、bench/golden 不適用。golden：ref=fork 全部 436 案 435 / 435 通過（g159 不比），每案的相對差和在 b338c92（沒有這個改動）上跑的完全相同（lab/jaba_torch/e0e_golden_result.csv、e0e_golden_base_result.csv），所以不用重新凍結。附帶發現：run_golden.R 和 freeze_fork.R 對同一份程式碼算的 fn 有 1e-16 到 2e-15 的相對差（兩個工具在不同的點序下求值，TMB 內層從不同的起點開始），不是這個改動造成的。 |
