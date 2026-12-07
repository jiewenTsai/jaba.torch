# jaba 實驗紀錄裡和 torch 有關的條目（原文摘錄）

來源：jaba 的 lab-log/2026-12-07_structured-laplace-elgm.md（未進版本控制）。只摘錄，不改字。條目裡的 job tmp 路徑，在這個資料夾對應到 lab/ 底下同名的子資料夾。E44 到 E46 是 RTMB 端的對照，留著是因為 torch 的比較基準來自它們。

### E42 2026-12-07 實驗 研究線：louis 演算法在 JAX 的速度上限（已傳 C2N 2026-12-07）
問題：同一個 louis 目標函數換到 JAX 能快多少，決定要不要做 Rcpp 核心或換工具。
設定：研究線執行。job tmp/research/jax/（r_export.R、louis_jax.py、jax_st1*.json、jax_mt4*.json、rprof.out、jax_ceiling.md）。JAX 0.10.0、float64、CPU。中心固定在 p̂ 的動差中心，10 點。新點 p̂ + k·0.01（k = 1..5），每點重解內層，取中位數。
預期：決策規則。louis 對 JAX 的比值 ≥ 10 做 Rcpp 核心，≤ 2 留在 RTMB，中間交給 X8 的 Rprof。驗證門檻 fn 相對差 1e-8、gr 1e-6。
結果：
- 驗證：p̂ 上 fn 相對差 9.4e-16、gr 最大絕對差 2.9e-10；p̂ + 0.05 上 1.0e-14、2.5e-10。
- fn + gr 中位數：R/RTMB 0.696 秒；JAX Louis 結構單執行緒 0.108 秒（6.4 倍）；4 執行緒 0.068 秒（10.2 倍）；JAX 稠密 jax.hessian 單執行緒 0.757 秒（0.92 倍）。只算 fn：R 0.238 秒、JAX 單執行緒 0.054 秒（4.4 倍）。
- 我核對了 r_export.log、jax_st1.log、jax_mt4.log，數字和報告一致。
- R 的 Rprof（5 個新點）：83% 在 TMBad 磁帶。磁帶內 tp_t2（三階項）41%，tp_wh（內層每節點稀疏 Hessian）23%，tp_h 13%。
判定：比值 6.4 在中間地帶，Rprof（本條與 E41）指向磁帶本身，留在 RTMB。下一步兩個都在 RTMB 可做：t2 改成單一純量磁帶（Bell & Kristensen §3.3），內層 Newton 少叫 tp_wh。演算法在 JAX 內部也帶來 7 倍，換工具不換演算法不會變快。
研究線新設的 kill 門檻：K1 完整配適的非 .External self time 超過 40%；K2 t2 改寫後 gr 少不到 15%；K3 重跑單執行緒中位數和 0.108 秒差超過 30%；K4 有人用稠密 AD Hessian 在別的工具做到 R 的 2 倍以上。
限制：一份資料、一台機器、10 點。JAX 版是針對 PCM 手寫的，6.4 倍看成上限。沒有重現 ELGM 的動差換中心，沒量記憶體。
狀態：已驗證（實際跑過，研究線執行，工程線核對 log）。

### E43 2026-12-07 實驗 louis 目標函數在 anvl 與 R torch 的速度（接 E42）（已傳 C2N 2026-12-07）
問題：純 R 的工具（anvl 編譯到 XLA、R torch 即時執行）能不能拿到 JAX 的速度，和 RTMB 比如何。使用者同意把 anvl 裝進 job tmp 的私人 library。
設定：job tmp/research/anvl/（louis_anvl.R、louis_torch.R、anvl_ceiling 報告 anvl_torch_ceiling.md）。anvl 0.6.0.9000（GitHub main，CRAN 版沒有 pushforward）、pjrt 0.8.0.9005，protobuf 標頭檔用 apt download 解到 job tmp，沒用 sudo。R torch 0.17.0。資料、中心、點、計時方式和 E42 相同。
預期：Claude 事前推測 torch 會比 RTMB 慢（即時執行、每個運算都有 R 的呼叫開銷），anvl 介於 RTMB 和 JAX 之間。
結果：
- 能力探針：anvl f64、梯度、Hessian（前向套反向）、三階項都對。缺 dot_general、max、scatter 的前向規則和 lu 的反向規則，改寫後繞過。
- 驗證：三個工具在 p̂ 的 fn 相對差 7.5e-16 到 9.4e-16，gr 絕對差 2.9e-10；p̂ + 0.05 為 1.0e-14 與 2.5e-10。
- fn + gr 中位數：RTMB 0.696 秒；torch 單執行緒 0.255 秒、4 執行緒 0.177 秒；anvl 單執行緒 0.106 秒、4 執行緒 0.085 秒；JAX 0.108 秒、0.068 秒。只算 fn：RTMB 0.238、torch 0.165、anvl 0.049、JAX 0.054。
- anvl 編譯加第一次呼叫 3.75 秒；torch 0.11 秒。
- R torch 陷阱：R 純量乘 0 維 float64 張量得到 float32，第一次跑 log det 差 4.4e-6，修正後重跑。
判定：Claude 對 torch 的推測不成立，torch 單執行緒比 RTMB 快 2.7 倍。anvl 和 JAX 同速。差距不只在 XLA 融合，主要在 TMBad 是純量層級的磁帶。
下一步候選（未做）：louis 磁帶開 TapeConfig(vectorize = "enable")，kill 門檻 fn + gr 少不到 30%。
狀態：已驗證（實際跑過）。

### E44 2026-12-07 實驗 louis 磁帶開 TapeConfig(vectorize = "enable")（A2，接 E43）（已傳 C2N 2026-12-07）
問題：TMBad 錄向量化的運算，能不能讓 RTMB louis 的 fn + gr 少 30% 以上。使用者說「先是看看這個」。
設定：job tmp/research/vec/（vec_bench.R = r_head.R + vec_tail.R，patch_louis.R 產生 louis_vec.R，diag.R、diag2.R 找出錯位置）。資料、中心、點、計時方式和 E42 相同，taskset -c 0，ulimit -v 14 GB。worktree 的 R/louis.R 沒改，改過的副本載入後蓋掉命名空間裡的函數。RTMB 版本同 E42。
預期：kill 門檻 fn + gr 少不到 30%。
結果：
- 對照組（plain）重跑：fn + gr 中位數 0.733 秒與 0.736 秒（兩次），只算 fn 0.236 與 0.223 秒，和 E42 的 0.696、0.238 同一範圍。fn 相對差 9.4e-16，梯度和 r_ref 一致。RSS 1.15 GB。
- 全域開 vectorize：louis_blocks() 的 tp$jacfun(sparse = TRUE) bad_alloc，RSS 10.6 GB。
- 只讓求值磁帶（tp_l/tp_j/tp_h、t2、tp_o 系列）開 vectorize：tp_l$jacfun() bad_alloc，RSS 10.5 GB。
判定：直接開 vectorize 這條路不成立，連物件都建不起來。原因：tp_l 有 n_tp = 4000 個輸出（每列一個）、6 個輸入。plain 磁帶每個輸出只依賴自己那一列的少數節點，jacfun 的 4000 次反向掃描各自只走一小段。向量化之後每個運算是長度 4000 的向量節點，每一列的反向掃描都要走整條磁帶，逐列的稀疏性消失。louis 的設計正好靠逐列可分離，和 vectorize 衝突。
A2「純量磁帶是 RTMB 慢的主因」沒有被推翻也沒有被支持：這次的測試做不出來。
下一步候選（未做）：改用轉置的寫法，讓掃描次數跟輸入維度走，不跟列數走。g(z, w) = Σ_r w_r f_r(z)，∇_z g 是 6 個輸出，再對 w 取 Jacobian 得到 Dᵀ（6 次掃描）；逐列 Hessian 用 ∇_z∇_z g 的 36 個輸出對 w 取 Jacobian。這要改 louis.R 的求值結構，先在小例上量，kill 門檻同 A2。
狀態：已驗證（實際跑過，兩次 bad_alloc 的位置都有呼叫堆疊）。

### E45 2026-12-07 實驗 轉置寫法的小例子與 louis fn + gr 的拆解（接 E44）（已傳 C2N 2026-12-07）
問題：(1) 轉置寫法 g(z, w) = Σ_r w_r f_r(z) 加 vectorize，能不能比 louis 現在的逐列 jacfun 快。(2) RTMB louis fn + gr 0.73 秒花在哪裡。使用者說「這你先做做看」。
設定：job tmp/research/vec/。transpose.R 用手寫 PCM 列函數（4000 列、6 個區塊內座標 z），資料、θ 節點、ψ 用 E42 匯出的檔案，量走過 10 個節點算 ll、D、逐列 Hessian S 的時間（7 次取中位數），三臂 plain、tr_plain、tr_vec。split.R 用 jaba 的 louis 物件（r_head.R 設定）拆時間。taskset -c 0，單執行緒 BLAS。
預期：轉置加 vectorize 的 kill 門檻同 A2（louis 那一段少不到 30% 就放棄）。
結果：
- 三臂數值一致：S 差 2.3e-15、D 差 8.9e-16，ll 和直接算的相同，D 和有限差分差 9.4e-10。
- 10 個節點的 ll + D + S：plain 0.047 秒（RSS 0.39 GB），tr_plain 0.337 秒（1.25 GB），tr_vec 0.176 秒（0.61 GB）。建磁帶 0.29、2.40、0.61 秒。
- jaba 的 louis 磁帶（n_tp 4400，tp_l R^6 → R^4400，tp_h R^6 → R^158400）：10 個節點 tp_l + tp_j + tp_h 0.094 秒，只有 tp_l + tp_j 0.014 秒；eval_x 帶 S 0.106、不帶 S 0.021；hess_xl（tp_wh 稀疏 Hessian）0.081；tp_o 系列小於 1 毫秒。
- 新點 p̂ + 0.01：fn 0.218 秒（內層 3 步），接著 gr 0.545 秒，同一點重算 gr 0.328 秒。gr 裡的 t2 三階磁帶（tp_t2，R^6 → R^26400 的 jacfun）走過 10 個節點 0.287 秒，tp_ot 小於 1 毫秒。
判定：轉置寫法不成立。vectorize 讓轉置版快 1.9 倍（0.337 → 0.176），但仍比 plain 慢 3.7 倍，kill。plain 逐列磁帶在這裡已經很省，向量化沒有可以收的空間。
另外兩個發現：jaba 產生的列磁帶約是手寫的 2 倍（0.094 對 0.047，列數 4400 對 4000）。fn + gr 最大的一塊是 gr 的 t2 三階磁帶（0.287 秒，約 4 成），其次是逐列與加權 Hessian 磁帶。
狀態：已驗證（實際跑過）。

### E46 2026-12-07 實驗 研究線：logspace_add 的高階導數成本（審查 E43–E45）（已傳 C2N 2026-12-07）
問題：E45 的時間為什麼是手寫列函數的 2 倍，t2 為什麼最貴。
設定：研究線執行，報告 job tmp/research/vec/research_review.md，腳本 colored.R、col_debug.R、run_col.sh、torch_opcost.R，log col_*.log、col_cmp.log、torch_opcost.log。手寫 PCM 列套 louis 的結構，只換 log-sum-exp 的寫法。單執行緒。
預期：研究線事前的 P8（t2 改成單一純量磁帶會減半）。
結果：
- 走過 10 個節點的秒數（加權 Hessian / 逐列 S / t2）：一般運算 0.027 / 0.033 / 0.081；帶 abs 的穩定兩兩相加 0.063 / 0.073 / 0.164；RTMB::logspace_add 0.087 / 0.086 / 0.300；jaba 實際的磁帶（E45）0.081 / 0.084 / 0.287。三種寫法數值差 1e-16 量級。
- jaba 的 logit_pick()（R/densities.R:261）用 Reduce(RTMB::logspace_add, z)。R/ 下共 13 處用到 logspace_add，含 SR 求積的 .lse、序位分配、混合、零膨脹 Poisson。
- 區塊座標加手動著色、純量輸出：不開 vectorize 時 t2 比現在慢 20%，開 vectorize 快 12%，所有節點錄成一條快 30% 但要約 4 GB。
- R torch 每個運算的呼叫開銷 13 到 19 微秒。
- TMBad 的 Jacobian 是每個輸出各掃一次子圖，沒有著色（Bell & Kristensen 第 8 頁）。louis.R 註解說 tp_wh「用著色」是錯的。
- RTMB 同一輸入沒有 force.update 時回傳快取，E45 的 tp_o 0.000 可能是快取。E45 的 fn_fresh、gr_after_fn 是單次量測，第一次 gr 有 0.11 秒沒有解釋。
判定：P8 不成立（研究線推翻自己的預測）。換掉 logspace_add 就能重現 jaba 和手寫版的差距，所以 E45 說「產生的磁帶約是手寫的 2 倍」的原因是 logspace_add，不是 unpack 或索引。工程線核對過 col_*.log 的數字和 densities.R 的位置。
狀態：已驗證（研究線實際跑過；jaba 層級的預測是從手寫例按比例推的，還沒在 jaba 上跑）。

### D07 2026-12-07 討論 工程線與研究線對 E43–E46 的分歧與共識（已傳 C2N 2026-12-07）
- E45 的歸因：工程線說 jaba 產生的磁帶約是手寫的 2 倍、t2 最貴是因為三階磁帶本身。研究線（E46）指出是 logspace_add 的高階導數。工程線接受，數字已核對。
- 下一步：兩線一致，先換掉 logit_pick 裡的 logspace_add（S0）。研究線預測 fn + gr 0.73 → 0.29 到 0.40 秒，ML 配適 60.8 → 30 到 40 秒；kill 門檻 fn + gr 仍超過 0.51 秒、ML 超過 45 秒、fn 差超過 1e-12 或 gr 差超過 1e-8。工程線補充：一般運算在 |logit| > 700 會溢位，外層試極端 σ 或 θ 節點在邊緣時可能碰到，所以要有安全的寫法（平移常數或退回），並跑 golden 282 個模式確認。13 處用到 logspace_add，SR 的 .lse 和 TMB Laplace 路徑也可能一起受益。
- A3 的設計：研究線說原本的 A3 太弱（torch 的固定開銷讓它在大資料上幾乎一定贏），改成修正後在 N 2000 × J 20 比 torch 4 執行緒和 RTMB 4 個 worker，torch 快不到 2 倍就停 torch 線。工程線同意。
- torch-tmb：兩線都不建議做。決定性的理由是 tmbstan 直接呼叫 TMB 的 C++（obj$env$DLL、ADFun），torch 物件接不上；R torch 0.17 沒有稀疏 Cholesky，也沒有 vmap、jacfwd、hessian；torch 安裝 836 MB 對 RTMB 181 MB。使用者更正 Claude：jaba 的前端是向量化的內嵌語法，不是 BUGS 轉譯，所以「逐元素迴圈讓 torch 慢」的顧慮大致不成立；剩下的是 build.R 的逐列迴圈退路、[<- scatter、設限與缺失的 CDF、TMB Laplace 退路。
- 分階段：S0 換 logspace_add，S1 修正後的 A3，S2 用 torch 版函數跑產生的 TPPCM 列程式（比手寫 torch 慢 2 倍以上，或 bench/books 有 30% 以上模式落到逐列迴圈，就停），S1 和 S2 都過才做 S3（只有 louis 熱路徑用 torch）。
- 待修：louis.R 關於著色的註解；E45 的時間改成交替輸入、5 個新點取中位數重量。
- 狀態：等使用者決定要不要開始 S0。

（註：上一條 D07 的編號跳過了 D06，沒有 D06 這一條。）

### E47 2026-12-07 實驗 R torch 的 float32 對 float64（louis 零件，ψ̂ 固定）（已傳 C2N 2026-12-07）
問題：E43 的 torch 是不是 float32；換精度差多少。
設定：job tmp/research/anvl/torch_dtype.R（louis_torch.R 前 158 行，只換 dt），run_dtype.sh，dtype_*.log、dtype_cmp.log。p̂、ψ̂(p0) 固定，15 次取中位數，taskset -c 0。
結果：E43 全程是 float64（dt <- torch_float64()）。一次 Newton 零件（J、梯度、Louis Hessian）f64 0.055 秒、f32 0.043 秒；固定 ψ 的 fn + gr（含三階）f64 0.095、f32 0.075，f32 快約 1.27 倍。精度：J 相對差 5.0e-8（絕對 2.4e-4），H 相對差 2.4e-6，fn 相對差 1.0e-8，外層梯度絕對差 4.5e-5（f64 梯度最大 14.3）。在 f64 的內層眾數，f32 算出的 max|g| 是 8.6e-6（f64 1.3e-10），內層門檻 1e-8 達不到。
判定：這個規模時間主要是呼叫開銷，f32 只快 1.27 倍。精度不夠內層 Newton 收斂，也不夠用梯度差分算 SE。jaba 要用 float64。
狀態：已驗證（實際跑過）。

### E49 2026-12-07 實驗 S1：改過的 A3，TPPCM N 2000 × J 20（已傳 C2N 2026-12-07）
問題：S0 之後，資料放大到 N 2000 × J 20 時，torch 對 RTMB 還有多少優勢；4 執行緒或 4 個工作者時差多少（D07 的 S1）。
設定：job tmp/s1/run_s1.sh。RTMB 用 research/jax/r_export.R（NP=2000、NI=20，seed 2026，worktree d2dffc5，中心固定在 p̂ 的動差中心，10 個節點），同時匯出資料、中心、參考值給 torch。torch 用 louis_torch_s1.R（E43 的 louis_torch.R 只改成從資料讀 N、J），float64。計時都是 5 個新點 p̂ + 0.01k，每點重解內層，取中位數。RTMB 4 個工作者還沒實作，改用 4 個 RTMB 行程同時各跑 N 500 × J 20（taskset -c 8 到 11）估計：一個工作者的時間取 4 個行程的中位數，沒算主行程合併和每步內層同步的成本（對 RTMB 有利）。另外單獨跑一個 N 500 × J 20 分出爭用的影響。期間另有兩個 agent 各佔 1 核，負載 2.3 到 5.4。
預期（研究線 3.3 節）：(i) torch 單執行緒比 RTMB 單執行緒快 2 到 4 倍；(ii) torch 4 執行緒比 RTMB 4 工作者快 1 到 2 倍。kill（torch 路線）：(ii) 快不到 2 倍。
結果：
- 驗證：torch 和 RTMB 的 fn 相對差 4.7e-16（p̂）、5.0e-15（p̂ + 0.05），gr 絕對差 1.0e-10、2.7e-9。內層都是 3 步。
- fn + gr 中位數：RTMB 1 執行緒 4.44 秒；torch 1 執行緒 3.00 秒；torch 4 執行緒 2.05 秒；RTMB 4 個行程同時跑 N 500，各 2.54、2.56、2.57、2.65 秒；單獨跑一個 N 500 1.06 秒。
- 只算 fn：RTMB 1.48 秒，torch 1 執行緒 2.12 秒，torch 4 執行緒 1.57 秒。torch 只算 fn 比 RTMB 慢。
- 建物件：RTMB 16.3 秒（N 500 單獨 3.8 秒）；torch 第一次 fn 0.96 秒。
- 記憶體（最大 RSS）：RTMB 7.9 GB，torch 1 執行緒 10.6 GB、4 執行緒 9.8 GB，RTMB N 500 各 2.3 GB。
- RTMB 時間拆解（Rprof）：gr 裡的 t2 34%，eval_x 35%（含 tp_h 15%、tp_j 8%），hess_xl（tp_wh）21%。
- 擴充性：RTMB 單執行緒從 N 500 到 2000 是 1.06 → 4.44 秒（約線性）。4 個行程同時跑時每個慢 2.4 倍，所以 4 個工作者頂多約 1.7 倍（4.44 / 2.6）。torch 4 執行緒對 1 執行緒 1.46 倍。
判定：(ii) torch 4 執行緒對 RTMB 4 工作者的估計是 1.27 倍（2.6 / 2.05），不到 2 倍，torch 路線依 D07 的門檻停止，S3 不做。(i) 的預測也不成立：1.48 倍，不是 2 到 4 倍。研究線「資料越大 torch 越有利」不成立：torch 對 RTMB 的倍數在 400 × 10 修完後是 1.87（0.476 / 0.255），在 2000 × 20 是 1.48。兩邊多執行緒都卡在記憶體頻寬，這也表示研究線排第 2 的「fork 工作者 2.5 到 3 倍」偏樂觀，實測的上限約 1.7 倍。
狀態：已驗證（實際跑過）。RTMB 4 工作者是估計值，不是實作。

### D08 2026-12-07 討論 S1 之後：停 torch 路線，下一步看記憶體（已傳 C2N 2026-12-07）
- 決定：依 D07 事先定好的門檻，torch 路線停止，S3 不做，jaba 的底層留在 RTMB。S2 已經不影響這個決定，請 S2 的 agent 收尾，只報告已有的結果（逐列退路的統計單獨有用）。
- 和 D07 計畫不同的地方：RTMB 4 工作者沒有實作，改用 4 個行程同時跑估計。這個估計沒算同步成本，對 RTMB 有利；但即使把 RTMB 的時間加倍，torch 也只快約 2.5 倍，而工作者的同步成本不可能讓它慢一倍。這點等研究線檢討。
- 新發現：N 2000 × J 20 時 RTMB louis 要 7.9 GB，torch 版要 10 GB 以上。記憶體量和記憶體頻寬才是兩邊共同的限制，多執行緒和多行程都被它卡住。研究線排的下一步（內層收斂時只算一次 S、fork 工作者、Hessian 重用）要重新排序，fork 工作者的預期改成約 1.7 倍。記憶體來源是 tp_h（R^6 → 逐列 36 個元素）和 t2 的 jacfun，下一步先量各磁帶的大小。
- 狀態：停 torch 是照事先門檻做的決定；下一步的排序是 Claude 的建議，等使用者確認。

### E50 2026-12-07 實驗 S2：從產生的列程式跑 torch（研究線執行，S1 停損後收尾）（已傳 C2N 2026-12-07）
問題：jaba 產生的密度程式能不能不寫新編譯器就在 torch 上跑；比手寫 torch 慢多少；golden 和 bench/books 有多少模式會掉到逐列迴圈。
設定：研究線 agent 執行，job tmp/research/s2/（s2_report.md、jaba_torch.R、louis_auto.R、scan_golden.csv）。把 model$make_unit_f() 產生的密度式子原樣 eval，只換它呼叫的東西：.d_* 換成 torch 版；Laplace 變數包成 jpsi，`[` 從 psi 張量 gather 並展開到節點；θ 包成 jnode；有維度的外層參數包成 jphi；.U %*% 換成 index_add。R torch 沒有 cbind 矩陣索引，改用 gather；RTMB 密度的 which() 加 `[<-` 散佈改成堆疊後 gather。原型只支援 identity 變換，不支援不加索引的整個陣列，先驗假設逐列可分，逐列迴圈、邊際化、CDF 直接拒絕。
預期（D07 的 S2 門檻）：產生的 torch 比手寫 torch 慢 2 倍以上，或 30% 以上的模式落到逐列迴圈，就停。
結果：
- TPPCM 400 × 10：自動版 fn 相對差 9.42e-16（p0）、1.05e-14（p1），gr 絕對差 2.93e-10、2.52e-10，和手寫版相同。新點 fn + gr 中位數（同一工作階段交替跑，手寫 / 自動）：0.28 / 0.256，0.323 / 0.258，0.356 / 0.268，0.359 / 0.317 秒。自動版每輪都略快，機器有負載，數字會飄。
- 同一套 louis 演算法直接套到另外兩個模式：2PL 隨機題目 500 × 20（K = 40）fn 相對差 6.15e-16 / 1.38e-15、gr 絕對差 5.68e-10 / 4.74e-11，torch fn + gr 0.135 秒；GRM 隨機 log_a（24 個固定 cut）fn 相對差 3.33e-16 / 7.65e-15、gr 絕對差 7.18e-12 / 1.86e-09，0.151 秒。同一點 RTMB louis 跑一次 0.345、0.396 秒，不是交替對照。
- golden 全套 434 個模式（386 秒）：逐列迴圈 12 個（2.8%），有潛在變數的 271 個裡只有 2 個。其他結構：依層遞迴 6、邊際化 27、CDF 12、MVN 或 Wishart 13、`[<-` 散佈 80。較難轉 torch 的合計 64 個（14.7%）。外層變換 .tr_log 170、simplex 10、pd 10。
- bench/books 只掃了 5 個腳本、14 個模式就依 D08 停止：逐列迴圈 0 個，3 個是 b06_ordinal 的依層遞迴。其餘約 35 個腳本沒掃。
- 做成正式功能的工作量（研究線推論，未驗證）：密度、變換、index_put 約 1 到 2 週，設限 CDF、MVN 先驗、邊際化再約 1 週。
判定：S2 的兩個停損都沒觸發。產生的程式對到 torch 很便宜，前端不是障礙。但 S1（E49）已經讓 torch 路線停止，所以這條只當紀錄，不投入。
狀態：已驗證（研究線實際跑過）；books 的計數不完整；工作量是推論。

### E51 2026-12-07 實驗 研究線：Laplace 層的結構清點（快照 02d8fbf）（已傳 C2N 2026-12-07）
問題：jaba 的模式裡，Laplace 層有多少需要一般稀疏 Laplace（C3），多少只要小稠密區塊、區塊對角或箭頭結構。
設定：研究線 agent，job tmp/research/audit/（audit_report.md、audit.csv、counts.txt、probe.R、golden_audit.R、books_audit.R、books_log/）。測試組照 golden.R 包住 jaba()，書例逐式只建模不配適。在起始值取 TMB 內層 Hessian（spHess）的稀疏樣式；適應性求積時先把 θ 併成求積單位，看積掉 θ 後 Laplace 元素的連結（Schur 樣式）；固定格點時直接讀 spHess。記錄區塊大小、nnz、密度、稀疏 Cholesky 的 nnz(L)（AMD 與自然順序）、箭頭邊界大小。類別：C0 沒有 Laplace 層，C1 區塊對角，C2 小稠密塊，C3 一般稀疏。
預期（kill）：心理計量模式的 C3 超過 10%，「一般稀疏 Laplace 對心理計量線不重要」就不成立。
結果：建模 525 次，去重 316 個模式（測試 255、書 61）。全部 C0 224、C1 86、C2 2、C3 3、未分類 1。心理計量 C0 67、C1 49、C2 1、C3 2、未分類 1，C3 佔 2 / 119 = 1.7%（只算有 Laplace 層的 2 / 50 = 4.0%）。θ 放 laplace() 的心理計量模式 22 個，20 個是 C1（每人一塊，1 到 3 維）。兩個心理計量 C3 都是 VerbAgg 的 glmer 式交叉寫法（人與題目都放 Laplace）：θ 316 + b 24（nnz(L) AMD 8200）和 θ 316 + z 48（16660），刪掉題目就全成單點，等於邊界 24 和 48 的箭頭結構；同一資料的三層寫法（θ 求積，題目 Laplace）是 48 × 48 稠密塊（C2）。第三個 C3 是 ARMA(1,1) 的三對角鏈，非心理計量，沒有 fill。沒量到：cut(method = "bayes") 一筆；兩個固定格點模式 spHess 在 14 GB 下 bad_alloc（依分層推斷 C1）；kp08 建模本身記憶體不足；L5 測試沒跑。
判定：kill 沒有觸發。在這批模式上，心理計量線不需要一般稀疏 Laplace，箭頭結構消去就夠。限制：樣本是測試組和書例，資料小；區塊隨資料長大的情形是推斷。固定格點的 spHess 在大模式記憶體不足，是另一個記憶體問題。
狀態：已驗證（研究線實際跑過）；隨資料長大的分類是推斷。

### D09 2026-12-07 討論 使用者提出：一套介面和中介 IR，翻成 RTMB 或 torch（已傳 C2N 2026-12-07）
- 使用者的想法：維護一套介面和 IR，讓它翻成 RTMB 或 torch 去算。torch 很好，但統計建模介面很少，大多給機器學習用。
- 同時問：torch 有成熟的記憶體管理（例如 mini-batch），能不能解 E49 的記憶體問題。
- 和已有結果的關係：S2（E50）已經顯示產生的程式可以在 torch 環境求值，不用新編譯器；E51 顯示心理計量模式幾乎都是 torch 容易做的區塊結構。S1（E49）停的是「torch 取代 RTMB 求速度」，沒有否定「torch 當第二個後端」的其他理由（記憶體、GPU、生態系缺口）。
- 前例（Crossref 核對）：greta（Golding 2019, JOSS, doi:10.21105/joss.01601），R 介面、TensorFlow 後端。Pyro（Bingham 等 2019, JMLR）是 PyTorch 上的機率程式語言，Crossref 沒有 DOI，未核對。
- 狀態：使用者的想法，還沒決定。Claude 建議先量 torch 分批的記憶體，再寫後端介面的設計筆記。

### E52 2026-12-07 實驗 louis 各磁帶的記憶體（已傳 C2N 2026-12-07）
問題：E49 的 RTMB louis 在 N 2000 × J 20 要 7.9 GB，記憶體花在哪條磁帶。
設定：job tmp/mem/（mem_tail.R、run_mem.sh、mem_*.log、mem_*.rds、ops_n400j10.rds），worktree d2dffc5，TPPCM，10 個節點，單核。建物件、移中心、新點 fn、第一次 gr（錄 t2）、再一個新點 fn + gr，然後逐一把磁帶設成 NULL 並 gc，看 RSS 降多少。每階段的峰值用 VmHWM（階段前以 clear_refs 歸零）。運算數只在 400 × 10 算（tp$data.frame() 的列數）。
結果：
- 400 × 10 的運算數：tp_t2 5,336,935，tp_h 1,964,134，tp_wh 1,942,059，tp_j 294,549，tp_l 123,357，tp_o 系列合計約 3.9 萬。
- 2000 × 20（n_tp 42000，n_xl 120）RSS / 峰值（GB）：起始 0.35；model_or_build + quad_tape 1.46 / 2.61（19.6 秒）；adaptive_obj + 移中心 3.15 / 3.58（17.7 秒）；第一次 gr（錄 t2）5.84 / 7.88（57.3 秒）；之後新點 fn + gr 6.09 / 6.13（4.1 秒）。
- 刪磁帶降的 RSS（2000 × 20）：tp_t2 1.91 GB，tp_h 0.62，tp_wh 0.59，tp_j 0.08，tp_l 與 tp_o 系列看不出。全部刪完、連 louis 物件和 model$obj 都刪掉後還有 2.89 GB 沒放回（1000 × 20 是 1.71 GB，400 × 10 是 0.99 GB）。
- 1000 × 20：tp_t2 0.96、tp_h 0.31、tp_wh 0.29 GB；第一次 gr 14.6 秒，峰值 4.16 GB。
判定：t2 磁帶最大（約 1.9 GB，運算數是 tp_l 的 43 倍），錄它的時候峰值多 2 GB，而且錄一次要 57 秒，比一次 fn + gr（4.1 秒）貴 14 倍。其次是 tp_h 和 tp_wh。另有約 1.4 MB / 人的記憶體刪掉物件後不回來，可能是 glibc 沒有把小區塊還給系統，或還有地方抓著參照，還沒查。三條大磁帶都和列數成正比，這正是 torch 分批可以避開的部分（torch 不存磁帶）。
狀態：已驗證（實際跑過）；不回來的 2.9 GB 原因未查。

### E53 2026-12-07 實驗 torch 按人分批的 louis（精確累加）（已傳 C2N 2026-12-07）
問題：torch 能不能用分批把 louis 的記憶體從約 10 GB 壓到 2 GB 以下，時間不變慢（D09，使用者問 mini-batch）。
設定：job tmp/s1/louis_torch_chunk.R、run_chunk.sh，log 在 s1/big/chunk_*.log。資料、中心、參考值同 E49（TPPCM N 2000 × J 20，10 個節點，float64）。按人切成 C 批，每批各自建圖：ψ 梯度和 Louis Hessian 各批相加；log det 的導數先算整體 H，固定 W = H⁻¹，每批只對 j_c + ½ tr(W H_c) 反傳；外層 φ 只在先驗，交叉項 ∂(∇_ψ J · v)/∂φ 只用先驗算。比 E49 多算一次 H（先要知道 W）。另把 one-hot 選欄（d$tan，6 個和資料一樣大的張量）改成直接取第 cc 欄（TAN=0）。GC_MB 是 torch.threshold_call_gc。單執行緒 taskset -c 8，4 執行緒 taskset -c 8-11。kill：峰值不到 2 GB 以下，或 fn + gr 比原本慢 20% 以上。
結果（fn + gr 中位數 / 只算 fn / fn + gr 階段峰值 GB，5 個新點）：
- 原本（1 批、one-hot）：3.11 / 2.45 / 8.36
- 1 批：3.18 / 1.82 / 9.66
- 4 批：2.69 / 1.66 / 3.64
- 8 批：2.66 / 1.73 / 2.56
- 8 批、GC_MB 256：2.63 / 1.71 / 2.53
- 16 批、GC_MB 256：2.84 / 1.90 / 1.69
- 8 批、GC_MB 256、4 執行緒：1.83 / 1.20 / 2.57
- 所有版本 fn 相對差 4.7e-16（p̂）、5.0e-15 到 5.2e-15（p̂ + 0.05），gr 絕對差 1.0e-10、2.7e-9，和 E49 相同。400 × 10 分 4 批也和手寫版相同（7.54e-16、2.93e-10）。
- 對照 E49、E52：RTMB 單執行緒 fn + gr 4.44 秒，峰值 7.9 GB（之後常駐 6.1 GB）。
判定：成立。16 批峰值 1.69 GB，fn + gr 比原本快 9%。8 批比原本快 15%，峰值 2.56 GB（沒到 2 GB，但已降 70%）。分批不但省記憶體也變快，推測是工作集變小、快取命中變好（未驗證）。GC 門檻影響很小。4 執行緒只再快 1.44 倍，仍受記憶體頻寬限制。和 RTMB 比：8 批 4 執行緒 1.83 秒對 RTMB 單執行緒 4.44 秒（2.4 倍），記憶體約 1.7 到 2.6 GB 對 6 到 8 GB。
狀態：已驗證（實際跑過）。

### D10 2026-12-07 討論 torch 當第二個後端：分批成立之後（已傳 C2N 2026-12-07）
- E53 讓 torch 有一個 RTMB 在結構上做不到的好處：不存磁帶，記憶體只看一批。RTMB 的三條大磁帶（E52）要整條錄好存著，錄 t2 要 57 秒，不能每次重錄。
- 使用者問：引擎層各寫一份難不難；如果以 ELGM 和模組化為主力呢。Claude 查程式碼的回答：bayes.R（ELGM、AGHQ、EB）只透過 obj$fn、obj$gr、obj$par 碰後端（20 處），cut.R 3 處，nested.R 1 處；SE 用 richardson_jacobian 對 gr 做數值微分（inference.R:72）。所以 ELGM 和模組化這兩層幾乎已經和後端無關。要重寫的是 louis（torch 版反而比 RTMB 版簡單）、SR 求積的節點軸、casewise（1420 行，RTMB 的磁帶最多）、基本函數層（S2 估約 2 到 3 週）。留在 RTMB：tmbstan、TMB 一般稀疏 Laplace、2.8% 的逐列迴圈模式。
- 狀態：使用者在 D09 說繼續，照順序寫後端介面的設計筆記（bench/design/backend-torch.md），先不動程式碼。torch 放 Suggests、RTMB 是預設與參考後端，是 Claude 的建議，還沒確認。
