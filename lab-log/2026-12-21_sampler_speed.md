# 2026-12-21 抽樣速度、EB 主線與 IS 修正

實驗助手紀錄。詳細數字在 `2026-12-14_iwae.md` 的 TE342、TE343（之後的 TE344）。

### E01 2026-12-21 上午 實驗（已傳 C2N 2026-12-22）
問題：jaba.torch 的 MAP 與 SE 能不能幫 cmdstanr 加速（nutpie 式後端）
設定：TE342。2PL、Poisson GLMM、MNLFA，種子 1–3，4 核心，CmdStan 2.40.0
預期：資訊式暖身讓 Stan 明顯變快
結果：t_400 中位數 2PL 0.8 / 0.8 / 1.0 / 14.1 秒（Stan 預設 / 短暖身 / 加 jaba 資訊 / ChEES），Poisson 0.4 / 0.3 / 1.3 / 7.1，MNLFA 6.9 / 5.8 / 4.5 / 17.0
判定：不成立。只有 MNLFA 有幫助，大半來自暖身縮短本身
狀態：已驗證

### D01 2026-12-21 上午 討論（已傳 C2N 2026-12-22）
決定：不做給 cmdstanr／rstan 的 nutpie 式後端，不把用 MAP 幫 Stan 暖身做成功能
理由：E01 的效果小
提出：Claude 建議，使用者未反對

### E02 2026-12-21 中午 實驗（已傳 C2N 2026-12-22）
問題：ChEES 在 2PL 上為什麼比 Stan 慢約 20 倍，有沒有寫錯或沒優化的地方
設定：TE343。腳本 work20261220/diag/why_slow/
結果：同為 20 維邊際目標，ESS／梯度 ChEES 0.084，Stan NUTS 0.057。每次梯度 lumos 5.0 ms，Stan 固定點邊際 1.17 ms，Stan 聯合 0.14 ms。抽樣中每次批次呼叫 41–54 ms，連續重放只要 21 ms，原因是每次新開執行緒與 R 端每步約 8 ms 空檔
判定：抽樣器沒有問題。差距來自 2PL 不需要積分（約 2.7 倍）、自適應積分的梯度貴（約 4.3 倍）、迴圈工程損耗（約 2 倍）
狀態：已驗證

### D02 2026-12-21 中午 討論（更正）（已傳 C2N 2026-12-22）
原本說法：TE342 寫「torch 固定成本約 20 秒」
更正：20 秒是抽樣本身，固定成本約 3 秒。TE343 已記更正
提出：Claude 自己查出

### D03 2026-12-21 中午 討論（已傳 C2N 2026-12-22）
決定：先做改善 (a)，消除抽樣迴圈的工程損耗（常駐執行緒池、R 端批次轉換）
考慮過：(b) 抽樣時節點固定在 MAP，(c) 小張量融合
提出：Claude 建議，使用者確認「先做 a」

### E03 2026-12-21 下午 實驗（進行中）（已傳 C2N 2026-12-22）
問題：改善 (a) 能快多少，結果是否逐位相同
設定：lumos 工作目錄未 commit。C++ 常駐執行緒池取代每次新開執行緒。R 端數值與梯度一次轉換。自然尺度轉換改用切片讓 vmap 生效。安裝在 work20261220/lib_pool
結果：2PL，16 鏈，threads = 4：26.5 秒 → 16.5 秒（執行緒池）→ 13.1 秒（加批次轉換），mean(a) 逐位相同。等待時空轉（spin）0／5／20 ms 沒有差別，已拿掉。四個模式（2PL、Poisson、MNLFA、旗艦型 c）的前後對照還在跑：舊版 27.9 / 25.1 / 32.3 / 347.3 秒
判定：還不能判斷，等四模式對照與測試
狀態：部分已驗證（2PL）

### D04 2026-12-21 下午 討論（使用者問）（已傳 C2N 2026-12-22）
問題：把人積掉之後，2PL 難道沒有速度提升嗎
回答：每次梯度換到的 ESS 約變成 3 倍（0.019 → 0.057），但每次梯度貴約 8 倍（0.14 → 1.17 ms），整體 0.8 → 約 2.2 秒
提出：使用者問

### D05 2026-12-21 下午 討論（使用者更正方向）（已傳 C2N 2026-12-22）
使用者指出：Bock–Aitkin 也是積分，而且我們是 EB 取向
修正後的看法：積分在點估計（MML + SE + EB）上很划算，2PL 約 0.2 秒，比 Stan 全貝氏 0.8 秒快。慢的只有「積分 + MCMC」。評估 jaba.torch 應拿主線跟 Stan 比，TE342、TE343 只比了 ChEES 這條支線
提出：使用者

### D06 2026-12-21 下午 討論（已傳 C2N 2026-12-22）
問題：DINA、Q 矩陣估計、複雜潛變項走 EB 路線是否比較簡單
Claude 的看法（未實測）：DINA 最划算，類別加總是精確的，Stan 也得加總掉。Q 矩陣只有一半簡單，結構搜尋與 Q 的不確定性是難處。MNLFA 已支援。隨機斜率可行但 points^d 增長
狀態：推論，未驗證

### D07 2026-12-21 下午 討論（使用者更正 Claude）（已傳 C2N 2026-12-22）
原本說法：交叉結構（CCREM）是現在引擎的弱點，EB 路線反而比較難
更正：旗艦型 c 本身就是縱貫成長 CCREM（人的截距與斜率逐人積分，時間點效果 tau 放 ψ 層用 Laplace，二部交叉用 Schur）。TE92 N = 1000 在 20 秒內，TE327 比 Stan 快 12 倍。真正的限制是 ψ 層 Laplace 在資料稀疏時的偏誤
提出：使用者質疑，Claude 查實驗日誌後更正

### E03 補記 2026-12-21 11:40 實驗結果（改善 (a)）（已傳 C2N 2026-12-22）
結果：jaba_draws()，16 鏈，threads = 4，種子 1。秒數舊 → 新：2PL 27.9 → 10.7，Poisson 25.1 → 7.9，MNLFA 32.3 → 16.4，旗艦型 c 347.3 → 356.7。四個模式的 draws 逐位相同，自然尺度最大差 0（旗艦型 c 4.4e-16），參數名相同
判定：成立（小模式快 2–3 倍，結果不變）。旗艦型 c 沒有變快，它走 ψ 層路徑，時間花在 C++ 計算本身，不在空檔
還沒做：lumos 全套測試與 R CMD check，所以尚未 commit
狀態：已驗證（diag/why_slow/same.R、old.rds、new.rds）

### E04 2026-12-21 11:40 實驗（已傳 C2N 2026-12-22）
問題：ψ 層 Laplace 的 IS 一步校正，預測的位移準不準，成本多少
設定：原型 work20261220/diag/psi_is/psi_is.R（不在套件裡）。提議分布 0.8 N(ψ̂, H⁻¹) + 0.2 t₆，S = 200，共同隨機數，中央差分步長 0.05 SE，δ = V∇Δ。真值是把 u 改成 quadrature(points = 20) 重新估計（各組獨立，是精確邊際）。腳本 validate.R，輸出 validate.log，種子 1–3
預期：預測位移和真的位移同方向、同量級；成本幾秒
結果（log tau，以 SE 計）：
  二元每組 4 筆：真的 0.644，預測 0.525 / 0.595 / 0.498，一步之後剩 -0.119，k̂ 0.445
  二元每組 20 筆：真的 0.124，預測 0.100 / 0.104 / 0.061，剩 -0.025，k̂ 0.484
  Poisson 每組 3 筆：真的 0.631，預測 0.534 / 0.617 / 0.533，剩 -0.096，k̂ -0.050
  b0 的位移都在 0.18 SE 以內，預測也對。每個案例檢查約 2 秒（1000 次目標評估），擬合本身 0.6–2.0 秒
判定：成立。方向與量級對，一步約少估 10–20%（和 quad_check 的一步估計相同的現象）。S = 200 時種子間差約 0.05–0.1 SE，有效樣本只有 39–107
待改：門檻 0.1 SE 附近的判定不穩（每組 20 筆的案例真值 0.124，預測 0.06–0.10），要加大 S 或多個種子平均；大於 0.5 SE 時可以走第二步或改用 IS 目標重估；還沒在 C++ ψ 路徑（旗艦型 c）上試
狀態：已驗證（R 後端、d = 0 的 ψ 模式）

### D08 2026-12-21 11:45 討論（已傳 C2N 2026-12-22）
使用者要求：畫現在的架構圖與流程圖
做法：Claude 做成 artifact 頁面「jaba 生態的架構與流程」，三張 SVG（四套件分工、三層參數、主線流程）與檢查表。原檔 work20261220/diag/arch/index.html

### E05 2026-12-21 12:00 實驗（已傳 C2N 2026-12-22）
問題：值不值得在 lumos 裡自己寫 L-BFGS-B（取代 R 的 optim）
設定：diag/lbfgsb/overhead.R，包住 um_optim_cpp，量 optim 總時間與其中目標評估的時間，threads = 4
結果：optim 本身（扣掉目標評估）佔整次擬合 2PL 2.2%、GRM 2.7%、MNLFA 5.4%、DSEM 2.9%、旗艦型 c 0.9%。外層參數 9–24 個，評估 16–82 次。五個模式的有限邊界都是 0 個
判定：不成立（為了速度不值得）。邊界從沒用到，L-BFGS-B 實際上就是 L-BFGS
狀態：已驗證
附記：R 的 optim 說明寫 L-BFGS-B 來自 Zhu、Byrd、Lu-Chen、Nocedal 的 Netlib Fortran 程式

### E06 2026-12-21 12:10 實驗（已傳 C2N 2026-12-22）
問題：nlminb（PORT）會不會比 optim 的 L-BFGS-B 少用目標評估、比較快
設定：diag/lbfgsb/nlminb.R。同一個 lumos 引擎與起點，threads = 4。三種：optim L-BFGS-B（factr 1e5）、nlminb 只給梯度、nlminb 再給引擎的精確 Hessian（只限沒有 ψ 的模式）
結果（秒，目標評估次數）：
  2PL：L-BFGS-B 0.14（16），nlminb 0.26（29），nlminb + Hessian 0.49（9 次評估、7 次 Hessian）
  GRM：0.52（45），0.94（82），2.53（10、9）
  MNLFA：0.37（30），0.65（52），0.70（7、7）
  DSEM：2.39（82），1.59（52），4.31（12、10）
  旗艦型 c：5.68（79），4.61（64），有 ψ 所以沒有 Hessian 版
  五個模式三種方法的最終目標值相同（差 < 1e-6）
判定：沒有一致的贏家。nlminb 只給梯度時，簡單模式慢約 1.8 倍，DSEM 與旗艦型 c 快 19–33%。給 Hessian 次數最少但每次 Hessian 太貴，全部變慢
狀態：已驗證（單次，未重複）

### E07 2026-12-21 12:30 實驗（已傳 C2N 2026-12-22）
問題：torch 內建的 optim_lbfgs 能不能取代 R 的 optim L-BFGS-B
設定：diag/lbfgsb/torch_lbfgs.R。同一個 lumos 引擎與起點，threads = 4。torch：lr = 1、history 10、tolerance_grad 1e-7、tolerance_change 1e-9，分 strong Wolfe 線搜尋與不加線搜尋。R：factr 1e5
結果（秒、評估次數、目標值比 optim 高多少）：
  2PL：optim 0.14、16；torch Wolfe 0.11、10、+6.4e-5；torch 無線搜尋 0.14、18、-1.2e-8
  GRM：0.53、45；0.96、24、+1.3e-4；1.60、44、-1.4e-7
  MNLFA：0.40、30；0.40、20、+1.1e-4；0.69、30、-5.2e-8
  DSEM：2.28、82；2.06、42、+6.5e-4；2.05、50、-3.0e-7
  旗艦型 c：5.65、79；3.60、39、+5.1e-4；6.17、67、-4.9e-7
  沒有任何試探步失敗
判定：torch 的 strong Wolfe 版評估次數約一半，但每次都提早停，目標值差 6e-5 到 6e-4（跨引擎閘門要求 |Δll| < 1e-5，會不過）。不加線搜尋的版本收斂到相同的點，但沒有比較快。torch 的停止準則是絕對量，不隨目標值大小（約 2000–4000）縮放
狀態：已驗證（單次）

### E08 2026-12-21 13:00 實驗（已傳 C2N 2026-12-22）
問題：學出來的 embedding（method = "elbo"，參數多）上，參數留在 torch 張量裡的 L-BFGS 會不會比 R optim 快、省記憶體
設定：diag/lead_opt/run.R。2PL，J = 10，N = 1000、5000、20000，quadrature(points = 7)，threads = 4，每個設定一個獨立行程，記 VmHWM。R：optim L-BFGS-B factr 1e5（現行）。torch：optim_lbfgs lr 1、history 10、無線搜尋，參數是一個張量，引擎拿切片，梯度直接接成張量
結果（P、評估次數、整次擬合秒數、最佳化器本身秒數與佔比、ELBO 目標值、峰值記憶體）：
  N 1000：P 2020。R 94 次、0.96 s、本身 0.18 s（19.2%）、5735.3897、360 MB；torch 86 次、1.16 s、0.36 s（31.1%）、5735.3897、361 MB
  N 5000：P 10020。R 111 次、2.84 s、0.29 s（10.2%）、31250.5738、430 MB；torch 158 次、2.97 s、0.72 s（24.1%）、31250.5737、430 MB
  N 20000：P 40020。R 142 次、10.55 s、0.68 s（6.4%）、121985.0157、574 MB；torch 500 次（到上限）、26.64 s、3.92 s（14.7%）、121984.9850、660 MB
判定：不成立。三個 N 都是 R optim 比較快，記憶體相同或較少。R 的 torch 套件的 optim_lbfgs 是用 R 寫的，每一步要呼叫很多小張量運算，本身開銷比 R optim 的向量轉換還大。N = 20000 時 torch 版到 500 次上限，目標值低 0.03，表示 R optim 在這裡停得稍早
狀態：已驗證（單次）

### E09 2026-12-21 實驗：libtorch C++ LBFGS 對 R optim（學出來的 embedding）（已傳 C2N 2026-12-22）
問題：把 LEAD 的最佳化整個放進 C++（torch::optim::LBFGS），會不會比 R optim 的 L-BFGS-B 快
設定：lumos 工作副本 core_um_learned_lbfgs 原型（未提交，裝在 lib_pool）。2PL，J = 10，method = "elbo"，threads = 4。diag/lead_opt/run.R，結果 e09.txt。history 10，tol_grad 1e-7，tol_change 1e-9，max_iter 500。R optim 用預設 factr 1e5
結果（評估次數，擬合秒數，目標值）：
- N 1000：optim 94，0.98 s，5735.3897。cpp 86，0.69 s，5735.3897。cpp_wolfe 103，0.71 s，同值
- N 5000：optim 111，2.00 s，31250.5738。cpp 145，1.80 s，31250.5737。cpp_wolfe 144，1.83 s
- N 20000：optim 142，6.76 s，121985.0157。cpp 500（到上限），9.94 s，121816.7747。cpp_wolfe 失敗（中途試到 NA 參數）
- 記憶體：N 20000 時 optim 568 MB，cpp 542 MB
- 原型第一次跑出錯 "Can't detach views in-place"：zero_grad 對 view 型的梯度做 detach_。改成不呼叫 zero_grad、梯度 clone 後修好
判定：小中 N 快 10% 到 30%。大 N 時兩邊都還沒收斂（見 E10），所以時間不能直接比
狀態：已驗證

### E10 2026-12-21 實驗：LEAD 在 N = 20000 停在錯的點（已傳 C2N 2026-12-22）
問題：E09 裡 N = 20000 的 R optim 是不是收斂了
設定：同 E09 的資料。diag/lead_opt/conv.R（ELBO 預設）、conv_mml.R（MML）、run.R optim_tight（factr 10，maxit 3000）
結果：
- 預設 ELBO：optim 回報 convergence 0，142 次評估，值 121985。第 4 題 a 估成 0.000（真值 0.560），其他題正常
- 放寬 optim：415 次評估，值 121726.7，a[4] = 0.249
- C++ LBFGS：500 次到上限，值 121816.8，a[4] = 0.133
- MML（同資料）：a[4] = 0.560，其他題也都接近真值
- N = 5000 時預設 ELBO 的 a 都正常
判定：成立。LEAD 預設設定在大 N 時會把一題的鑑別度壓到 0，optim 用相對下降量判停，回報收斂但其實沒到。MML 沒有這個問題。原因未查（可能是 a 很小時 embedding 尺度和 a 互相抵消、梯度變平）
狀態：已驗證（原因未驗證）

### E11 2026-12-21 實驗：codegen 更新版重新併入 jaba.ir（0.5.0）（已傳 C2N 2026-12-22）
問題：work20261221_codegen 補齊語法後的原型，能不能照 0.4.0 的方式併回 jaba.ir，輸出不變
設定：jaba.ir 工作副本新分支 dev/2026-12-21-codegen2，本機提交 cedb380（未推送）。以新原型為底，機械式套回 0.4.0 的套件改動（直接呼叫 dsl_statement、strict 讀 option、Stan 註解改 ASCII、write_pymc_data、PyMC 資料去掉沒用到的 NA 遮罩）。裝在 lib_ir5，不動 lib_main。diag/codegen2/same.R、extra.R
結果：
- 145 個黃金 DSL 案：套件與原型都轉出 139 案，139 案程式碼、Stan 資料、PyMC 資料完全相同。stanc 0 錯，Python ast.parse 0 錯。其餘 6 案都是 cut()
- 原型的 8 個新語法案：程式碼全同，stanc 全過，PyMC 對 R 手寫 Δlogp 差 0 到 5.91e-12
- 找到原型一個小 bug：兩個 1D bernoulli() |> enumerate() 一起用時報 NA 比較錯誤，單一個時會報清楚的訊息。已在套件版補上同一個檢查
- jaba.ir 全部測試通過，R CMD check Status OK
判定：成立，可以併
狀態：已驗證

### D09 2026-12-21 討論：lumos 要替一般使用者補 libtorch 的不足（已傳 C2N 2026-12-22）
使用者提出：盤點裡「查過後不需要改」的項目（有界 L-BFGS-B、nlminb、Gauss-Hermite、Halton、Sobol、log1mexp、betainc、t CDF 等），不只是內部用，可以做成 lumos 的公開函數，補 libtorch 沒有的東西。原本 Claude 只把它們當成「內部寫法合理、不用改」。使用者要求先把盤點清單全部量過

### E12 2026-12-21 實驗：盤點清單全部量測（已傳 C2N 2026-12-22）
問題：兩份盤點列的項目，實際成本各多大
設定：diag/inventory/ 各腳本，lib_pool（含修正 (a)），threads 4 除非另註。每格是中位數
結果：
- M01 每條鏈各走 R 迴圈（threads 1，16 鏈，2PL）：42.7 s，改走批次 41.2 s。threads 4、4 鏈：3.7 對 3.9 s。抽樣結果相同
- M02 one-hot 索引（N 2000，每人 20 題，2PL 一次 f+grad）：每人同題 6.7 ms。每人不同題、題庫 100 題 20.5 ms，400 題 79.9 ms。單看運算：one-hot 對直接索引，J 20 為 8 倍，100 為 25 倍，400 為 112 倍，2000 為 560 倍
- M03 ψ 層逐元素 backward（旗艦型 c，N 150）：ψ 維度 6、12、24、48 時，fg 4、4、6、10 ms，fgh 8、10、16、30 ms，outer 18、22、33、64 ms，一次 laplace_psi 48、62、88、159 ms
- M04 d = 0 在 R 端執行（固定效果 logistic，71 個參數）：2000、20000、200000 列時 3.44、3.92、11.33 ms，同目標直接寫 torch 1.09、1.57、6.24 ms
- M05 潛在類別 C 條 tape（N 2000，J 20，走 R 引擎）：C 2、3、4、6、8 時 4.9、6.5、8.2、11.7、14.9 ms，一次算完所有類別的 torch 寫法 3.0、3.8、5.3、6.9、10.7 ms
- M06 cut 修正標準誤（6 個黃金 cut 案）：修正佔總時間 20% 到 37%。大案 g238、g289、g293 各多 5.3 到 5.8 s（總 26.6 s 左右）
- M08 ESS 自我共變數逐延遲（16 鏈）：每鏈 250 抽 0.05 到 0.22 s，1000 抽 0.40 到 1.96 s，4000 抽 5.15 到 24.89 s。FFT 版 0.05 到 0.86 s，ESS 差小於 3e-11
- L2 units = TRUE（2PL，100 次單位抽樣）：11.1 s 對 11.7 s
- L3 自己參照的決定式：jaba_model 不接受 ct[1] 這種左邊，只在舊式 BUGS 路徑出現，沒量
- L4 多變量 lgamma：寫法本來就是一次 lgamma，9.48 對 torch 9.36 ms，差 1.4e-14
- L5 Hessian 逐元素 backward 對 lumos_hessian（vmap）：P 10、50、200 時 3.0 對 2.0、9.0 對 7.0、74 對 60 ms
- G1 log1mexp：直接寫 log(1 - exp(a)) 在 a = -1e-20 得 -Inf，a = -40 與 -700 相對誤差 1。td_log1mexp 全部 0 誤差。1e6 元素前向加反向 14.9 對 45.3 ms
- G2 betainc、t CDF：1e6 元素回 R 算 pt 119.7 ms，pbeta 75.5 ms，其中張量與 R 互轉只佔 1.7 ms。libtorch 的 gammainc 54.9 ms。走 R 沒有梯度。gammainc 對形狀參數求導報錯 "the derivative for 'igamma: input' is not implemented"
- G3 Gauss-Hermite（R eigen）：7 到 101 點建表 0.03 到 0.52 ms，E[Z^2k] 相對誤差 1e-14 以內。4 維 7 點 1.76 ms
- G4 Halton（R）對 Sobol（lumos C++）：4096×4 為 19.0 對 1.2 ms，65536×8 為 535 對 35.5 ms，1048576×8 為 11180 對 610 ms。Halton 超過 10 維會壞（只列了 10 個質數）
判定：真正大的只有 M02（不平衡設計 3 到 12 倍）和 M08（長鏈時數秒到數十秒）。M01 比盤點推測小很多。補缺口的函數裡，G1 已正確，G2 缺 betainc／t CDF 與 gammainc 對形狀的梯度，G4 的 Halton 慢且限 10 維
狀態：已驗證（單機、單次，中位數）

### D10 2026-12-21 討論：三點都改（已傳 C2N 2026-12-22）
使用者決定照 E12 的建議三點都改：one-hot 改成真正的索引、ESS 改用 FFT、在 lumos 補 libtorch 缺的函數。使用者問了 FFT 是什麼、ESS 是否指有效抽樣數、FFT 算 ESS 有沒有理論依據（Claude 回答：卷積定理，補零到 2N 以上就和逐延遲加總精確相同）

### E13 2026-12-21 實驗：三點的實作與驗證（已傳 C2N 2026-12-22）
問題：改完之後結果是否不變、快多少
設定：lumos 0.8.0（本機提交 6b3192d），jaba.torch 0.5.2（本機提交 936f3cc），都未推送，裝在 lib_pool。新檔 src/lumos_special.cpp：lumos::betainc、lumos::gammainc 註冊成 libtorch 運算子（TORCH_LIBRARY），值用模板化的連分數或級數，對 a、b 的導數用前向對偶數。lumos_index_select／lumos_gather 在 C++ 呼叫 aten，索引從 1 起算、減 1 是張量運算。Halton 移到 lumos_sobol.cpp。C++ LBFGS 原型從 lumos 拿掉，原始碼存在 diag/lead_opt/proto_src/
結果：
- 索引：不平衡 2PL（N 2000，每人 20 題）一次 f+grad，題庫 100 題 20.5 → 5.6 ms，400 題 79.9 → 5.6 ms。和舊版 one-hot 的目標值、梯度、估計值、標準誤差 0
- 錄 tape 時第一次用 ix$shape 重設形狀，區塊大小不同時出錯（shape '[3, 1, 20]' is invalid）。改成 view_as(ix) 後正確
- ESS：16 鏈、100 參數，每鏈 250、1000、4000 抽時 0.21 → 0.09、1.77 → 0.24、25.22 → 0.86 s。ESS 差 6.8e-13 到 3.5e-11，Rhat 與其他欄位完全相同
- betainc 對 pbeta 最大絕對誤差 2.8e-13，t_stdtr 對 pt 1.4e-12，gammainc 對 pgamma 1.3e-14（絕對）。libtorch 原本的 gammainc 相對誤差 1.8e-9，lumos 版 7.0e-13
- 梯度對中央差分（取較小那一尾當參考，兩種步長要互相吻合）：betainc d/da 最大相對誤差 1.1e-7、d/db 8.1e-8、d/dx 1.1e-12，gammainc d/da 1.8e-7，t_stdtr d/ddf 7.1e-7，中位數都在 1e-10 左右。第一次比對最大誤差到 0.24，是 p 接近 1 時 pbeta 差分相消，不是實作錯
- 對 a 的二階導數報錯 "derivative for lumos::betainc_dab is not implemented"，對 x 的二階導數正確
- tape 能錄 lumos::betainc 與索引，換一組索引重播的值與梯度和即時計算相同
- 速度（1e6 元素前向）：t_betainc 71 ms（R pbeta 76），t_stdtr 163 ms（R pt 128），t_gammainc 112 ms（libtorch 56，但精度差 1000 倍）。第一版沒有分開「只要值」的路徑，慢 2 到 3.4 倍，改成模板後才追上
- Halton：C++ 版和舊 R 版逐位相同，可超過 10 維。1048576×8 點 11180 → 121 ms
- lumos 全套測試與 R CMD check Status OK。jaba.torch 全套測試（含新測試）與 R CMD check Status OK
- 另外發現（原本就有，非這次造成）：同一份不平衡 2PL 資料，quadrature(points = 21) 時 jaba.torch 的 logLik 和逐人 61 點 GH 手算差 0.157，61 點時差 0.005。新舊版的值完全相同。原因未查
判定：成立，三點都完成，結果不變
狀態：已驗證

### E14 2026-12-21 實驗：不平衡 2PL 的 21 點求積差 0.157，查清楚（已傳 C2N 2026-12-21）
問題：E13 發現 quadrature(points = 21) 時 jaba.torch 的 logLik 和逐人手算差 0.157。是引擎的積分寫錯，還是別的原因
設定：E13 的同一份資料（N 200，J 15，每人 8 題，seed 7），diag/quadacc/truth.R、aghq.R、where.R、qcheck.R。真值用每人 stats::integrate（rel.tol 1e-12）
結果：
- 同一組參數（61 點 MML 的估計值）：引擎 3、7、21、61 點的誤差 -3.11、-2.09、+0.116、+4.1e-4。在 R 獨立寫的適應性 Gauss-Hermite（optimize 找眾數、差分取曲率）3、7、21 點誤差 -3.11、-2.09、+0.116，和引擎完全相同。非適應性 GH 7、21、61 點 -2.71、-0.276、-0.0047
- 真值參數下：引擎 7 點誤差 -8.5e-5，21 點 -9.7e-12
- MML 估計值本身極端：第 9 題 a 在 7、21、61 點時是 4.09、11.22、10.35（真值 0.81），第 4 題 a 估到 0.00。21 點時 logLik 高估 0.155，估計值被拉到 11.22
- 現有 lumos_callback_quad_check：7 點時估計移動 0.33 SE（目標值變 -0.084），61 點 0.03 到 0.11 SE。21 點時資訊矩陣不正定（警告「1 eigenvalues not above zero」），沒有 SE，檢查不留紀錄，沒有提示
- 同一份資料用 MAP（a 有 lognormal(0, 0.5) 先驗）：7 點、21 點的 a 都在 0.587 到 1.46，沒有極端值
判定：不是程式錯誤。引擎的適應性求積和獨立實作逐位相同，參數正常時 21 點準到 1e-11。差距來自這份稀疏資料（每題約 100 個作答）的 MML 估計近乎不可識別，鑑別度跑到 10 左右，答題曲線近乎階梯，任何 21 點的 Gauss-Hermite 都只準到 0.1。求積誤差又回頭把估計值拉偏。和 README_feasibility 裡 GRM 7 點把 a[6] 從 4.3 壓到 3.9 是同一個機制。缺口在檢查：資訊矩陣不正定時求積檢查靜默跳過
狀態：已驗證

### D11 2026-12-21 討論：E14 的三項改進都做（已傳 C2N 2026-12-21）
使用者決定三項都做：求積檢查沒有 SE 時不再靜默跳過、極端斜率警告、jaba_fit 預設開檢查。之後使用者問：套件預設是 empirical Bayes 取向時，鑑別度 a 估到極端值應該怎麼處理

### E15 2026-12-21 實驗：預設檢查的實作與驗證（已傳 C2N 2026-12-21）
問題：三項檢查在 E14 的稀疏資料上會不會提醒，在正常資料上會不會誤報
設定：lumos 0.8.0（本機提交在 6b3192d 之後），jaba.torch 0.5.2（R/latent_slope.R，jaba_fit(checks = TRUE)），diag/quadacc/checks.R
結果：
- 稀疏資料 MML 21 點：三個提醒都出現（資訊矩陣不正定、a[9] = 11.2 斜率過陡、a[4] = 3.05e-06 接近 0），quad_check 紀錄 se = "not positive definite"，目標值變化 -0.0132
- 稀疏資料 MML 7 點：求積檢查移動 0.33 SE，低於 0.5 門檻，沒有求積提醒。斜率提醒有出現
- 稀疏資料 MAP 21 點：沒有提醒，目標值變化 0.0000
- 稠密資料（N 1000，J 10）MML 7 點與 21 點、codegen 案例 t1_2pl 與 t5_mnlfa：沒有提醒。t5_mnlfa 的斜率項 exp(la[item]) 有被找到並計算
- 額外時間：每次擬合多一次評估
- lumos 與 jaba.torch 全套測試通過，兩邊 R CMD check Status OK
判定：成立
狀態：已驗證

### D12 2026-12-21 討論：鑑別度 a 的預設處理（已傳 C2N 2026-12-21）
使用者問：套件以 empirical Bayes 為基本取向時，a 估到極端值該怎麼處理。Claude 列出 A（a 固定先驗，MAP）、B（題目側 EB，log a ~ N(mu, sigma)，mu、sigma 由邊際概似估計，a 用 Laplace 積掉）、C（維持 MML 只提醒）。使用者決定先量 A 和 B，並查文獻與 mirt、TAM 的做法：如果 A 是其他軟體的預設，就用 A 當預設、B 當選項

### L01 2026-12-21 文獻：鑑別度先驗與軟體預設（已傳 C2N 2026-12-21）
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. Psychometrika, 51(2), 177-195. https://doi.org/10.1007/BF02293979（OpenAlex 核對）。試題與受試者母群都用兩階段先驗
- Mislevy, R. J., & Stocking, M. L. (1989). A consumer's guide to LOGIST and BILOG. Applied Psychological Measurement, 13(1), 57-75. https://doi.org/10.1177/014662168901300106（OpenAlex 核對，原文由代理讀過）。a 的 ML 估計有時無限大。BILOG 預設是 floating prior：先驗平均由資料估計
- Harwell, M. R., & Baker, F. B. (1991). The use of prior distributions in marginalized Bayesian item parameter estimation: A didactic. Applied Psychological Measurement, 15(4), 375-389. https://doi.org/10.1177/014662169101500409（OpenAlex 核對）。PC-BILOG 的 log a 先驗預設 mu 0、sigma 0.5，mu 可 FLOAT，sigma 固定。小樣本 FLOAT 可能漂移
- Harwell, M. R., & Janosky, J. E. (1991). An empirical study of the effects of small datasets and varying prior variances on item parameter estimation in BILOG. Applied Psychological Measurement, 15(3), 279-291. https://doi.org/10.1177/014662169101500308（OpenAlex 核對）。15 題、n < 250 時 sigma 0.5 不夠緊
- Gao, F., & Chen, L. (2005). Applied Measurement in Education, 18(4), 351-380. https://doi.org/10.1207/s15324818ame1804_2（OpenAlex 核對，只讀摘要）。3PL 下 Bayes modal 比 MMLE 準
- 軟體：mirt 1.47 與 TAM 4.3-25 本機文件，a 預設不放先驗（mirt 用 PRIOR = (..., a1, lnorm, ...)，TAM 用 gammaslope.prior）。BILOG-MG 現行預設、MULTILOG、PARSCALE、flexMIRT：未核對
支持：D12 的決定依據。A（mu、sigma 都固定）不是任何已核對軟體的預設；BILOG 的預設是 A-float

### E16 2026-12-21 實驗：a 的四種處理方式比較（已傳 C2N 2026-12-21）
問題：MML（無先驗）、A（a ~ lognormal(0, 0.5)，MAP）、B（題目側 EB，Laplace）、A-float（BILOG 式，log a ~ N(mu_a, 0.5)，mu_a 估計，用 la = mu_a + 0.5 z 重新參數化）哪個適合當預設
設定：diag/aprior/（common.R、sim.R、sim_float.R、sim_hi.R、summ.R、summary.txt、summary_hi.txt）。2PL，theta ~ N(0, 1)，21 點求積，b ~ N(0, 1)。C1 N200 J15 每人 8 題，C2 N400 J40 每人 10 題，C3 N1000 J15 全答，log a ~ N(0, 0.3)。H1 到 H3 同樣設計但 log a ~ N(0.5, 0.3)（不含 B）。每條件 50 次。lumos 0.8.0、jaba.torch 0.5.2（lib_pool）
預期：B 在稀疏條件 sigma_a 可能塌到 0；A 在 a 中心不是 1 時有偏誤
結果（a 的平均偏誤 / RMSE / 每次擬合秒數）：
- C1：MML 0.151 / 0.713 / 0.42，A 0.028 / 0.291 / 0.32，A-float 0.045 / 0.298 / 0.49，B -0.005 / 0.287 / 21.4
- C2：MML 0.128 / 0.660 / 1.03，A 0.039 / 0.294 / 0.51，A-float 0.055 / 0.303 / 0.80，B -0.001 / 0.266 / 136.4
- C3：MML 0.006 / 0.120 / 0.90，A 0.004 / 0.116 / 0.93，A-float 0.006 / 0.116 / 1.34，B 0.003 / 0.117 / 111.6
- MML 出現 a > 5 的比例：C1 0.10、C2 0.12、C3 0；a < 0.05：C1 0.10、C2 0.38。其他方法都是 0
- B 的 sigma_a 估計（樣本真值）：C1 0.128（0.295），C2 0.207（0.291），C3 0.264（0.289）。塌到 0（< 0.02）的比例 C1 0.44、C2 0.14、C3 0。E14 那份資料上 Laplace 邊際概似對 sigma_a 單調下降（0.001 時 -941.41，0.5 時 -944.14）
- H1：MML 0.141 / 0.683，A -0.237 / 0.450，A-float 0.026 / 0.415。H2：MML 0.175 / 0.746，A -0.237 / 0.447，A-float 0.057 / 0.419。H3：MML 0.029 / 0.152，A -0.026 / 0.146，A-float 0.024 / 0.148
- MML 的預設檢查有提醒的比例：C1 0.16、C2 0.50、C3 0。A、A-float、B 沒有提醒。所有擬合都成功
判定：A-float 最適合當預設。a 中心對準 1 時和 A 一樣好；中心偏高時 A 偏誤 -0.24，A-float 0.03 到 0.06。B 的 RMSE 只比 A 好 0.01 到 0.03，但慢 70 到 270 倍，稀疏時 sigma_a 常塌到 0，只適合當選項。資料完整時四種方法幾乎相同
狀態：已驗證

### D13 2026-12-21 討論：預設 MAP、BA prior、MAP 不含 Jacobian（已傳 C2N 2026-12-21）
- 使用者更正：jaba.torch 的預設應該是 map 不是 mml，因為定位是貝氏近似（ba）並主推 EB。Claude 原本建議 mml 保持純 MML、另加 slope_prior 參數
- 使用者接受 "float" 當鑑別度的預設
- 使用者問 PC prior。Claude 回答：PC prior（Simpson et al., 2017）基準是 sigma = 0（1PL），適合完整貝氏；取眾數時密度在 0 最大，會加重塌陷。眾數估計的對應工具是 boundary-avoiding prior（Chung et al., 2013）
- 使用者決定：BA prior 是 MAP/EB 下的預設工具
- 使用者問 Stan、PyMC、JAGS 怎麼做。查證：Stan wiki 對 modal estimation 建議 Gamma(2, 0)、Beta(2, 2)、Wishart；CmdStan optimize 的 jacobian 預設 false；PyMC find_MAP 用 model.logp(jacobian=False)。jaba.torch 的 MAP 原本含 Jacobian，和兩者不同
- 使用者同意 MAP 改成不含 Jacobian，要求通盤考量。Claude 列出影響：jaba_draws 需要 Jacobian（必須分開）、MAP 的 SE 變成懲罰概似的 SE、邊界問題轉到使用者先驗（所以 BA 預設是必要的）、現有 MAP 數字會變
- 使用者問能否用 SQUAREM 處理邊界附近變慢。Claude 回答不適用：SQUAREM 加速固定點迭代（EM），外層是 L-BFGS；邊界眾數在 log 尺度的 -Inf，沒有點可收斂。改用 BA prior、邊界偵測，有界最佳化留作選項

### D14 2026-12-21 實作：jaba.torch 0.6.0（本機提交 2bf0fd8，未推送）（已傳 C2N 2026-12-21）
jaba_fit(method = "map"（預設）, jacobian = FALSE, boundary = TRUE, slope_prior = "float")。產生器 gen_model(outer = ) 接受調整（含不含 Jacobian、額外 log 密度項、不算哪些變數的先驗），可以是 kinds → 設定的函數。jaba_draws 一律含 Jacobian、不加 MAP 專用調整，拿到不含 Jacobian 的 MAP 會重新擬合並提示。邊界偵測：被積掉的尺度參數小於 1e-3、其他正值參數小於 1e-8 時警告。全套測試與 R CMD check OK（中途一個 NOTE：jaba.ir:::dsl_dists 改成 ::）
- 試跑發現：float 先驗在不含 Jacobian 時若用 lognormal 在 a 尺度的密度（含 -log a），中心跟著 log a 平均走，-log a 沒有回拉，a 平均從約 0.8 掉到 0.6。改成先驗定義在 log a 上，結果和 E16 的 A-float 逐位相同（0.71 1.04 0.67 ...）
- half_normal(1) 的階層尺度：boundary = TRUE 時 s_a = 0.205，FALSE 時 5.5e-5 並發出警告

### E17 2026-12-21 實驗：B 加 BA 或 PC prior（含 Jacobian 版）（已傳 C2N 2026-12-21）
問題：題目側 EB（B）加 boundary-avoiding gamma(2, 1e-4) 或 PC exponential(4.605) 能否消除 sigma_a 塌陷
設定：diag/aprior/sim_ba.R，E16 的同一批資料（C1、C2 各 50 次，C3 前 20 次），method = "map"，jaba.torch 0.5.2（MAP 含 Jacobian）
結果（a 偏誤 / RMSE / s_a 平均（樣本真值）/ 塌陷比例 / 秒）：
- C1：B -0.005 / 0.287 / 0.128（0.295）/ 0.44 / 21.4；B_ba -0.007 / 0.272 / 0.327 / 0 / 15.8；B_pc -0.018 / 0.278 / 0.185 / 0 / 17.0
- C2：B -0.001 / 0.266 / 0.207（0.291）/ 0.14 / 136.4；B_ba -0.005 / 0.258 / 0.292 / 0 / 124.5；B_pc -0.011 / 0.262 / 0.224 / 0 / 130.3
- C3：B 0.003 / 0.119 / 0.249（0.272）/ 0 / 116.3；B_ba 0.002 / 0.117 / 0.277 / 0 / 122.0；B_pc 0.001 / 0.118 / 0.247 / 0 / 117.4
- 對照：A-float RMSE C1 0.298、C2 0.303、C3 0.119，每次 0.5 到 1.3 秒
判定：BA 消除塌陷，sigma_a 接近真值（C1 略高，符合 Stan wiki「Gamma(2,0) biases the estimate upward」），a 的 RMSE 在五種方法中最小。PC 在含 Jacobian 的 MAP 下也不塌陷（Jacobian 多乘一個 sigma），但 sigma_a 偏低。B 類方法仍比 A-float 慢 30 到 150 倍
狀態：已驗證。不含 Jacobian 的 B_ba 正在重跑

### E18 2026-12-21 實驗：B 加 BA prior（不含 Jacobian 版，B_ba0）（已傳 C2N 2026-12-21）
問題：MAP 改成不含 Jacobian（jaba.torch 0.6.0）之後，gamma(2, 1e-4) 的 BA prior 是否仍能防止 sigma_a 塌陷
設定：diag/aprior/sim_ba2.R，E16 的同一批資料（C1、C2 各 50 次，C3 前 20 次），lib_dev 的 jaba.torch 0.6.0
結果（a 偏誤 / RMSE / s_a 平均 / 塌陷比例 / 秒）：
- C1：B_ba0 -0.012 / 0.271 / 0.260 / 0 / 16.5（E17 的 B_ba：-0.007 / 0.272 / 0.327 / 0 / 15.8）
- C2：B_ba0 -0.008 / 0.259 / 0.261 / 0 / 151.9（B_ba：-0.005 / 0.258 / 0.292 / 0 / 124.5）
- C3：B_ba0 0.002 / 0.118 / 0.262 / 0 / 136.0
判定：成立。不含 Jacobian 時 BA 仍完全消除塌陷，a 的 RMSE 和含 Jacobian 版相同。s_a 比含 Jacobian 版低，C1 更接近樣本真值 0.295，C2 略低於 0.291
狀態：已驗證

### E19 2026-12-21 實驗：逐列 Hessian 盤點（golden 145 個 jaba_dsl 案例）（已傳 C2N 2026-12-21）
問題：jaba.torch 有哪些地方可以用逐列 Hessian（Louis 恆等式那條批次路徑）卻沒用上，因此拖慢
設定：diag/rows_audit/。audit_one.R（LUMOS_UM_ROWS_INFO=1，se = TRUE，threads = 1，jaba.ir.strict = FALSE）跑 145 案；audit_d0.R 對 d = 0 的 R 引擎補量 ψ 層各步耗時（gh、laplace eval 有無梯度、H 的非零比例）。lib_dev（jaba.torch 0.6.0、lumos dev/2026-12-21）
結果：
- 144 案成功，1 案（起始值不是有限值）失敗。C++ 引擎 32 案，d = 0 的 R 引擎 112 案（其中 87 案有 ψ）
- C++ 無 ψ 23 案：18 案 p 的逐列 Hessian 在用，hess_fixed 比一般 hess 快約 4 到 7 倍（例：g324 1.254 對 0.278 秒）。4 案被拒：g332（categorical）、g336、g342、g343（partial_credit），原因 "differs from the Hessian taken element by element"，相對誤差 0.068 到 0.499，hess_fixed 和 hess 一樣慢。1 案（g328，enumerate 混合）多組節點，依設計不用
- 拒絕原因的推測（讀碼）：rows_hess 的 E 項用 grad(g[b].sum(), wide) 取每個元素的 Hessian 列和，再全部記到該元素自己的欄。一個儲存格同時讀多個元素（多類別的 a[item, ]、delta[item, ]，softmax 讓它們互相耦合）時，元素之間的交叉項被記錯位置。未驗證
- C++ 有 ψ 9 案：ψ 的逐列全部在用且準確
- golden 裡沒有 ψ 經非線性函數進入的案例（E16 B 模式的 exp(la[item]) 會被拒，"not linear in psi"，fgh 309 毫秒對線性版 20 毫秒）。golden 沒有涵蓋到這個情形
- d = 0 R 引擎、87 個 ψ 案（q 中位數 50，最大 903）：
  - ψ 的 Hessian（gh，lumos C++ 的 lumos_hessian 走 tape）不是瓶頸，中位數是一次 f+g 的 2 倍
  - 外層梯度 laplace_grad 占一次 Laplace f+g 的 86%（中位數），最大 0.62 秒。它在 R 端用 lumos_hessian 帶著計算圖對 ψ 求完整 Hessian 再取三階導數
  - H 的非零比例中位數 2%，69 / 87 案是純對角。稀疏結構完全沒有利用
  - SE（ψ 層前向差分，每個外層元素一次 Laplace f+g）占擬合時間中位數 64%，最大案例 g334（q = 903）擬合 50.8 秒、含 SE 194.8 秒
判定：可用逐列或稀疏結構卻沒用上的地方有四處，依影響排序：(1) d = 0 的 laplace_grad（87 案，每次求值 86%）；(2) ψ 層 SE 的前向差分（成本乘上外層維度，靠 (1) 一起變快）；(3) 多類別模式的 p 逐列被拒（4 案，hess 慢 4 到 7 倍）；(4) ψ 非線性（golden 無，但 B 型 EB 會碰到）
狀態：數字已驗證。(3) 的原因是讀碼推測，未驗證

### D15 2026-12-21 討論：修正順序與 MADL 原則（已傳 C2N 2026-12-21）
- Claude 原本說 B 方法靠第 1、4 點變快。更正：第 1 點只改 d = 0 的 R 引擎，B 的 θ 是 quadrature（d = 1）走 C++ 引擎，幫不到 B。B 的瓶頸是第 4 點（exp(la[item]) 讓逐列被拒）和 SE 前向差分
- 使用者提醒：數學不能超過 MADL，要用軟硬體工程解決數學問題。四項修正都歸為精確改寫（AD、平行、批次，算的是同一個量），各附新舊相同的等價測試
- 使用者同意順序改成 4 → SE 平行化 → 3（第 1 點已做一半，先收尾）

### E20 2026-12-21 實驗：修正 1（著色 Hessian）與修正 4（ψ 非線性的逐列）（已傳 C2N 2026-12-21）
問題：兩項精確改寫是否和舊算法結果相同，快多少
設定：lumos 0.8.1（本機提交 5fcb2bf，未推送），lib_fix4。修正 1 的 A/B：diag/fix1/（ab.R、run_ab.sh），同一程式庫用 LUMOS_NO_COLOUR 開關，87 個 golden d = 0 ψ 案例，擬合含 SE。修正 4：diag/aprior/fix4_check.R、fix4_se.R、rerun_fix.R
結果：
- 修正 1 第一版有錯：10 案目標值不同。兩個原因。(a) 稀疏型樣只取起始點，ψ 全 0 時有恰好為 0 的元素，改取目前點與固定擾動點的聯集並在兩點比對。(b) 種子矩陣 S 用 torch_tensor() 直接建立，R 回收暫存物件後值變成 0，結果每次不同。改用既有的 um_t()（內含 clone）。檔案第 20 行早有同一問題的註記
- 修正 1 改好後：87 案目標值相差最大 1.5e-14（相對），SE 最大 2e-7。總時間 890 → 593 秒，原本超過 5 秒的 20 案中位數快 1.64 倍。30 個隨機點的梯度相對差 2.4e-16。g330 每欄都稠密，自動用舊算法
- 修正 4：B 模式（C2 資料，ψ 40 維）逐列在用，對節點固定的逐元素 Hessian 準到 2.98e-11。和節點移動的一般 Hessian 相對差 1.8e-6（線性模式也有同類差，3e-8），fgh 0.061 → 0.004 秒，outer 0.565 → 0.025 秒
- B 加 SE 的完整擬合：舊 50.8 秒（6 執行緒）、新 4.2 秒；1 執行緒新 6.9 秒。目標值相同到 1.8e-9，SE 相對差 3.7e-9
- E16 資料重跑 B_ba0（各條件前 10 次，threads = 1，一次一個）。耗時中位數（新 / 舊 / A-float）：C1 2.3 / 17.1 / 0.56 秒，C2 7.3 / 139.7 / 0.80 秒，C3 10.5 / 138.8 / 1.19 秒。舊比新 7 到 19 倍，B_ba0 現在是 A-float 的 4.5 到 9.4 倍（原本 30 到 170 倍）。a 與 s_a 和 E18 相差最大 5e-6（最佳化停止點的差）
- lumos 全套測試 769 通過、0 失敗、1 略過（無 CUDA）；新增 test-rows-sparse.R（7 個期望，確認著色路徑真的有用上）
判定：成立。兩項都是精確改寫
狀態：已驗證

### D16 2026-12-21 討論：先做第 3 點，再做 SE 平行化（已傳 C2N 2026-12-21）
Claude 建議 SE 平行化往後排：修正 4 之後 B 的 SE 約占擬合時間一半，平行最多再快 2 倍，而預設 6 執行緒已在每次求值內平行。使用者決定先做第 3 點，再照順序做 SE 平行化

### E21 2026-12-21 實驗：修正 3（多類別模式 p 的逐列 Hessian）（已傳 C2N 2026-12-21）
問題：categorical、partial_credit 的逐列 Hessian 被拒（相對誤差 0.07 到 0.5），原因與修法
設定：lumos 0.8.1（本機提交 ebe971c，未推送），lib_fix4。diag/rows_audit/（hbench.R、audit_fix3.R、audit_old3.R、run_cmp3.sh），golden 32 個 C++ 案例新舊各跑一次
結果：
- 原因確認（E19 的推測成立）：一個單位與節點的儲存格裡有多個元素（[n, Q, J, K]），softmax 讓同格元素的二階導數互相耦合，舊程式把交叉項都記到元素自己的那一對
- 修法：每個儲存格位置各一次反向傳播，把交叉項記到正確的一對。另用一次固定偽隨機權重的反向傳播判斷同格元素是否真的耦合，不耦合（每題一個 bernoulli，[n, Q, J]）就維持一次傳播。第一版沒有這個判斷，2PL 類的 hess_fixed 從 0.154 變 0.750 秒，加判斷後回到 0.156
- 4 個多類別案例逐列都在用，和逐元素的固定節點 Hessian 在整塊上相差 1e-11 到 1e-12（臨時診斷 LUMOS_UM_ROWS_FULLCHECK）。hess_fixed：g343 0.092 → 0.040，g336 0.870 → 0.578，g342 0.140 → 0.099，g332 0.119 → 0.129 秒
- 32 案新舊比較：28 案目標值與 SE 逐位相同；4 個多類別案估計值相同，SE 改由固定節點 Hessian 算，相對差最多 1e-3（和其他 MML 案例同一設計）。擬合時間只快 1.1 到 1.2 倍，因為這個 Hessian 每次擬合只在 SE 用一次
- 原先預估的 4 到 7 倍沒有出現：每個儲存格位置（題數乘類別數）都要一次傳播。把不耦合的位置併成一次（著色）可降到類別數次，但效益只在 SE 那一次，沒有做
- lumos 全套測試 779 通過、0 失敗、1 略過；新增多類別 softmax 的測試（逐列路徑確實有用上）
判定：成立。修正後多類別模式和其他模式一致，速度增益小
狀態：已驗證

### E22 2026-12-21 實驗：ψ 層 SE 平行化（不採用）（已傳 C2N 2026-12-21）
問題：ψ 層 SE 的前向差分點彼此獨立，分給多個執行緒能快多少
設定：在 C++ ψ 層加 eval_batch（每個執行緒一個 lumos_unit_marginal_clone，lumos_unit_marginal_batch 一輪算 T 點），um_psi_se 有 eval_batch 時一起算。6 執行緒，同一擬合逐點對批次（臨時開關 LUMOS_NO_SE_BATCH）。diag/aprior/se_cond.R、se_prof.R，diag/rows_audit/se_golden.R
結果：
- SE 和逐點算相同，相對差最大 9e-12
- B 模式（log a 題目側 EB）SE 部分逐點 / 批次：N 100 J 40 是 1.84 / 1.26 秒（1.46 倍），N 400 J 40 是 2.23 / 1.56（1.43），N 2000 J 40 是 4.81 / 4.20（1.15），N 200 J 100 是 6.00 / 4.25（1.41），N 400 J 15 是 0.79 / 0.69（1.15）。N 50 擬合本身失敗
- golden C++ ψ 案例（8 案跑完，g241 中途失敗）：0.50 到 1.15 倍，小案例反而變慢（g039 0.091 → 0.182 秒）
- 原因：每次求值已經在 6 個執行緒內平行，單次求值 6 執行緒比 1 執行緒快 4 到 5 倍。換成點與點之間平行只多一點
判定：不成立。最好 1.46 倍，未達使用者「約 1.5 倍以內選簡單做法」的門檻，小案例變慢。依使用者指示拿掉（未提交的改動已還原，lib_fix4 重裝）
狀態：已驗證

### E23 2026-12-21 實驗：修正 1、3、4 後的全面重量（golden 145 案）（已傳 C2N 2026-12-21）
問題：lumos 0.8.1 對 0.8.0，整體快多少，結果有沒有變
設定：diag/rows_audit/（audit_v2.R、run_v2.sh、run_base.sh），擬合含 SE、threads = 1。新版 lib_fix4（0.8.1），基準 lib_base（從 git 6ee0b71 取出的 0.8.0）
結果：
- 第一次比對的舊版用 lib_dev，但 lib_dev 裡是有錯的第一版修正 1（S 變 0），R 引擎 11 案看起來不同。改用 lib_base 重跑 112 個 R 引擎案當基準。lib_dev 之後已重裝正確的 0.8.1
- 144 案新舊都成功（1 案起始值不是有限值，新舊相同），都有 SE
- 目標值：144 案全部相同（相對差 < 1e-8）。SE：只有多類別的 g332、g336、g342 不同（相對 3e-4 到 1e-3，修正 3 後改用固定節點 Hessian，見 E21），其餘相對差 < 1e-5
- 總時間 948 → 624 秒（1.52 倍）。R 引擎 888 → 564 秒，C++ 引擎 60.3 → 59.9 秒。原本超過 5 秒的 26 案中位數快 1.60 倍，最大 g008 95.6 → 41.3 秒；g330（H 每欄都稠密）不變
- golden 裡沒有 ψ 經非線性函數進入的案例，修正 4 的效益（B 模式 12 到 19 倍）不在這次總數內
判定：成立。結果不變，golden 整體快 1.5 倍
狀態：已驗證

### E24 2026-12-21 實驗：golden 舊語法清理（分支 dev/golden-syntax）（已傳 C2N 2026-12-21）
問題：golden 的 145 個 jaba_dsl 案例在 jaba.ir strict = TRUE 下全部報錯，能否機械轉換而不改模式
設定：工作副本 work20261220/repos/jaba-golden，分支 dev/golden-syntax（本機提交 d96607a，未推送）。diag/golden_syntax/scan.R、convert.R（也放進分支 golden/tools/syntax_2026-12-21/）。原檔 repos/jaba-golden 沒動
結果：
- 掃描 436 案：145 案是 jaba_dsl，strict 全部失敗（143 案缺 observed = TRUE，2 案用 inv_logit()）；其餘 291 案不是 jaba_dsl，不受影響
- 轉換：觀測敘述補 observed = TRUE、inv_logit() → plogis()、censor(dist, upper =) 的 observed 加在裡面的分布（R 剖析時 |> 已攤平，新舊是同一個呼叫）
- 驗收：舊稿 strict = FALSE 與新稿 strict = TRUE 的 dsl_translate() 結果（去掉 data）完全相同。141 案通過並寫入
- 剩 4 案（g318、g323、g335、g341）：strict 要求有序切點加 |> ordered()，會改參數化，不能用翻譯相同驗收。等使用者決定
判定：141 案成立
狀態：已驗證

### E25 2026-12-21 實驗：golden 有序切點 4 案（使用者選 a）（已傳 C2N 2026-12-21）
問題：g318、g323、g335、g341 的切點加 |> ordered() 後，參考值還能不能用
設定：diag/golden_syntax/ordered4.R（jaba.torch MML，新舊寫法）、refreeze.R（已安裝的 RTMB jaba 0.9.2，照 run_golden.R 的 probe）
結果：
- jaba.torch MML 最大值新舊相同，也等於 RTMB 的 ML 參考 nll：g318 81.565413、g335 1499.031885、g341 1608.869629
- RTMB jaba 重播舊寫法，重現 ref_fork_b338c92 的 fn_start、fn_moved（相對差 ≤ 3e-15）。新寫法的值和舊寫法逐位元相同
- 原因：RTMB jaba 本來就把 ordered_logistic/ordered_probit 的切點寫成第一個切點加正的間距（jaba:::ordered_cut_lines），凍結值本來就是遞增參數化。不用重新凍結
- g323：切點矩陣裡固定一格（b[1, 3] = 30），jaba.ir 不允許 ordered() 裡面再 fix()，留在舊語法（strict = FALSE）。jaba.torch 舊寫法在起始值也不是有限值
- 分支 dev/golden-syntax 本機提交 82c6754。145 案中 144 案 strict 通過
判定：3 案成立，g323 保留舊語法
狀態：已驗證

### E26 2026-12-22 實驗：B + BA 能否當預設（修正 1、3、4 之後重量）（已傳 C2N 2026-12-22）
問題：B_ba0（題目側 EB，MAP 加 gamma(2, 1e-4)）在 lumos 0.8.2 下和 A-float、B 比，準確度與時間如何；BA 是否讓擬合變慢
設定：diag/aprior/eval_default.R、run_def.sh，結果 res_def/、res_def_summary.rds。C1–C3（log a ~ N(0, 0.3)）、H1–H3（N(0.5, 0.3)），各 50 次，同 E16 的資料產生方式與種子。5 個行程平行、threads = 1，三個方法在同一個行程輪流跑（負載相同）。擬合含 SE。lumos 0.8.2 起 fit$counts 記評估次數
結果（a 的偏誤 / RMSE / 時間中位數秒 / 評估次數中位數 / s_a 塌陷比例）：
- C1：A-float 0.045 / 0.298 / 0.50 / 35.5，B -0.005 / 0.287 / 3.11 / 24.5 / 0.44，B_ba0 -0.012 / 0.271 / 2.69 / 17.5 / 0
- C2：A-float 0.055 / 0.303 / 0.88 / 46，B -0.001 / 0.266 / 9.83 / 25.5 / 0.14，B_ba0 -0.008 / 0.259 / 9.62 / 23 / 0
- C3：A-float 0.006 / 0.116 / 1.45 / 44，B 0.003 / 0.117 / 17.6 / 20 / 0，B_ba0 0.002 / 0.116 / 17.6 / 20 / 0
- H1：A-float 0.026 / 0.415 / 0.69 / 39，B -0.041 / 0.422 / 3.90 / 24 / 0.20，B_ba0 -0.050 / 0.399 / 3.46 / 19.5 / 0
- H2：A-float 0.057 / 0.419 / 1.01 / 51，B -0.016 / 0.410 / 10.99 / 32 / 0.10，B_ba0 -0.030 / 0.398 / 10.72 / 29 / 0
- H3：A-float 0.024 / 0.148 / 1.58 / 45.5，B 0.017 / 0.148 / 17.48 / 22 / 0，B_ba0 0.016 / 0.147 / 17.31 / 21 / 0
- 300 組全部成功，沒有不收斂，三個方法都沒有 a > 5 或 < 0.05
- BA 不會變慢：B_ba0 / B 時間比 0.86 到 1.00，評估次數一樣或較少（C1 17.5 對 24.5）。E18 的疑問解決
- B_ba0 / A-float 時間比 5.0 到 12.2 倍
判定：B_ba0 在稀疏條件（C1、C2、H1、H2）RMSE 比 A-float 低 4% 到 15%，資料多時（C3、H3）相同；偏誤 A-float 偏正 0.02 到 0.06，B_ba0 偏負 0.01 到 0.05。代價是 5 到 12 倍時間（每次 3 到 18 秒）。Claude 建議：預設維持 A-float（快、是 BILOG 的慣例、增益不到「約 1.5 倍」的門檻），B + BA 當文件裡的選項。等使用者決定
狀態：已驗證

### E27 2026-12-22 實驗：相關矩陣的 boundary-avoiding prior（待辦第 3 項）（已傳 C2N 2026-12-22）
問題：MAP 不含 Jacobian 時，lkj_corr(1) 這種在 |r| = 1 密度不是 0 的先驗，會不會讓相關落在 ±1；加 Chung et al. (2015, JEBS, doi 10.3102/1076998615570945，OpenAlex 核對) 的 Wishart(d + 2, 尺度 → ∞) 能否避開
設定：jaba.torch 0.6.1（本機提交 d1b7ee1）。R/map_priors.R 新增 jaba_hier_corr()：被積掉的 multi_normal() 的 corr =（或 cov = 配 lkj_corr(eta <= 1)、wishart(nu <= d + 1)）加 0.5 log det R；sd 向量照尺度參數加 log sd。兩項合起來是 0.5 log det Sigma，即 Wishart(d + 2, ∞) 的眾數版（d = 1 時就是 gamma(2, 0)）。模擬 diag/corr_ba/sim.R：隨機截距加斜率常態模式，每組 5 筆，sd (1, 0.3)，真值 r = 0.8，G = 10、20、50 組，各 50 次，threads = 1
結果（不加 / 加）：
- |r| > 0.99 的比例：G10 0.447 / 0，G20 0.292 / 0，G50 0.204 / 0
- 擬合失敗（外層停在目標無法求值的點）：6 次 / 0 次
- r 的偏誤：G10 0.012 / -0.158，G20 0.022 / -0.085，G50 0.041 / -0.028。RMSE：0.260 / 0.319，0.207 / 0.206，0.148 / 0.123。中位數：0.975 / 0.762，0.869 / 0.775，0.841 / 0.791
- 時間中位數：3.38 / 1.95 秒，2.69 / 2.27，1.48 / 1.27；評估次數 48 / 30，34.5 / 29，35 / 31
- 斜率 sd 塌到 < 0.01：G10 不加時 4.3%，加了 0
- golden g334（3 因素 CFA，lkj_corr(1)）：BA 項有用到，相關都在 0.28 到 0.47，只往 0 移約 0.005
- 測試：lkj_corr(1) 加 0.5 log det R 和 lkj_corr(1.5) 不加得到同一個眾數（1e-5）；lkj_corr(2) 不加。jaba.torch 全套 224 過、0 失敗
判定：成立。沒有邊界解、沒有失敗、比較快；代價是往 0 縮，組數 10 時偏誤 -0.16。和尺度參數的 BA 同一個原則，預設開（boundary = TRUE）
狀態：已驗證

### E29 2026-12-22 實驗：lumos_fit(optimizer = "nlminb")（待辦第 4 項）（已傳 C2N 2026-12-22）
問題：把 E06 的 nlminb 做成選項後，透過 jaba_fit() 直接帶引數，終點與時間是否和 E06 一致
設定：lumos 0.8.2 工作副本（um_run_optim()：L-BFGS-B 或 nlminb，都收模式的界；結果保留 counts）。diag/lbfgsb/opt_check.R，MML，threads = 2
結果（秒、評估次數，L-BFGS-B / nlminb）：2PL 0.21、16 / 0.28、29；GRM 0.71、45 / 1.11、81；MNLFA 0.36、30 / 0.51、52；DSEM 2.73、82 / 1.96、51；旗艦型 c 6.76、79 / 5.32、64。五個模式目標值相同（差 ≤ 1e-6），都 conv 0
- 有界最佳化：lumos 早就有公開的 lumos_outer_optimize()（有界 BFGS，可接 nlminb），lumos_fit() 本來也收模式的 lower、upper；不另加功能
- lumos 全套 788 過、0 失敗、1 略過（CUDA）；新增測試：R 與 C++ 引擎兩種最佳化器的目標值相同並等於封閉解
判定：成立，和 E06 一致。預設維持 L-BFGS-B
狀態：已驗證

### E28 2026-12-22 實驗：LEAD 在大 N 停在錯的點，原因與修法（待辦第 5 項，接 E10）（已傳 C2N 2026-12-22）
問題：E10 的 2PL N = 20000，method = "elbo" 時一題的 a 壓到 0、optim 卻回報收斂，原因是什麼
設定：diag/lead_opt/diag_e10.R（停下時的訊息與梯度）、e28_check.R、run_e28.sh（2PL 與 GRM，N 1000、5000、20000，新舊 lumos 各跑，threads = 2）。lumos 0.8.2（本機提交 2850cdc）
結果：
- 原本停下的訊息是 REL_REDUCTION_OF_F <= FACTR*EPSMCH，值 121985.016，評估 142 次，題目參數梯度最大 0.0089，embedding 梯度中位數 1.8e-4
- 原因：參數尺度不均。外層題目參數的梯度與曲率約和 N 成正比，每個單位的 embedding 是 O(1)，L-BFGS-B 在這種尺度下走進 a 接近 0 的平坦區後，因每步下降量太小而停止
- 修法：外層參數的 parscale 設 1 / sqrt(N)（曲率的 -1/2 次方，對角前置條件），embedding 維持 1。只改最佳化器的尺度，目標函數不變
- 2PL N 20000：值 121554.561（舊 121985.016），評估 50 次（舊 142），a[4] 0.561（真值 0.560，MML 0.560）
- GRM N 20000：舊版同樣失敗（值 243838.301，a[4] = 0，評估 311 次，50.4 秒）；新版 243191.635，a[4] 0.560，59 次，22.7 秒
- 舊版能收斂的 4 組（2PL、GRM 的 N 1000、5000）：新舊目標值相同到小數 3 位、a 相同到 0.001，評估次數 47 對 94、47 對 111、58 對 139、52 對 214
- ELBO 和 MML 的 a 都很接近（差 ≤ 0.04）；ELBO 的值比 MML 的負對數概似大 1 到 30（ELBO 是下界）
- lumos 全套 788 過、0 失敗、1 略過
判定：成立。E10 的問題是最佳化器的尺度，不是 ELBO 本身。修正後大 N 收斂到對的點，所有 N 都快 1.3 到 4 倍
狀態：已驗證

### L02 2026-12-22 文獻：MAP 估計下的 score-based 檢定（已傳 C2N 2026-12-22）
- Debelak, R., Pawel, S., Strobl, C., & Merkle, E. C. (2022). Score-based measurement invariance checks for Bayesian maximum-a-posteriori estimates in item response theory. British Journal of Mathematical and Statistical Psychology. doi 10.1111/bmsp.12275。OpenAlex 核對；Wiley 頁面擋自動擷取（403），內容由 Wiley Scholar Gateway 全文段落讀取
- 要點：MAP 時每人 score 的加總等於負的 log prior 梯度（式 2），累積過程不是 Brownian bridge；把每人 score 減掉平均（置中），再用置中後 score 的共變數去相關（pooled variance），就能直接用 strucchange。這個做法偏保守，小樣本也能用；另一個模擬式做法要大樣本。檢定力與型一錯誤率會隨先驗而變。模擬用 2PL、3PL，MML 對 MAP
- 支持 E30 的做法。使用者提出這篇（2026-12-22），並指出 birt、birtRcpp、tppcm 已有 sbt 可參考（birt/R/scores.R 的說明已引用這篇，birt 自己只接受 ML 擬合）
- Chung, Y., Gelman, A., Rabe-Hesketh, S., Liu, J., & Dorie, V. (2015). Weakly informative prior for point estimation of covariance matrices in hierarchical models. JEBS. doi 10.3102/1076998615570945。OpenAlex 核對。E27 的依據

### E30 2026-12-22 實驗：jaba.torch 擬合的 score-based DIF 檢定與 DIF 樹原型（待辦第 6 項）（已傳 C2N 2026-12-22）
問題：能否從 SEAD 擬合拿到每人的 score，用 MAP（置中）做 score-based 檢定，接上 partykit::mob()
設定：diag/sbt/。estfun_proto.R：在估計值解出每人眾數與曲率（Newton，lumos_unit_hessian），適應性 GH 節點固定在那裡（同 birt），每人邊際對數概似對未受限參數用 lumos_jacfwd 一次求 Jacobian。sim_sbt.R：2PL，J 10，N 200、500，題 1 沿連續 z（z > 0 時 b 加 0.6）、題 2 沿 3 類 grp（C 類加 0.6），各 200 次；整體檢定 DM（連續）、LMuo（類別），strucchange::gefp(sandwich = FALSE)。tree_proto.R：mob() 的節點擬合用 jaba_fit()，MAP 時 score 置中，連續分割變數切 10 個分位數組（同 birt::dif_tree）
結果：
- score 準確度（N 300，15 點）：對 101 點非適應 GH 的逐人邊際對數概似中央差分，最大差 3.6e-9（score 最大 1.5）；逐人對數概似差 1.9e-10；算一次 0.11 秒。MML 時 score 欄加總最大 1.2e-4（最佳化容差）
- 拒絕率（α = 0.05，DM / LM）：
  - 無 DIF，N 200：MML 0.025 / 0.025，MAP 置中 0.020 / 0.025，MAP 不置中 0.040 / 0.040
  - 無 DIF，N 500：MML 0.065 / 0.025，MAP 置中 0.065 / 0.025，MAP 不置中 0.070 / 0.025
  - DIF 0.6，N 200：MML 0.060 / 0.050，MAP 置中 0.050 / 0.050，MAP 不置中 0.105 / 0.080
  - DIF 0.6，N 500：MML 0.320 / 0.165，MAP 置中 0.320 / 0.160，MAP 不置中 0.330 / 0.190
  - MAP 的 score 加總約 2.2（MML 6e-4 以下）
- DIF 樹（N 1000，題 1、3 在 age > 40 時 b 變 +1、-0.8，另有 sex、noise 兩個無關變數）：
  - 不分箱：500 秒，切在 age 39.3 後又在 31.2 多切一刀
  - 分 10 箱：5.2 秒，只切一刀 age ≤ (35.4, 39.2]。根節點檢定 age p = 0.0285（MAP）/ 0.0279（MML），sex 0.92，noise 0.54
  - 同資料不加 DIF：不分裂
判定：成立。MAP 置中的 score 檢定和 MML 幾乎相同，符合 Debelak et al. (2022)。只適用給定參數後單位彼此獨立的模式（無 ψ 層）。整體檢定對單題 DIF 的檢定力偏低（N 500 只有 0.16 到 0.32），逐題檢定（birt 的 by_item）還沒做
狀態：已驗證（原型，不在套件裡）

### D17 2026-12-22 討論：a 的預設維持 A-float；第 6 項做進套件；ipcr（已傳 C2N 2026-12-22）
使用者決定：a 的預設維持 A-float（Claude 在 E26 的建議），B + BA 當選項。使用者問 A-float 的利弊與理論依據（依據見 L01：Mislevy 1986 兩階段先驗、BILOG 的 floating prior）。第 6 項（score-based 檢定、DIF 樹）做進 jaba.torch，並把 ipcr 也加入 golden。同意推送 lumos 2850cdc、jaba.torch addf3a3，同意把 E26 到 E30、L02 傳 C2N

### E31 2026-12-22 實驗：score 檢定、IPCR、DIF 樹做進 jaba.torch 0.7.0，ipcr 進 golden（D17）
問題：把 E30 的原型做成公開函數，並用 golden 的 RTMB jaba 參考值驗證
設定：jaba.torch 0.7.0（本機提交 b2e99c7）：jaba_casewise()、jaba_score_test()、jaba_ipcr()、jaba_dif_tree()。jaba-golden 分支 dev/golden-casewise（bc1f504、e8a22fd）：golden/ref_casewise/，用 golden 快照的 RTMB jaba 0.7.0（jaba_5028497，裝在 lib_gold70；0.9.2 已不收 BUGS 語法，照 run_golden.R 用 jaba:::jaba_build_code）凍結 g217、g218、g221、g222、g224 的逐人對數概似、score、IPC、EAP、IPCR 與 score 檢定
結果：
- g217（2PL，21 點）：參數差 2.2e-5，逐人對數概似 1.7e-5，score 1.4e-5，EAP 1.8e-5，對 mirt estfun 2.2e-5。差異來自兩邊最佳化的停止點
- g218（DIF 在 d[1]）：IPCR 估計差 1.6e-6、SE 5.2e-7；整體 LMuo 統計量 51.568 兩邊相同；逐題第 1 題 p_holm 3.2e-9，其餘 > 0.39
- 逐題檢定的定義：第一次凍結只用該題的子矩陣去相關（第 1 題 44.60），jaba.torch 用全部參數去相關再取欄（42.32，同 strucchange 的 parm 與 birt）。改凍結腳本照後者，重凍後兩邊相同
- g221（Rasch 加 sigma）：RTMB 的 sigma 在自然尺度、jaba.torch 在 log 尺度。score 換算（除以 sigma）後差 1.6e-6，b 的 IPC 差 5.2e-6。DM 統計量 0.8458 對 0.8508：gefp 用對稱平方根去相關，對參數尺度不是不變的
- g224（隨機截距）：jaba.torch 的 laplace() 是 ψ 層，單位不獨立，casewise 拒收；改用 quadrature(points = 3) 後，對數概似差 5.9e-7、score 8.2e-7、IPC 2.4e-6
- DIF 樹：連續變數切 10 組後，mob() 預設 ordinal = "chisq" 把有序因子當無序，自由度 90，N 600、題 1 有 DIF 時 age 的 p = 0.12、不分裂（直接 DM 檢定 p = 0.0006）。ordinal = "L2" p = 0.085；"max"（maxLMo）p = 0.0096、正確切開，2.2 秒。預設用 "max"
- 子集重新擬合：同一個模組只取部分單位的資料張量重擬，目標值與用子集資料重建的擬合相同（1e-8）
- 測試：test-casewise.R 37 項通過；jaba.torch 全套 261 過、0 失敗（安裝版本；pkgload::load_all 下 P0-4 的序列化大小會超過，改動前也一樣，是 load_all 帶原始碼參照的關係）
判定：成立。限制：只支援 quadrature() 潛在變項（laplace() 層、交叉與高層潛在變項不支援）；impact（潛在平均對分割變數迴歸）還沒做
狀態：已驗證

### D18 2026-12-22 討論：外部評論「jaba.torch 的效能差距要靠什麼補」；下一個工作
使用者貼來一則評論：REPORT_mt.md 的 TPPCM 1000 x 15，jaba.torch 32.2 秒、5.36 GB，ANVL（XLA）18.5 秒、1.50 GB，根因是 R torch eager 不能算子融合；換 Rust 呼叫 LibTorch 不會融合；圖編譯器才會融合，jaba 的 anvl 後端已走通；真有 CPU 熱點時在 lumos 補 C++ 比引進 Rust 便宜。
Claude 回應：同意 Rust 與 C++ 的部分。保留三點：(1) 報告是 2026-12-12 的 lumos 0.4.2、jaba.torch 0.2.0，之後有執行緒池、逐列 Hessian、著色 Hessian，數字要重量；(2) 「根因是不能融合」沒量過，記憶體可能主要來自高階導數保留的計算圖與展開的稠密中間張量，要做記憶體剖析；(3) torch 內的工程手段：分塊、重算、少存 create_graph 的張量、原地運算、TorchScript。
使用者決定：下一個工作是穩定 lumos 引擎，提升效能與記憶體，用工程手段而不是數學手段

### E32 2026-12-22 實驗：重量六格基準，TPPCM 從 0.8.1 起失敗，CCREM 比 0.4.2 慢（D18）
問題：D18 的評論用的是 12-12 的舊數字。在同一台機器（i5-12400，預設執行緒）重量 jaba.torch 對 anvl
設定：diag/lumos_perf/sims.R（從 jaba-sim 的 bench_four_backends 複製，observed = TRUE），one.R、run_base.sh，/usr/bin/time 記峰值。jt = lumos 0.8.2
結果（秒 / 峰值）：
- Rasch 400x15：jt 0.69 / 349 MB，anvl 5.26 / 621 MB
- Rasch 1000x20：jt 0.98 / 373 MB，anvl 5.43 / 836 MB
- TPPCM 400x10、1000x15：jt 失敗（"element 0 of tensors does not require grad"），anvl 11.47 / 946 MB、18.0 / 1587 MB
- CCREM 300x20：jt 1.89 / 774 MB，anvl 3.13
- CCREM 1000x30：jt 26.15 / 4.32 GB，anvl 3.12 / 562 MB。12-12 報告（lumos 0.4.2）是 5.99 / 847 MB，是退步
- TPPCM：0.8.1 的修正 4（非線性 ψ 的逐列 Hessian）對線性 ψ 張量也取 h''。lumos 0.8.3（24fbb02）修好，加回歸測試。TPPCM 400x10：0.8.3 11.4 秒，0.8.0 32.9 秒，目標值 3775.967 / 3775.966，anvl 3775.963
判定：評論的數字過時，但 jt 確實有兩個問題（TPPCM 失敗、CCREM 慢）
狀態：已驗證

### E33 2026-12-22 實驗：d = 0 引擎（交叉隨機效果）的 ψ Hessian 改用著色、分塊（lumos 0.8.4）
問題：CCREM 1000x30（q = 1030，H 5.75% 非零）每次求值 1.5 到 2.4 秒、峰值 3.9 GB，原因在哪
設定：lumos um_engine.R 的 um_engine_d0。剖析：內層 Newton 的 fgh_psi 每次都用 lumos_hessian 求稠密 H（每個 ψ 元素一次反傳）
改法（純工程，同樣的數學）：
- fgh_psi 的 H 用已有的著色計畫（nc 個 Hessian 乘向量一次批次反傳）重建，第一次用時在起點與移動點對稠密 H 檢查，不合就退回稠密
- 稠密 H（計畫與檢查用）分塊求，每塊 lumos.hess_block（64）個方向，記憶體不隨 q 長大
- Laplace 梯度的著色跡項 half_tr_colour 改一次批次反傳（審查 P4 第 2 點）；稠密檢查的梯度分塊累加，每塊後 rm + gc（R torch 的張量要 R 回收才放）
結果：CCREM 1000x30 26.2 秒 / 3.9 GB → 5.4 秒 / 1.2 GB，12 次求值路徑相同，最後 f 18314.0545。區塊大小 16、64、256：5.8、5.5、5.9 秒。MALLOC_ARENA_MAX=2、threads = 1 對峰值影響小。分段記憶體：峰值出在第一次求值的稠密檢查
判定：成立，回到 0.4.2 的水準以下（5.99 秒）。anvl 3.1 秒仍較快
狀態：已驗證（lumos 全套 795 過）

### E34 2026-12-22 實驗：TPPCM 的格內位置著色（lumos 0.8.5）
問題：TPPCM 1000x15 修好後 70.1 秒 / 3.15 GB（anvl 18.0 / 1.59 GB），時間花在哪
設定：C++ 單位邊際加 LUMOS_UM_TIME 計時（每次呼叫的牆鐘時間、各段 CPU 時間）。外層 14 次求值：mode 2（ψ 的值、梯度、Hessian）133 次、每次 0.25 秒，共 38.5 秒；其中「切張量的二階導與散布」佔 CPU 168 / 180 秒
原因：切張量每格（受試者 x 節點）有 30 個元素（15 題 x 2 步），同格元素經 softmax 耦合，程式每個位置各一次反傳：每塊 2 x 30 = 60 次
改法：耦合只在同一題的兩步之間。setup 時每個位置一次反傳讀出耦合型態（全部格加總後不是 0 的位置對），貪婪著色：同色的位置不跟任何張量的同一位置耦合，於是一次反傳就能分回各自的伙伴。30 個位置成 2 色，每塊 60 次反傳變 4 次。錯的型態會被 setup 時對逐元素 Hessian 的檢查（起點與移動點）抓到。沒用到的整體反傳也省掉
結果：
- mode 2：38.5 → 8.8 秒（133 次不變，路徑相同）；mode 3：8.9 → 1.3 秒
- TPPCM 1000x15：70.1 秒 / 3.15 GB → 18.7 秒 / 641 MB，目標值 14068.79288 不變。anvl 18.0 秒 / 1587 MB、14068.79038
- TPPCM 400x10：10.4 → 5.8 秒（anvl 11.5）
- 回歸測試：PCM 兩步的著色結果與逐位置結果相同（1e-12），與一般解法接近（1e-4）
判定：成立。六格裡 jt 在 Rasch、TPPCM 400、CCREM 300 比 anvl 快，TPPCM 1000 打平且記憶體少一半，CCREM 1000 仍慢（5.4 對 3.1）
狀態：已驗證

### D19 2026-12-22 討論：第二則外部審查（lumos 0.8.2 與 jaba.torch 0.7.0 的 bug 與效能清單）
使用者貼來一份機器生成的審查，要求評估並優化。Claude 先派兩個代理逐條重現（不改原始碼），每條附腳本與輸出：diag/review_1222/lumos/VERDICTS.md、diag/review_1222/jt/VERDICTS.md
結論（只列判定）：
- 被推翻：lumos 第 13 項（torch_tensor 會複製 R 資料）、第 9 項的 ESS 偏誤（和 Stan、posterior 的公式相同）、jaba.torch P7（cholesky_inverse 不比三角解慢）、第 15 項的矩陣參數順序
- 比審查說的嚴重：lumos 第 4 項（t CDF 在 t 接近 0 的值也差 1e-4）、第 7 項、M5（超過 16 塊時 unit_post 把值放到錯的單位，不報錯）；jaba.torch 第 18 項（3PL 斜率 4 時 735 / 2000 個單位在 0 不凹，jaba_casewise 失敗）
- 部分成立：jaba.torch 第 16 項只在約 38 SD 以外出事（不是 9）；M11 不是報錯而是舊值蓋掉新值；P6 是兩份資料不是三份
- 修了（lumos 0.8.5、jaba.torch 0.7.1，各附回歸測試，新測試在舊版全部失敗）：lumos 1、4（t_stdtr）、7、8、9（rhat）、11、12、M5、M6、rows 的線性多欄張量（第 2 項，0.8.4）；jaba.torch 15、16、17（純量斜率、lkj 省略 eta、fix()、`<-`）、18、19（cut 設定警告）、M9、M10、M11、M12
- 沒修：lumos 5（只在 readRDS 的擬合上）、6、10、14a 到 14e、M2、M3、M4、M7、M8 與多數 P 項；jaba.torch 19 的 naive 仍要第一步 SE、17 的 eta 與 diag(D) 寫成資料符號
- 第 11 項的副作用：BFGS 先試整步後，二次函數 7 次迭代變 1 次，Rosenbrock 39 變 35；停在 NaN 區邊上（非平穩點）時改報失敗並交給 nlminb。lumos 的凍結測試相應改成只比對非 BFGS 部分
狀態：已驗證（重現腳本在修正前後各跑一次）

### E35 2026-12-22 實驗：六格重量（lumos 0.8.5、jaba.torch 0.7.1），內層 Newton 少一次確認求值
問題：E33、E34 與 D19 的修正之後，六格基準和 anvl 比如何
設定：同 E32（run_base.sh，lib_perf）。另一個改動：C++ 的 ψ 內層 Newton 原本接受一步之後才看步長是否小於 1e-8，最後一次 mode 2 求值只是確認一個不會走的步。改成算出步後先看，小於 1e-8 就停。lumos 的手寫 Newton 對照測試跟著改（差 2e-12）
結果（jt 秒 / 峰值；括號是 anvl，E32）：
- Rasch 400x15：0.54 / 347 MB（5.26 / 621）
- Rasch 1000x20：0.83 / 372 MB（5.43 / 836）
- TPPCM 400x10：4.47 / 398 MB（11.47 / 946）
- TPPCM 1000x15：14.89 / 640 MB（18.0 / 1587），E34 是 18.7
- CCREM 300x20：1.16 / 536 MB（3.13）
- CCREM 1000x30：5.35 / 1.19 GB（3.12 / 562 MB）。第一次量到 7.95 秒，重跑兩次 5.35、5.36，路徑相同，判為雜訊
- 六格目標值和 E33、E34 完全相同
- 測試：lumos 全套 814 過（808 加上對照測試修正後的 6 項）；jaba.torch 273 過、0 失敗（含 test-review-1222.R 12 項，在 0.7.0 上 9 項失敗）
判定：成立。jt 在五格比 anvl 快，峰值記憶體都較少。CCREM 1000x30 仍慢 1.7 倍、記憶體多一倍，剩下的時間在第一次求值的計畫與檢查（2.7 秒）
狀態：已驗證

### E36 2026-12-22 實驗：第二則外部審查剩下的項目（lumos 0.8.6、jaba.torch 0.7.2）
問題：D19 裡 0.8.5、0.7.1 還沒修的項目，修完之後結果和速度有沒有變
設定：照 diag/review_1222/{lumos,jt}/VERDICTS.md 的建議修。每項先用重現腳本確認（diag/review_1222/lumos/*.fixed.out），再寫回歸測試（lumos test-review-1222b.R 29 項、jaba.torch test-review-1222.R 加 2 個測試）。lib_perf
修了什麼：
- lumos：betainc、gammainc 在端點的梯度（無限大或常數處給 0，a = 1 在 0 的有限值保留）；dzipois、stukel、cloglog 的 NaN 梯度；td_norm_cens 可以把資料當 tape 輸入錄製；ChEES 一條發散的鏈不再污染步長梯度；lumos_optimize 照 embedding 分派；學的 embedding 照 objective 分路；IWVI 之後的一步 Newton 加邊界和回退；讀回來的 fit 的 handle 報錯不當機；內層 Newton 遇 NaN 立刻停；線搜尋用相對容差；幾個小項（d0 的 n_unit、nodes 的 scale、sandwich 一個單位、置中的單位標準差、eigen 前的有限檢查、求積檢查用梯度變化、lumos_natural 不需要共變數）
- lumos 效能：R 引擎的梯度只走一步帶圖 Newton；lr_hess 不建用不到的圖；gc 跨呼叫計數；Laplace 梯度一次反傳；betainc 的 da、db 一次算；單位抽樣用多執行緒引擎
- jaba.torch：lkj_corr 的 eta、wishart 的 diag(D) 寫成資料符號時找得到值；jaba_cut 的 naive 不算第一步共變數、fixed 分給擁有的模組、V2 用擬反矩陣、模式裡的 cut(se = ) 當預設
- 沒修：P3（每塊一次的重複，量級可忽略）；readRDS 讀回的 torch 張量本身失效（R torch 的限制）
結果：
- 測試：lumos 843 過、0 失敗、1 略過（CUDA）；jaba.torch 262 過、0 失敗，略過的 2 個 golden 測試設 JABA_GOLDEN_DIR 另跑 test-casewise.R 37 過
- 六格（jt 秒 / 峰值）：Rasch 400x15 0.54 / 347 MB，Rasch 1000x20 0.85 / 372 MB，TPPCM 400x10 4.49 / 398 MB，TPPCM 1000x15 15.03 / 641 MB，CCREM 300x20 1.14 / 543 MB，CCREM 1000x30 7.85 / 1107 MB。六格目標值和 E35 完全相同
- CCREM 1000x30 比 E35 的 5.35 秒慢。重跑 7.83、7.89。同一時間另裝 0.8.5 跑兩次 8.38、8.23，所以是機器狀態，不是這版的改動
判定：成立。修正不改目標值，速度不變或略快
狀態：已驗證

### E37 2026-12-22 實驗：E36 沒修的兩項（P3、readRDS）與 CCREM 第一次求值（lumos 0.8.7）
問題：使用者要求把沒修的兩項修掉，並縮短 CCREM 1000x30 第一次求值
設定：lib_next（lumos 0.8.7，bdbf0b7），比較對象 lib_perf（0.8.6 的程式碼，版本字串是 0.8.5，因為先安裝才改版號）。兩版接連各跑一次六格（run_next.sh）
做法：
- lumos_save()、lumos_load()：用 serialize() 的 refhook 把張量、dtype、device 另存。磁帶與 C++ handle 不存，讀回後第一次用到時重錄。直接 saveRDS() 仍存不了張量，錯誤訊息會說改用這兩個函數
- 稀疏 ψ Hessian 的檢查改用 3 個固定的擬隨機向量做 Hessian 乘向量，不求稠密 Hessian。d = 0 引擎第一次求值原本要 3 次稠密 Hessian 加 2 次稠密三階，現在 1 次稠密 Hessian。型樣只取擾動點，目前的點檢查不過才併入
- P3：每塊第一次的 ψ Hessian 只算一次，磁帶的切點每份磁帶只找一次，稠密 Hessian 最後一次反傳釋放計算圖
結果：
- CCREM 1000x30：第一次求值 4.46 秒變 1.20 秒，全程 7.90 秒變 4.43 秒，峰值 1075 / 1112 MB。CCREM 300x20：1.14 變 0.81 秒
- 其他四格沒有變：0.54 / 0.53、0.84 / 0.82、4.46 / 4.42、14.99 / 14.74 秒。六格目標值完全相同
- 存檔讀回：2PL、Rasch 加 ψ 層、CCREM、ELBO 四種擬合在另一個 R 程序讀回，summary、求值、剖面概似和存檔前相同（容差 1e-7）。2PL 另外比了逐人對數概似（相同），也跑了抽樣（只確認能跑）
- 檢查抓得到錯：型樣故意漏掉一對大小約 1e-3 的元素，檢查不過（test-save-probe.R）
- lumos 全套 867 過、0 失敗、1 略過（CUDA）
判定：成立。E32 量的 anvl 在 CCREM 1000x30 是 3.12 秒，jt 仍較慢
狀態：已驗證

### E38 2026-12-22 實驗：DIF 樹的 impact（jaba.torch 0.8.0）
問題：能力有差但沒有 DIF 時，DIF 樹會不會誤切。潛在平均對分割變數做迴歸能不能修正（E31 的限制）
設定：diag/impact/sim.R。2PL，N 600，J 8，15 點，三組 grp 與連續 age（切 10 組），各 200 次，MAP 與 MML。imp：B 組 +0.7、C 組 -0.5，age 有非線性的平均差異。dif：C 組題 2、題 5 各 -0.9、+0.9。impsd：另外 B 組 SD 1.4
做法：在模式語法上把 theta ~ normal(m, s) 改成 normal(m + z * gamma, s)。因子與分箱後的數值變數用虛擬變數。每個節點重新估計，分不出來的係數固定為 0。引擎沒有改
結果（樹至少切一刀的比例，不調整 / 調整）：
- MAP：null 0.060 / 0.035，imp 1.000 / 0.040，impsd 1.000 / 0.115，dif 0.900 / 0.855，impdif 1.000 / 0.695
- MML：null 0.060 / 0.035，imp 1.000 / 0.040，impdif 1.000 / 0.625
- 根節點 grp 檢定在 imp 且調整後的拒絕率是 0.005，偏保守
- 時間（MAP，每棵樹）：null 0.20 / 1.08 秒，dif 1.37 / 4.24 秒
判定：成立，impact 預設 TRUE（Claude 決定，使用者尚未確認）。限制：只調整平均，不調整變異數。只支援單變量 normal() 的 quadrature() 潛在變項
另外修正：節點重新擬合原本會漏掉 jaba_fit(fixed = ) 固定的參數
測試：jaba.torch 全套（含 golden casewise）296 過、0 失敗、0 略過
狀態：已驗證

### E39 2026-12-22 實驗：論文基準重跑（lumos 0.8.7、jaba.torch 0.8.0）
問題：TE329、TE331、TE332 的基準在新版上結果和速度有沒有變
設定：diag/sead_rerun/（從 bench_fair_retest.R、bench_dsem_mnlfa_comp.R、bench_cat_dsem.R 複製，只改輸出路徑），4 執行緒，依序跑，沒有其他工作。FC 的 Stan 參照（4697 秒）與 SparseNUTS（274 秒）沒有重跑，用 TE329 的數字
結果（jaba 新 / 舊，秒）：
- MML：旗艦 c N300 5 點 7.18 / 8.02，10 點 18.43 / 21.49。N1000 5 點 16.41 / 18.58，10 點 61.43 / 71.85。CCREM 評分者 7 點 1.47 / 2.45，21 點 1.63 / 2.36。5 維 MIRT 17.22 / 18.20
- MML：DSEM 4.44 / 4.25。MNLFA 1 維 0.66 / 0.59，3 維 4.95 / 4.68，4 維 26.27 / 26.91。類別 DSEM 0.79 / 0.76，加時間點衝擊的 MAP 5.32 / 5.19
- 對數概似印出的位數都和舊版相同
- ChEES-HMC 到 min ESS 400 的時間：旗艦 c N300 81.3 / 161.6，N1000 291.6 / 334.8，類別 DSEM 8.60 / 13.78。max |z| 0.027、0.044、0.051。N300 的總時間變長（452 / 377 秒），但 min ESS 是 2226 / 934
- 對手和舊數字相差約 4% 以內（glmmTMB、lme4、PLmixed、mirt、ctsem、Mplus、regDIF、Stan 類別 DSEM），所以兩次的機器狀態可以比
- mnlfa 套件報錯（argument is of length zero），舊結果裡也沒有這一列
判定：成立。結果不變。DSEM 與 1 維、3 維 MNLFA 慢 0.07 到 0.27 秒，沒有查原因。ChEES 只跑一個種子
狀態：已驗證
