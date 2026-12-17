# jaba.torch 線索總表（2026-12-14 全面修訂）

這份把決定、進度、待做、放棄的路線、風險和等決定的事，整理到同一個地方。括號裡是 lab-log 的編號；只有 commit 沒有 lab-log 的，寫 commit 編號。

標記：
- 決定：使用者已確認。
- 已驗證：實際跑過。
- 待做：有門檻，還沒跑。
- 推論：Claude 或研究組的判斷，沒有實測。
- 不明：lab-log 和 commit 都查不到後續。

修訂說明：12-08 版只寫到 Z7 暫停。這版補上 12-08 到 12-14 的進度（TE52–TE77、TD47–TD51，以及 12-09 到 12-13 只有 commit 的工作），並改寫成 TD51 的定位。

## 1. 定位（決定）

| 項目 | 內容 | 依據 |
|---|---|---|
| jaba.torch | jaba 的 torch 版，把 TMB 換成 torch。心理計量很少用到 TMB 擅長的大型稀疏；torch 的 AD 環境較好 | TD51 |
| 三層架構 | jaba.ir（DSL、IR）× lumos（torch 原語、密度、後驗物件）× jaba.torch（推論引擎）。三層都已抽成獨立套件 | TD50、TE68–TE70、ff1ebd5 |
| 引擎範圍 | 要碰每個單位的張量、或要穿過潛在層求導數的，算引擎。出口是 as_objective() 的 {par, fn, gr, he, report, scores}，之後要加 φ 的批次維度 fn(Φ[G, d]) | TD51 |
| 外圍接現成 | 外層 ELGM 用 aghq、mvQuad（原論文 Stringer 等人 2023 就是 TMB + aghq）；摘要和診斷用 posterior、loo、coda；對照答案用 TMB、tmbstan、INLA | TD51 |
| 分層原則 | R torch 能做的用 R torch。量到熱點、而且 C++ 快 3 倍以上，才進 libtorch C++ | TD42、TE49 |
| 退路 | 大型稀疏交叉、三向交叉退回 jaba（RTMB） | TD44、TD51 |
| 交叉隨機效果 | Schur 補數消去的精確 Laplace，不做稀疏 Cholesky | TD44、TD45 |
| INLA | 只當對照答案和演算法參考，不當後端，不掛名。INLA 是 ELGM 的特例 | TD51 |
| 模組化 | cut 和 SAM。SMI 凍結：程式和測試留著，不再宣傳、不再擴充 | TD51 |
| 招牌菜 | B：確定性 cut 後驗。C：cut（η = 0）對完整貝氏（η = 1）的兩端比較當衝突診斷，差小於 0.2 個後驗 SD 算沒有衝突 | TD14 改、TD51 |
| 後驗物件 | 獨立 R6，snake_case 命名，不硬繼承 torch_Distribution | TD48、TD49、TE63 |
| 需要編譯的套件 | 可以接受。目前沒有任何東西需要編譯 | TD40 |

## 2. 已完成

| 項目 | 結果 | 依據 |
|---|---|---|
| D1：jaba 的 Laplace 模式在 torch 上求值 | golden 435/435，R1 87/87（最大 g023 3.95e-11） | TE31–TE36、TE55 |
| Z1b：tt() clone、active set、g040 門檻 | N 50000 的 ML 從 270 s 降到 95 s；浮點底停止加雙門檻（F1）。g040 判為模式本身不穩 | TE50、TE52、TE55 |
| Z7：L0 ELGM 樣板 | Z7-1、Z7-3、Z7-4 過。Z7-2 的 5 倍門檻兩條都 kill（golden 中位數 1.50，合成 N 10000 0.95–1.70）。研究組建議放棄 5 倍主張，改當 AGHQ、參數複製分數和批次化的載體。之後閉式 GRM 讓 grm_k5 到 3.65 倍 | TE51、TE53、TE54、TE58 |
| Z8：Schur 精確交叉 Laplace | 16/16 過 R1（最大 c1 7.5e-12），記憶體 1.05–1.28 倍 TMB。GRM 的 Schur 原本沒生效，12-13 修好 | TE59、TE64、TE72 |
| T1b：大規模 ML | torch_elgm 單點 fn + gr 比 TMB 快 1.4–4.3 倍；twopl 50k 完整 ML 7.75 s 對 TMB 19.18 s。記憶體部分超標，見 §5 | TE60、TE62 |
| T2a-2：純 Laplace 和 Schur 接進 jaba_elgm()、cut | 對 TMB 全過 | TE61 |
| IR 第一、二期 | log 變換、.jac、dunif、dlnorm；確定性陣列賦值；靜態稀疏 AST 降階取代探測（sem、twopl、grm 的 n_probe = 0） | TE64、TE66 |
| T3a 密度原語 | 7 個 float64 密度，一二階 autograd 過；邊界破口已補 | TE56、TE57、TE59 |
| 免費三階修正 δ_TMC = −v | 恆等式差 5.6e-17；群組平均偏差降 93–97% | TL10、TE57 |
| 後驗物件 | 4 項統計契約修補，接上 jaba_elgm() | TE63 |
| B+C 整合 | TMC 三引擎、cut(mode = "deterministic")、jaba_smi()。SMI 之後發現定義錯，12-13 照 Carmona & Nicholls 2020 式 5 修正 | TE65、TE71 |
| SMI 衝突模擬 | 15 次重複。強衝突時 cut 偏誤 −0.0055、聯合 −0.0815 | TE67 |
| GVA、GVAQ | 併進 jaba_gva()，批次向量化 | 9c7aabc、4bee544 |
| 外層變異修正 | jaba_ranef() 加 Kass–Steffey；3 維 sparse ELGM 預設 k = 4 | 6bcf51e |
| Louis、Laplace 加速 | 結構化 Louis Hessian、chord Newton、W 縮併的隱函數梯度 | 4befa4d、6a30942 |
| 外層最佳化 | BFGS 加差分 Hessian 起點；H&C 條件 1 從 75.4 s 降到 29.3 s | TE74 |
| 診斷 | jaba_psis()；Laplace 的 IS 檢查和 ELGM 的 IS 修正 | TE75 |
| 對照基準 | 三後端、四後端基準（RTMB、RTMB + anvl、jaba.torch）；CCREM 跨後端模擬 | 3ba3793、07e6d00、b1fc2e9 |
| 發行 | R CMD check 0/0/0；版本 0.3.0 | 6f9d766、58df75e |
| 外接探測 | RTMB 補 pgamma 形狀導數（一階）；RTMB pbeta 錯誤；INLA qinv 對 Schur 一致 | TE77 |

## 3. 規劃清單（TD51）

門檻標「提案」的還要使用者定。

| 編號 | 工作 | 狀態 | 門檻或完成條件 |
|---|---|---|---|
| B0 | README 拿掉「zero-refit SMI」和 SMI 的宣傳 | 待做 | TE71 後已不成立 |
| B1 | RTMB 2.0 pbeta 錯誤：寫最小重現；查 golden 哪些案例用 beta 的 CDF 或截斷；要不要回報上游由使用者決定 | 錯誤已驗證（TE77） | 完成三步 |
| B2 | Z8 加 inla.qinv 當第二個對照答案 | 合成 CCREM 已驗證 | Z6 判為交叉的案例，變異數和 log det 差 ≤ 1e-10（提案） |
| B3 | 修 test-torch-diagnostics.R:162（GVA 對 ML 的 log_lik 差 0.31，門檻 0.12），查 test-torch-bc-int.R 的警告 | 完成（TE90） | 全套測試 0 失敗 0 警告 |
| C1 | torch 的 autograd_function 呼叫 RTMB tape，補 pgamma 對形狀的導數（設限 gamma RT）。RTMB 放 Suggests | 一階已驗證 | 二階對數值微分相對差 ≤ 1e-8，可以進 Laplace 內層（提案） |
| C2 | pbeta 同樣做法 | 等 B1 | — |
| D1 | jaba.ir → INLA 翻譯器，只做 INLA 原生能做的：Rasch、LLTM、CCREM（二元、序位 pom） | 待做 | 同一點的 log 概似和 jaba 差 ≤ 1e-8（提案） |
| D2 | 三方對照：INLA、jaba.torch ELGM、jaba（TMB + aghq），tmbstan 當真值；短測驗二元資料誰比較準 | 待做 | 報告，不設 kill |
| D3 | 兩端比較的衝突診斷：TE67 的模擬加到足夠的重複數 | 待做 | 強衝突時兩端差 ≥ 0.2 個後驗 SD、無衝突時 < 0.2 的比例都 ≥ 80%（提案） |
| E1 | VB 平均修正（INLA） | 待做 | 對 tmbstan 的偏誤至少減半，時間 ≤ 1.5 倍（提案）。先跟 TMC 修正比，TMC 已經降 92% |
| E2 | CCD 外層設計（INLA），給外層參數多的 ELGM | 待做 | twopl3000：時間 ≤ sparse 的 1/5，後驗平均差 ≤ 0.1 個後驗 SD（提案） |
| E3 | 衍生量的 epsilon 修正（TMB） | 待做 | 對 tmbstan 的偏誤至少減半（提案）。先確認 TMC 是否已經涵蓋 |
| E4 | 線性限制（題目加總為 0、DIF 錨題） | 待做 | 跟 INLA constr 差 ≤ 1e-6（提案） |
| E5 | GMRF 先驗 RW1、AR1（題目漂移、縱貫 θ、常模平滑） | 待做 | 跟 INLA 差 ≤ 1e-4（提案） |
| E6 | OSA 殘差（TMB oneStepPredict） | 待做 | 跟 TMB 差 ≤ 1e-6（提案） |
| F1 | 查 lavaan sam() 對類別指標的支援，決定 jaba.torch 的 SAM 範圍 | 待做 | — |
| F2 | torch_elgm 加單位分批，壓記憶體 | 待做 | ≤ 1.5 倍 TMB（TD38） |
| G1 | 列舉 + laplace() ψ：離散潛變項（LCA、DINA）配交叉共用效果（評分者、隨機題目）。每人的列舉對數概似交給現有 Laplace 層；拿掉 torch_api.R:390 的擋板與 torch_enum.R:189 的限制（2026-12-17 加入） | 待做，排序未定 | LCA + 評分者、DINA + 隨機題目兩例，對 NUTS 過 TD97；同一點的對數概似和 RTMB 或高階參照差 ≤ 1e-8（提案）（TE154、TD134） |
| H1 | 每人 q 用學的（IWAE 目標，梯度用 DReG 或 STL），當 Newton 解 q 的替代選項。用在 Newton 不穩的情況（每人後驗多峰或不平滑）（2026-12-17 加入，使用者列為候補） | 候補 | 同一模式對 Newton 解的版本：準確度不差、時間 ≤ 3 倍；TE153 的學出來版本（73/87、312 s）要先改善（TD161、TD162） |
| H2 | encoder 攤銷 q：一個網路給所有人的提議分配，或當 Newton 的暖啟動。用在 N 極大或線上計分（2026-12-17 加入，使用者列為候補） | 候補 | N ≥ 10 萬時總時間低於每人 Newton，而且最後的估計值和 SE 仍由 IWAE 目標加 Newton 或 IS 給出（TD155、TD161） |

建議順序：B0 → B3 → B1 → B2 → D1 → D2 → D3 → E1 → E2 → C1 → E3 → F2 → E4 → E5 → E6。F1 隨時可做。

E1、E3 跟已經做好的 TMC 三階修正（TE57、TE65）功能重疊，動工前先用 D2 的資料比，TMC 夠用就不做。

## 4. 待測的線索（沿用，狀態已更新）

| 線索 | 內容 | 狀態 |
|---|---|---|
| 外層格點當批次維度 | G 個格點一次算，對照 TMB 逐點。G ≥ 100 時 torch 要比較快 | 待測（TD40）。B 的 ψ 抽樣也靠它 |
| 混合精度 | f32 跑主體，f64 累加和收尾 | 擱置，跟 GPU 一起（TD51） |
| 每人分數用參數複製法 | 跟逐人迴圈差 ≤ 7e-16，快 90–450 倍 | 已驗證（TE46），Z7 已用 |
| 缺的導數用 R 的 autograd_function | 二元常態 CDF（WLSMV）、betainc、igamma 對形狀 | 二階已驗證可行（TE46）；pgamma 可改用 RTMB 橋接（C1） |
| 涵蓋率 | 心理計量子集 203 案，門檻 80%。12-08 是 77.8% | 不明（TE48 之後沒有重算） |
| 涵蓋擴充 | 多變量常態反應、觀測權重、多種單位、負二項、cloglog、截斷常態 | 部分完成（T3a 密度）；其餘待排 |
| Mplus 漏項 | MLR、MLM、MLMV、WLSMV 第二階段、COMPLEX 加權、ESEM、alignment、多重插補和 PV、bootstrap、BSEM | 待排（TE46） |
| 神經網路延伸 | 測量模式 cut 之後接神經網路結構模式 | 推論，B 之後的展示案例 |
| 記憶體改用首次探測 | 靜態公式 F2 kill 後，改成首次小批探測加串流微批次 | 推論（TD49），還沒做 |
| CHOLMOD 或稀疏 | 兩邊都很大、三向交叉 | 不做，退回 jaba（TD44） |

## 5. 已知風險和 bug

| 項目 | 內容 | 處置 |
|---|---|---|
| RTMB pbeta 形狀導數 | 形狀剛好是整數時錯，多半變 0；jaba 走 RTMB 也受影響 | B1（TE77） |
| 測試失敗 | 已修：GVA 的逐人 log_lik 改用適應性求積；bc-int 只壓 cut(draws = 4) 的 SIR 警告 | B3 完成（TE90） |
| torch_elgm 記憶體 | 2.07–2.95 倍 TMB（sem 20k 降到 3454 MB 仍超標）；grm_k5 的 D1 約 2 倍 | F2（TE60、TE62、TE66） |
| 記憶體公式 | 靜態公式樣本外誤差 0.67–3.4 倍，F2 kill | 改首次探測（TE51、TE55、TD49） |
| 跨平台停點 | Mac mini 上 golden 13 案跟 Linux 凍結檔差 1e-10 到 2e-9，推論是 nlminb 停點漂移 | 比較時用各平台自己的凍結檔（TE55） |
| macOS 執行緒 | libtorch 在 macOS 設過執行緒後不能再改，test-torch-control.R 失敗 | 已知限制（TE52） |
| R 純量放在張量左邊 | 會先轉成 float32 | 已修 torch_elgm.R；寫程式時要注意（TE52） |
| R torch 暫存矩陣損壞 | 一維是 1 時借用 R 記憶體，GC 後變垃圾 | tt() 一律 clone（Z1b）；回報 mlverse 要使用者同意（TE44） |
| 浮點底停止繞過 gmax | 以前 D1 的數字不能排除受影響 | 已加雙門檻（TE55） |
| g023 接近 R1 門檻 | c1 3.95e-11 | 邊界案例 |
| 內部函數存取 | special_*、LDL、LU 要 getFromNamespace，R torch 改版可能改名 | 集中在 lumos，加測試（TD46） |
| TMB 授權 | GPL-2 only，不能抄進 GPL ≥ 3 | 不抄。執行時呼叫 RTMB（GPL ≥ 2）沒有問題（TE77） |
| SMI 文件過時 | README 還寫 zero-refit SMI | B0 |

## 6. 放棄或擱置

| 路線 | 原因 | 依據 |
|---|---|---|
| SMI 擴充和宣傳 | 擱置：定義修正後每個節點每個 η 要多做一次 Laplace，模組 2 有潛在變數時只警告；衝突診斷改用兩端比較 | TE71、TD51 |
| GPU 驗證 | 擱置，之後再談 | TD51 |
| ELGM 規格降階（ir_lower_elgm） | 擱置；IR 第二期已經用靜態降階取代大部分探測 | TE66、TD51 |
| torch → RTMB ADjoint 外掛 | 擱置：torch 寫的 df 只有一階，隨機效果經過時要巢套三層，還沒測 | TE77 |
| INLA 當後端 | 只接受線性預測量，鑑別度要用 copy 技巧；LCA、CDM、3PL 做不了 | TD51 |
| torch → INLA rgeneric 外掛 | 每次求值回呼 R，太慢，只能當展示 | TE77 |
| 把 TMB 的 C++ 抄進來（tiny_ad、SupernodalInverseSubset） | GPL-2 only | TE77 |
| libtorch 放進 TMBad atomic 或 INLA cgeneric | ABI、高階導數、授權、CRAN 都要處理，效益不比 RTMB 橋接好 | TE77 |
| Z7 的 5 倍單點加速主張 | 兩條門檻都 kill；樣板改當載體 | TE53、TE54 |
| 換後端 JAX 或 TensorFlow | 要 Python；JAX 也沒有稀疏 Cholesky | 對話分析 |
| AOTInductor | 只快 1.5–2 倍，沒到 3 倍 | TE45、TE47 |
| TorchScript jit | 已棄用 | TE42、TL09 |
| vmap、前向 AD 內部 API | R 沒有層級管理，C++ 端不是穩定 API | TE42 |
| 稀疏 Cholesky（CHOLMOD，L3） | 被 Schur 消去取代 | TD44 |
| 迭代法（PCG、SLQ） | 帶隨機誤差，過不了眾數閘門和 R1 | TD44 |
| sTiles | 求解器不是開源授權，沒有導數 | TD13 |
| xitorch、DirL-BFGS | 不維護；成本不在逆 Hessian 乘梯度 | TL07、TL08 |
| AE、VAE 當主線；luz 進主線；外層 amortize | 速度換精度；小批次一階訓練不合；一份資料只有一組 φ | 對話分析、TD39 |
| 隨機逼近小批次（招牌菜 A） | 不做 | TD14 |

## 7. 等使用者決定的事

- jaba_smi 要不要從 NAMESPACE 拿掉，還是標成 experimental（TD51）。
- Z7 的定位：研究組建議放棄 5 倍主張、改當載體（TE54），之後的工作也照這樣做，但沒有正式記成決定。
- TD49 Goldfish 審查的其他建議：四套引擎（D1、Z7、Z8、torch_louis）要不要收斂成「區塊求值器 × 可抽換線代策略」。
- B1 的 pbeta 錯誤要不要回報 RTMB。
- 回報 mlverse/torch：TE44 的 bug，以及請他們匯出 special_*、LDL、LU（TD46）。
- §3 規劃清單裡標「提案」的門檻。
- P2 模擬（TE51 暫停時 120/6400）要不要續跑。lab-log 沒有後續。
