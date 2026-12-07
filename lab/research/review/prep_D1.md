# 任務 S3：D1（純 Laplace 模式走 torch）的獨立預測與反論點（研究組，2026-12-07）

D1 的定義：建模時另開掛鉤，讓純 Laplace 的模式也能走 torch（plan_R_migration.md §7 第 2b 列）。這類模式的 θ 或因子直接放在 laplace()，jaba() 建模時就交給 TMB。使用者在 TD22 把 D1 提前到 T1b 之前。

**寫作順序**：
- §1–§3 是在**還沒看到工程組 D1 設計之前**寫的，只根據讀碼和 golden registry，所以是獨立的。
- §4 是看到他們的設計之後補的反論點。

標記：
- 「已驗證」：讀碼，或讀到 registry 的資料。
- 「推論」：沒有跑過。

---

## 1. 事實基礎（已驗證，讀碼與 registry）

1. **純 Laplace 的 golden 有 124 個，幾乎全是 C1。**
   - registry.csv 的 `torch_layers == "laplace"` 有 124 列，lap_class 分布：C1 121 個，C3 3 個（g007 AR(1)、g330 CCREM、g338 交叉的人與題目），NA 2 個。**C2（稠密、≤ 500）是 0 個。**
   - 定義（audit_report.md 第 23 行）：C1 是最大區塊 ≤ 20，C2 是稠密區塊 ≤ 500，C3 是稀疏交叉。
2. **現在的 torch_dispatch 會擋掉 C1。**
   - torch_louis.R:531–536：Laplace 元素 ≥ 10 而且 `eng_dense_block()` 判為非稠密時報錯。
   - `eng_dense_block()`（engine_tmb.R:52–61）的條件是耦合矩陣的非零比例 > 0.5。
   - 純 Laplace 時沒有 θ 層，`pos` 是空的，耦合矩陣就是 H_bb 本身。C1（每人一塊）和 C3（稀疏交叉）的非零比例都遠小於 0.5。
3. **TMB 物件的介面在下游被大量使用。**
   - engine_tmb.R 的 `eng_*` 函式靠 `obj$env` 的欄位（last.par、spHess、random、f、parameters）。
   - 使用的檔案數：`eng_last_par` 10 個，`eng_random_index` 8 個，`eng_par_list` 8 個，`eng_inner_hessian` 7 個，`eng_map` 7 個。
   - torch 物件的 `env` 只有 `map`、`random = integer(0)`、`parList`（torch_louis.R:483–500）。
   - 目前在適應性路徑上，這些下游呼叫靠 `is_louis()` 分支，或者直接報錯（例如 casewise.R:1404）。
4. **cut 的 SE 要經過 casewise。** cut(se = "sandwich" / "md") 用 `jaba_casewise()` 的 scores（cut.R:599–615），而 casewise 對 torch 直接報錯（casewise.R:1404）。

## 2. 獨立預測（每條附 kill 門檻）

| 代號 | 預測 | kill（推翻預測的條件） |
|---|---|---|
| P-D1-1 | **D1 在 T1b 之前完成時，124 個純 Laplace golden 能在 torch 跑完的是 0 個**：C1 被區塊檢查擋掉，C3 也被擋，或者慢到超過 TMB 的 20 倍。D1 交付的只有 API 和報錯路徑 | 有 ≥ 5 個純 Laplace golden 在 torch 上跑完，而且時間 ≤ TMB 的 2 倍（TD12 的 T1b 門檻） |
| P-D1-2 | 工程組會發現區塊檢查擋掉了幾乎所有案例，於是**要嘛放寬檢查，要嘛把 T1b 的批次區塊版併進 D1**。如果放寬，C1 的純 Laplace（例如 HS CFA 2 × 301 = 602 維）用稠密版，每次 fn + gr 至少比 TMB 慢 6 倍（TD05 第 3 條的量級） | 放寬之後，C1 純 Laplace 的 fn + gr ≤ TMB 的 2 倍 |
| P-D1-3 | 對能跑的案例，torch 和 TMB 的 nll 差 ≤ 1e-8，參數差 ≤ 1e-6。理由是純 Laplace 沒有求積，兩邊都是精確 Hessian 的 Laplace，差別只在內層的停止條件（推論） | nll 差 > 1e-7，或參數差 > 1e-5，而且無法歸因於外層停點（用 audit_T2a1 §1.4 的眾數閘門判） |
| P-D1-4 | **不指定 torch 的路徑必須逐位不變。** D1 改的是 `jaba()` 建模這一層，所有模式都會經過，回歸風險比 T2a-1 大。預測工程組能做到逐位相同 | 層 C 裡任何一個 golden（不限純 Laplace）在 engine = auto／tmb 時不再逐位相同 |
| P-D1-5 | **g289 在 D1 之後仍然報錯**，但原因換成 casewise 不支援 torch（cut 的 sandwich SE 要用 scores）。只有 `se = "naive"` 或 `"corrected"` 可能跑得完。前提是 corrected 不需要 casewise（推論，未讀 cut.R 的 corrected 路徑） | g289 以 se = "sandwich" 在 torch 上跑完，而且和 TMB 的 SE 差 ≤ 1e-6 |
| P-D1-6 | 下游函式（jaba_latent／ranef、jaba_casewise、simulate、jaba_vi、jaba_mcmc(stan)、cut 的 SE）碰到純 Laplace 的 torch 物件時，**每一個都要嘛正確、要嘛明確報錯**。預測第一版至少漏掉一個，表現為 `obj$env$...` 是 NULL 造成的非預期錯誤，或者默默改用 TMB | 抽查 6 個入口，全部正確或明確報錯 |

## 3. 反論點：D1 提前到 T1b 之前值不值得（推論）

1. **沒有正向的驗收案例。**
   - 依 §1，現有的 golden 裡沒有任何一個純 Laplace、而且 Laplace 層稠密的案例（C2 是 0）。
   - D1 在 T1b 之前做完，只能驗「報錯對不對」和「不指定時逐位不變」，**沒辦法驗 torch 算得對不對**。
   - 建議：D1 的驗收至少要加一個人造的稠密純 Laplace 案例，例如：
     - 小的 GP 或空間隨機效果（n ≤ 300，稠密的共變數）；
     - 或一個單位數 ≤ 50、每單位 ≥ 10 個相關隨機效果的模式。
   - 這類案例在 TMB 上也算得出來，可以對照。
2. **招牌菜 B 在 SEM 上的需求不會因為 D1 而滿足。**
   - SEM 的 cut 和 SAM（g289、g238、DGP S）都是 C1，每人一個 η 區塊。
   - D1 讓它們「進得了 torch 的入口」，但會在區塊檢查前停下（P-D1-1）。
   - 真正能跑要等 T1b 的批次區塊版。所以「D1 提前」對 SEM 的時程**沒有幫助**，除非 D1 和 T1b 合併。
3. **比較好的排序（給使用者參考）。**
   - D1 只做掛鉤和報錯，加上一個人造的稠密案例。成本小，可以先做。
   - T1b（批次區塊）接著做，完成後在 C1 純 Laplace 上一起驗收 D1。
   - 或者乾脆把 D1 的驗收門檻（P-D1-1 的正向案例）延到 T1b 之後才判。

## 4. 看到工程組設計之後的反論點（讀 `lab/jaba_torch/eng_D1.md`，19:32 版）

### 4.0 先承認：§2 的前提被他們的設計推翻了一半

- §2 假設 D1 沿用 `torch_louis_obj()`（稠密 ψ），所以會被區塊檢查擋下。
- 工程組的設計是**新寫一個逐單位區塊的批次 Laplace**（`torch_laplace_obj()`，Hessian 存成 [n_unit, d, d]）。也就是說，他們把 T1b 的核心先做進了 D1（eng_D1 §0「與 T1b 的關係」）。
- 各條預測的處理：

| 預測 | 處理 |
|---|---|
| P-D1-1（0 案能跑） | **作廢**，預期會被推翻。他們盤點出 93 案在範圍內 |
| P-D1-2 | 前半成立（他們確實把區塊版併進了 D1），後半（稠密版慢 6 倍）不再適用 |
| §3 的反論點 1、2 | 大半失效：純 Laplace 的 C1 現在有正向的驗收案例（93 案），SEM 的 cut ML 也進得來 |
| P-D1-3、4、6 | 仍然有效，併入下面 §4.2 |
| P-D1-5 | 他們的設計和我們的預測一致：sandwich、md 報錯，corrected 可以跑 |

### 4.1 反論點

**A. D1 沒有服務到它要服務的招牌菜 B（推論，讀碼）**
- eng_D1 §3 說 D1 的目的是「讓 cut、SAM 進 torch，招牌菜 B 用到 SEM 上（TE15）」。
- 但 §1.5 把 `jaba_elgm()` 用在純 Laplace 的情形排除在外（照舊報錯，留給 T2a-2）。而 cut 的 bayes 版本，也就是 B 的現行版本 L2s，是「M 個 ψ₁ 抽樣 × 各跑一次第二步的 ELGM」（cut.R:785 起，`run(m, d, inits, "bayes")`）。
- **所以 D1 合併之後，SEM 上的 B 仍然不能走 torch。能走的只有 cut ML 的 corrected／naive SE。**
- 建議：在 eng_D1 §3 的目的欄位寫清楚「D1 只開 cut ML；B 在 SEM 上要等 T2a-2」。否則 R6 的 kill 討論（「D1 是為了 B，不是求快」）的理由不成立：在 T2a-2 之前，D1 對 B 沒有用處，只剩速度和 API 的考量。

**B. 加權 ML 會默默改用 TMB（已驗證，實際跑過）**
- `ml_one()`（R/jaba.R:731–735）在呼叫 `torch_needs_quadrature()` 之前，先處理 weights（`weighted_ml()`）和 blavaan 的兩步，然後就 return 了。
- D1 把掛鉤放在同一個位置，就會繼承這個漏洞。
- 實測（`taskN/weights_torch.R`、`.log`，核 7）：c1 模式的 Laplace 層是區塊對角。
  - 不加權、指定 torch：正確報錯（block-diagonal）。
  - **加權、指定 torch：回了數字**（nll 874，`laplace_engine` 是 NULL，`torch_state$used` 是 FALSE）。也就是默默用 TMB 算完了。
- 這是 TD-P 搬家後就存在的漏洞，**研究組在 audit_T2a1 §5 也漏掉了，誠實更正**。
- 建議：
  - torch 的檢查（現在的 `torch_needs_quadrature()`、D1 的入口）移到 `ml_one()` 最前面；
  - weights、blavaan 兩步在指定 torch 時一律報錯；
  - R4 的檢核加上「weights = 、blavaan 來源」兩個案例。

**C. fit$model$obj 換成 torch 物件之後的重新估計（推論，讀碼）**
- §1.1 說 `fit$model$obj` 會是 torch 物件。
- jaba 有很多「從 fit$model 重新估計」的路徑：`jaba_ml(fit$model, start = fit$par)`、n_starts、jaba_pbmi、bootstrap，以及 cut 的 `run()`。
- 使用者如果用 `control = list(laplace_engine = "tmb")` 從 fit$model 重估，`ml_one()` 會直接拿 `model$obj`，也就是 torch 物件。結果是**指定 TMB 卻默默用 torch**，方向和 B 相反，但違反的是同一條規則（P-M2）。
- 適應性路徑用 `model$laplace_obj` 保存原本的物件（casewise.R:1154、462）。D1 要照樣保存 TMB 物件，入口依 control 重新選。
- 建議加一個檢核：`jaba_ml(fit_torch$model, control = list(laplace_engine = "tmb"))` 必須和直接用 TMB 估計逐位相同。

**D. 用 gr 的中央差分算 SE，會把內層殘差放大（推論）**
- §1.3 和 R3 預測 SE 的相對差 ≤ 1e-6，理由是「兩邊用同一個差分演算法」。但差分是對 gr 做的。
- gr 的誤差約等於（內層殘差 1e-8）×（H⁻¹ 與 ∂g_b/∂φ 的大小），再被差分步長 h ~ 1e-5 放大成 Hessian 的誤差，大約 1e-8 / 1e-5 = 1e-3 的絕對量級。
- **常態模式**的內層是二次式，一步 Newton 就精確（殘差 ~1e-14），所以沒有問題。**logit、ordinal 類**的內層停在 max|g| ≤ 1e-8，就可能出問題。
- 同樣的道理也適用於 cut corrected 的 H₂₁（§1.4 也是差分）。
- 建議：
  - 算 SE 和 H₂₁ 的那些 gr 呼叫，內層停止條件收緊到 1e-12，或者到達 1e-8 之後多做一步 Newton；
  - R3 按內層是否為二次式分開報。

**E. R8（可重現 ≤ 1e-12）的條件要寫清楚（依 audit_T2a1 §3 的實測）**
- T2a-1 的測試裡，單一執行緒時 fn 在同一點逐位可重現，但 **gr 跨行程差 ~1e-13**；同一行程裡，同一點的 fn 會因暖啟動不同而差到 9e-10。
- 如果「跑兩次」是兩個行程，gr 的 1e-13 會改變 nlminb 的路徑。nll 差不一定 ≤ 1e-12，但應該 ≤ 1e-10。
- 如果是同一個行程、重用同一個物件，第二次的內層起點是第一次結束時的 b̂。logit 類的 nll 可能差 1e-10 量級；常態類不會。
- kill 門檻 1e-8 沒問題，但預測的 1e-12 可能被推翻。建議 R8 寫明是「新建物件、同一行程」還是「兩個行程」。

**F. 掛鉤位置：同意放在估計入口，但理由 3 要補一個代價**
- 放在估計入口的理由成立：`jaba_build_code()` 沒有 control；golden 的 fn 參考值是 TMB 的。
- 代價除了記憶體，還有一個：**任何不經過 `ml_one()` 的估計路徑都碰不到這個掛鉤**，例如 weights（B 點）、blavaan、vi、`jaba_mcmc`。
- 每一條都要逐一確認「報錯」，而不是「默默用 TMB」。這個清單應該寫進 R4。

### 4.2 研究組對 R1–R8 的獨立預測

| 編號 | 工程組預測 | 研究組預測 | 理由 |
|---|---|---|---|
| R1 | fn 相對差 ≤ 1e-12，gr 絕對差 ≤ 1e-8 | fn 同意。**gr：常態類 ≤ 1e-10，logit／ordinal 類有 ≥ 1 案在 1e-8 到 1e-7 之間**，超過他們的預測但不到 kill（1e-6） | D 點：內層殘差 1e-8 經過 ∂b̂/∂φ 傳到 gr |
| R2 | 全過閘門；同眾數 fn ≤ 1e-12；nll ≤ 1e-9；par ≤ 1e-5 | 同意閘門和同眾數。**par 有 ≥ 1 案在 1e-6 到 1e-5 之間**，原因和 E1 一樣，是外層停點的不定性，不是引擎 | audit_T2a1 §1.3 |
| R3 | SE 相對差 ≤ 1e-6 | **常態類 ≤ 1e-6；非常態類最大落在 1e-6 到 1e-4**，可能逼近 kill（1e-4）。g238 的修正 SE（常態）< 1e-6 | D 點 |
| R4 | 全部報錯，沒有默默改用 TMB | **照現有的設計會被推翻**：weights 的路徑會默默用 TMB（B 點，已實測）。前提是他們的 R4 檢核有包含 weights；如果沒包含，R4 會「通過」，但漏洞還在 | B、F 點 |
| R5 | 常態 ≤ 2 步、logit ≤ 6 步、≤ 50 步 | 同意。常態類一次求解應該剛好 1 步加上一次收斂確認 | 二次式 |
| R6 | fn + gr 100–250 ms，ML 2–6 倍，會 kill | **同意會 kill**。研究組估 fn + gr 60–200 ms、ML 2–5 倍。記憶體不會 kill（≤ 1.3 倍） | 每次 fn 至少 2 次 d + 1 個反傳，加上 gr 的三階反傳 |
| R7 | golden 大小 5–20 倍，每案多 ≤ 10 秒 | 同意倍數。**g293（TMB 46.9 秒、md SE）照設計會報錯**，所以不會出現在計時裡；最慢的會是 g294、g296、g298 | — |
| R8 | 5 案兩次 nll 差 ≤ 1e-12 | 新建物件、同一行程：同意。兩個行程：≤ 1e-10，可能超過 1e-12 | E 點 |

### 4.3 給使用者的兩個決定點

1. **R6 kill 時 D1 要不要合併。**
   - 研究組的看法：可以合併（auto 不選、明寫才用），但理由不能是「為了 B」。依 A 點，B 要等 T2a-2。
   - 合併的理由只能是：(i) 區塊批次 Laplace 是 T1b 和 T2a-2 的共同核心，先在最簡單的情形驗對；(ii) cut ML 的 torch 版可以當 T2a-2 的參考值。
2. **B 點（weights 會默默用 TMB）要在 D1 之前修，還是併在 D1 的步驟 3。**
   - 研究組建議併在步驟 3，同時把 R4 的檢核擴大到所有不經過 `ml_one()` 主路徑的估計入口。
