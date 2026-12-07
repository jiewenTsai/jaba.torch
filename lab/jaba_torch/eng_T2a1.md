# T2a-1：ELGM 逐點在 torch 上跑（工程組，2026-12-07，TD12 第 3 步）

這份分兩段。§1 是跑之前寫的預測與 kill 門檻，commit 之後不改；§2 起是結果，跑完才寫。

## 0. 設定

- 程式：jaba.torch，TD12 commit 713b3fe 之後的 R/（torch 核心已搬進套件；`control = list(laplace_engine = "torch", torch = list(chunks = 4))`）。
- 模式：TPPCM 400 × 10，`jaba(m, data = dat, bayes = TRUE)`。資料生成和研究組 `prepG/elgm_ref.R` 的 `tppcm(400, 10)` 相同。
  - 外層 d = 6，product 格點 k = 3，共 729 點。
  - 每案先 `set.seed(11)`，再呼叫 `jaba_elgm(model, control = ...)`，其餘用預設。
- 參考值：
  - 研究組的 `prepG/elgm_ref/tppcm400_louis.rds`（jaba a5f2cd6，強制 louis，646 秒）。
  - 我另外在分叉版上跑一份 RTMB louis（同一個核、同一份程式碼，只差引擎）。原因：分叉版的 louis.R 換過阻尼（37b16fb），和 a5f2cd6 不同。
    兩份參考值如果互相差到 1e-8 以上，torch 的差異就要對分叉版那份判。
- 核心：計時只用邏輯核 8，同一個實體核的 9 空著。核 10 上一直有別人的工作（anvl 的 e2e_a1b.R），所以 10 不用來計時。
  只看數值、不計時的工作（cores = 2、laplace_is、層 C）等計時的跑完，再放到 8、9。
- 已知（已驗證，跑之前）：
  - 研究組表 2.2 寫「tppcm400 在 auto 下走 TMB」，我認為不成立，理由有兩個：
    - 兩份 rds 的 log p(y) 與後驗摘要逐位相同（-4844.580964330649）。
    - 讀碼：bayes = TRUE 時 `louis_dispatch()` 不看 lse 磁帶；ψ 有 60 個元素而且稠密，所以 auto 會選 louis。
  - rds 裡的引擎欄位寫 "laplace"，因為 louis 物件也帶 `jaba_laplace = TRUE`，這一欄分不出 louis 和 TMB。
  - 這一條是推論（讀碼加數字相同），沒有另外跑。

## 1. 預測與 kill（跑之前寫，不改）

| 編號 | 預測 | kill |
|---|---|---|
| E1（P-T2-1） | torch 對 RTMB louis 的 log p(y) 差 < 1e-8。後驗平均、分位數差 < 1e-7，SD 差 < 1e-6。SD 最大，因為眾數的 Hessian 是對 gr 做中央差分，gr 本身的差在 1e-9 左右。兩邊非有限值的格點數相同（預測都是 0） | 任一量的差 > 1e-6，或非有限格點數不同 |
| E2（P-T2-1b） | 浮點極限停止 0 次；沒有超過 50 步的內層求解；每次求解平均步數 ≤ 7.2（T1 ML 的 3.61 的 2 倍） | 有浮點極限停止，或平均步數 > 7.2，或有求解超過 50 步 |
| E3（P-T2-2） | `control = list(laplace_engine = "torch", laplace_is = 400)` 會報錯，錯誤訊息提到 torch。報錯發生在抽樣之前（眾數找到之後） | 跑完回數字，或只有 warning |
| E4（P-T2-3，修） | 研究組原本預測「父行程設 1 個執行緒，cores = 2 就不會卡」。跑之前就已經被推翻（已驗證，fork_autograd.log、fork_pkg.log）：父行程反傳過之後，子行程再反傳一定卡死，和執行緒數無關。TD12 commit 4 的保護是用過 torch 就不 fork。預測：`cores = 2` 會發一個「running on 1 core」的警告，正常跑完，結果和 cores = 1 逐位相同 | 卡住（超過 cores = 1 時間的 2 倍），或結果有任何差 |
| E5（P-T2a-9） | 層 C 的各案，指定 "torch" 和不指定，結果逐位相同：eight schools 與 g400 是 log p(y) 和後驗摘要；2PL 3000 × 8 是 ML 加 k = 1 的 ELGM（見下）。g189 要報錯，我預測原因寫「block-diagonal」（C1），不是研究組預測的 cdf：稠密檢查在 torch_prepare 之前。g289（cut sandwich，純 Laplace）由 `torch_needs_quadrature()` 報錯。分叉版 RTMB 對研究組 a5f2cd6 的參考值：eight、g400、g189 逐位相同，因為它們不走 louis | 任一案有差，或 g189、g289 回數字 |
| E6（計時，只當 kill） | ELGM 總時間 torch / RTMB louis（同核 8、9 空著）落在 0.3 到 0.7。尖峰記憶體 torch ≤ RTMB | 比值 > 1，或 torch 尖峰 > RTMB 的 1.5 倍 |

- E5 的 2PL 3000 × 8：d = 16，預設是 5,057 點的 sparse 格點。研究組交件時還沒跑完，兩邊各跑一次估計要好幾個小時。
  torch 在這一案唯一的差別是 `torch_dispatch()` 回 NULL，所以改成兩個比較：ML（adaptive_ml 每一輪都會經過 dispatch），以及 `jaba_elgm(k = 1)`。
  這是對檢核組的修改，記在這裡。
- 門檻都用絕對差。log p(y) 約 −4845，所以 1e-8 的絕對差等於 2e-12 的相對差。
