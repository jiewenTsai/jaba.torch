# 純 torch GVAQ 對標論文：計畫與門檻（2026-12-09，跑之前寫定）

## 目標

用純 R torch（不載入 RTMB）實作論文的 GVAQ，在論文的模擬設計上重現論文表 1 的 GVAQ 結果。

- 估計法：[proto.R](../gvaq_torch/proto.R)，演算法同 `imps_poster_rtmb/R/gvaq_mgrm.R` 的 `fit_va(rule = "gvaq")`：
  一維 15 點 GH（在 eta = a·theta 上）、聯合 Newton、Schur 補數 SE、起點為各維總分標準化。
- 資料：[mgrm_dsl.R](mgrm_dsl.R) 的 `make_truth()`，題目參數和論文相同（seed 1000 + 情境編號）。
  受試者資料的種子用本研究自己的（20261209 起），所以和論文**不是同一批資料**，只能比統計量，不能逐次配對。
- 為什麼不用 `jaba_gvem()`：它目前不能估因素相關（`lkj_corr` 在 torch 路徑報錯），而且 SE 不是 Schur 補數（見審閱報告）。

## 對照對象

`imps_poster_rtmb/report/performance.csv` 中 `method = GVAQ_hand_start_sumscore`（sim_v3 fit_va）那幾列：
同一個估計法、同一個起點，只是引擎是 RTMB。另列 `GVAQ`（jaba_vi，從 Laplace ML 出發）作參考。

## 門檻

| 編號 | 主張 | 通過條件 | kill |
|---|---|---|---|
| C1 正確性 | torch 的梯度和箭頭形 Hessian 正確 | 小資料（N 30、K 2）上，梯度對中央差分最大相對差 ≤ 1e-6；Hessian（A、C、D 三塊）對梯度的中央差分最大絕對差 ≤ 1e-5 | 任一條不過 |
| C2 求積 | 15 點 GH 夠準 | 收斂點上 15 點和 41 點的 ELBO 相對差 ≤ 1e-6 | 不過 |
| P1 MAB | 和論文同估計法的 MAB 一致 | 每個情境 \|MAB_torch − MAB_paper\| ≤ 2·√(mcse_torch² + mcse_paper²) | 任一情境不過 |
| P2 涵蓋率 | SE 準 | 每個情境 a 的 95% 涵蓋率在 [.925, .975]（論文葉子 3a 的門檻） | 任一情境不過 |
| P3 失敗率 | 收斂行為一致 | 每個情境失敗率 ≤ 論文該列 + .05。失敗定義同論文：maxgrad ≥ 1e-3，或 Schur 補數最小特徵值 ≤ 1e-8 × 最大特徵值 | 任一情境不過 |

時間只報告，不設門檻（機器共用，論文也沒報告時間）。

## 執行

- 環境：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`、`ulimit -v 16000000`、`taskset` 綁核、最多 6 個工作者、不用核 9。
- 先跑前導（C1、C2，加上 K 2 和 K 4 各一份資料量時間），再依時間決定每個情境的重複次數（目標 100，同論文）。
