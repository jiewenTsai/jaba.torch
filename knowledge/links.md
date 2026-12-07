# 相關連結與文獻

## C2N 筆記（Notion）
- [jaba 結構化 Laplace 續篇：louis 加速、工程線與研究線對抗、torch 第二後端評估 (E34–E53)](https://app.notion.com/p/42fb14bcb6428175801cd61387355f4d)：torch 路線的完整脈絡在第 3 節和 D09、D10。
- [jaba 調整版 ELGM 的中層：結構化 Laplace（Louis Hessian ＋ adjoint 梯度）原型實驗紀錄](https://app.notion.com/p/42eb14bcb64281068d4af2d5e651c156)：louis 的數學（Louis 恆等式、伴隨梯度、t1 到 t4 項）。
- [jaba 定位：IR 與外層引擎兩個核心、不閉源、不換 AD 函式庫](https://app.notion.com/p/42db14bcb642815d98c2d550231a07c3)（2026-12-05）。這篇的「不換 AD 函式庫」是 jaba 本身的立場，jaba.torch 分開做，和它不衝突。

## jaba 的相關 commit（分支 louis-engine）
- 018fffd：torch 後端設計筆記（這個資料夾的 `design/backend-torch_jaba-018fffd.md`）。
- d2dffc5：logit_pick 改用減平均的 log-sum-exp（E48）。
- 02d8fbf：louis 的 ELGM 節點用後驗動差（E40）。

## 文獻
- Golding (2019). greta: simple and scalable statistical modelling in R. JOSS. [doi:10.21105/joss.01601](https://doi.org/10.21105/joss.01601)。R 介面加 TensorFlow 後端，最接近的前例。Crossref 核對過。
- Bingham et al. (2019). Pyro: Deep universal probabilistic programming. JMLR。PyTorch 上的機率程式語言。Crossref 沒有 DOI，未核對。
- Bell & Kristensen (2021). [arXiv:2111.05207](https://doi.org/10.48550/arXiv.2111.05207)。TMBad 的稀疏 Jacobian，每個輸出各掃一次子圖、沒有著色（第 8 頁）。解釋了 RTMB louis 的磁帶成本。
- Louis (1982, JRSS B)：觀測資訊恆等式，用來組 Hessian。未重新核對。
- Margossian et al. (2020, NeurIPS)：Laplace 近似的伴隨梯度。未重新核對。
- Rabe-Hesketh, Skrondal & Pickles (2005). J Econometrics. [doi:10.1016/j.jeconom.2004.08.017](https://doi.org/10.1016/j.jeconom.2004.08.017)。適應求積的中心更新，jaba 的動差中心依據。Crossref 核對過。

## C2N 筆記（2026-12-08 補）

- 第二天（TE37–TE48、TD38–TD43、TL07–TL09）：https://app.notion.com/p/42fb14bcb64281349bd8e3b4ebea9042
- 線索總表、Schur 消去、上游 PR（TE49、TD44–TD46）：https://app.notion.com/p/42fb14bcb64281509d7ce952b96bcff5
