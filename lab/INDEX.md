# lab/ 索引

資料夾的結構照 jaba 對話的暫存區原樣搬過來，腳本裡的路徑已經改成這個資料夾。重跑前先看 README 的「環境」。

| 資料夾 | 內容 | 紀錄 | 主要檔案 |
|---|---|---|---|
| `research/jax/` | RTMB louis 匯出資料、中心、參考值（400 × 10），JAX 版 louis | E42 | `r_head.R`（建 TPPCM 資料與模式，NP、NI 環境變數）、`r_export.R`（匯出）、`louis_jax.py`、`jax_ceiling.md` |
| `research/anvl/` | R torch 手寫 louis、anvl 版、float32 對 float64 | E43、E47 | `louis_torch.R`、`louis_anvl.R`、`torch_dtype.R`、`anvl_torch_ceiling.md`。anvl 要重裝才能跑 |
| `research/vec/` | logspace_add 的成本、torch 每運算開銷 | E46 | `torch_opcost.R`、`research_review.md`、`colored.R` |
| `research/s2/` | jaba 產生的程式在 torch 上跑、golden 與 books 掃描 | E50 | `jaba_torch.R`、`louis_auto.R`、`louis_torch_hand.R`、`s2_report.md`、`scan_golden.csv`、`scan_books.csv` |
| `research/audit/` | Laplace 層結構清點 | E51 | `audit_report.md`、`audit.csv`、`counts.txt`、`probe.R` |
| `s1/` | N 2000 × J 20：RTMB 對 torch、4 個行程、分批 | E49、E53 | `run_s1.sh`、`louis_torch_s1.R`、`louis_torch_chunk.R`、`run_chunk.sh`。資料與參考值在 `s1/big/`（data.csv、centre.csv、gh.csv、r_ref.csv、psi_p0.csv、psi_p1.csv） |
| `mem/` | RTMB louis 各磁帶的記憶體 | E52 | `mem_tail.R`、`run_mem.sh`、`mem_*.log` |
| `jaba_torch/` | T1 原型：torch 版 louis 接到 jaba_ml | 尚未記錄 | `jt_core.R`（torch 密度與求值器、分批）、`jt_louis.R`（louis 物件、`jt_install()`）、`jt_load.R`、`t1_check.R`、`t1_ml.R`、`dbg_inner.R`（沒跑過）、`probe_special*.R`、`jt_needs.R` 與 `jt_needs.txt` |

重跑 T1 的例子：

```bash
cd lab/jaba_torch
taskset -c 8 bash run.sh t1_check.R ../s1/big 8 1 big_c8          # 2000 × 20 固定中心 fn、gr 對 RTMB
taskset -c 8 bash run.sh t1_ml.R torch 400 10 4 1 small_torch     # 整個 jaba ML，torch 版
taskset -c 8 bash run.sh t1_ml.R rtmb 400 10 4 1 small_rtmb       # 同上，RTMB 對照
```

注意：
- `jaba_torch/` 的程式是子代理寫的，被停下時還在追內層 Newton 的步數問題，沒有經過審查。
- `ml_small_torch_trace.log` 是空的，沒有搬。
