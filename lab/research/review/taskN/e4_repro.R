# 任務 N 第 3 點：torch 版 louis 的 fn、gr 是否逐位可重現；原因分拆。
# 用法：Rscript e4_repro.R <threads> <tag>；在 jaba.torch 根目錄跑
a <- commandArgs(TRUE)
thr <- as.integer(a[1])
suppressMessages(pkgload::load_all(".", quiet = TRUE))
source("tests/testthat/helper-torch.R")
library(torch)
# (1) 原語：同一組數字每次重新配置張量再求和，看結果有幾種
set.seed(1)
v <- rnorm(200003)
torch_set_num_threads(thr)
sums <- vapply(1:200, \(i) as.numeric(torch_tensor(v, dtype = torch_float64())$sum()), numeric(1))
dots <- vapply(1:200, \(i) {
  x <- torch_tensor(matrix(v[1:200000], 400), dtype = torch_float64())
  as.numeric(torch_matmul(x$t(), x)$sum())
}, numeric(1))
# (2) 物件：同一串外層點，fn 與 gr
m <- jaba(tppcm_model(), tppcm_data(200, 6))
o <- dispatch_obj(m, "torch", torch = list(chunks = 2, threads = thr))
p <- o$par
pts <- lapply(c(0, 0.02, -0.03, 0.05, 0, 0.02), \(d) p + d)
vals <- lapply(pts, \(q) list(fn = o$fn(q), gr = as.numeric(o$gr(q))))
# (3) 同一點、同一個起點：關掉暖啟動的影響，從同一個 ψ 解兩次（memo 清掉）
res <- list(threads = torch_get_num_threads(), n_sum = length(unique(sums)), sd_sum = sd(sums),
  n_dot = length(unique(dots)), sd_dot = sd(dots), vals = vals)
saveRDS(res, sprintf("lab/research/review/taskN/e4_%s.rds", a[2]))
cat(a[2], "threads", res$threads, "unique sums", res$n_sum, "unique matmul sums", res$n_dot, "\n")
cat(sprintf("%.17g\n", vapply(vals, `[[`, numeric(1), "fn")))
