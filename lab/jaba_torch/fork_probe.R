# TD05 第 5 條：已經初始化 libtorch（並做過運算）的行程被 mclapply fork，子行程的 torch 運算會不會卡住。
# 用法：Rscript fork_probe.R <parent_threads> <child_threads|keep>
# 每個子行程做 matmul、autograd、logsumexp；整體用 timeout 包，60 秒沒完成就算卡住
library(torch)
library(parallel)
args <- commandArgs(trailingOnly = TRUE)
p_thr <- as.integer(args[1])
c_thr <- args[2]
torch_set_num_threads(p_thr)
x <- torch_randn(c(800, 800), dtype = torch_float64())
y <- torch_matmul(x, x)
cat(sprintf("parent: threads %d, sum %.4f\n", torch_get_num_threads(), as.numeric(y$sum())))
work <- function(i) {
  if (c_thr != "keep") torch_set_num_threads(as.integer(c_thr))
  t0 <- proc.time()[[3]]
  a <- torch_randn(c(800, 800), dtype = torch_float64(), requires_grad = TRUE)
  b <- torch_logsumexp(torch_matmul(a, a), dim = 2L)$sum()
  g <- autograd_grad(b, list(a))[[1]]
  list(i = i, pid = Sys.getpid(), threads = torch_get_num_threads(), gsum = as.numeric(g$abs()$sum()),
    sec = proc.time()[[3]] - t0)
}
t0 <- proc.time()[[3]]
res <- mclapply(1:4, work, mc.cores = 2, mc.preschedule = FALSE)
cat(sprintf("mclapply done in %.2f s\n", proc.time()[[3]] - t0))
for (r in res) {
  if (inherits(r, "try-error")) cat("child error:", r, "\n") else
    cat(sprintf("child %d pid %d threads %d gsum %.3f sec %.2f\n", r$i, r$pid, r$threads, r$gsum, r$sec))
}
