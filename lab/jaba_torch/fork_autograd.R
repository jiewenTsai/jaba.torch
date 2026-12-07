# TD12：fork 卡死的真正條件。父行程 1 個執行緒；父、子各做 fwd（matmul）或 grad（autograd_grad），30 秒逾時（exit 124 = 卡死）
# 用法：Rscript fork_autograd.R <parent: fwd|grad> <child: fwd|grad>
library(torch)
a <- commandArgs(TRUE)
torch_set_num_threads(1L)
x <- torch_randn(c(50, 50), dtype = torch_float64(), requires_grad = TRUE)
if (a[1] == "grad") g <- autograd_grad(torch_logsumexp(torch_matmul(x, x), dim = 2L)$sum(), list(x))[[1]] else y <- torch_matmul(x, x)
cat("parent did", a[1], "\n")
work <- function(i) {
  b <- torch_randn(c(50, 50), dtype = torch_float64(), requires_grad = TRUE)
  if (a[2] == "grad") as.numeric(autograd_grad(torch_logsumexp(torch_matmul(b, b), dim = 2L)$sum(), list(b))[[1]]$sum())
  else as.numeric(torch_matmul(b, b)$sum())
}
res <- parallel::mclapply(1:4, work, mc.cores = 2)
cat("child did", a[2], ": ok", length(unlist(res)), "\n")
