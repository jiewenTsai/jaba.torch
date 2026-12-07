# 任務 N 第 2 點：fork 卡死的獨立重現。只開一個子行程（mcparallel），整支用 timeout 包，exit 124 = 卡死。
# 用法：Rscript fork_repro.R <parent: none|fwd|grad> <child: fwd|grad> <parent_threads> [interop1]
library(torch)
a <- commandArgs(TRUE)
if (length(a) >= 4 && a[4] == "interop1") torch_set_num_interop_threads(1L)
torch_set_num_threads(as.integer(a[3]))
mk <- function() torch_randn(c(60, 60), dtype = torch_float64(), requires_grad = TRUE)
if (a[1] == "fwd") {
  y <- torch_matmul(mk(), mk())$sum()
} else if (a[1] == "grad") {
  x <- mk()
  (torch_logsumexp(torch_matmul(x, x), dim = 2L)$sum())$backward()
}
cat("parent", a[1], "threads", torch_get_num_threads(), "\n")
job <- parallel::mcparallel({
  torch_set_num_threads(1L)
  b <- mk()
  if (a[2] == "grad") {
    g <- autograd_grad(torch_logsumexp(torch_matmul(b, b), dim = 2L)$sum(), list(b))[[1]]
    as.numeric(g$sum())
  } else as.numeric(torch_matmul(b, b)$sum())
})
r <- parallel::mccollect(job)
cat("child", a[2], "returned", class(r[[1]])[1], if (inherits(r[[1]], "try-error")) as.character(r[[1]]) else "", "\n")
