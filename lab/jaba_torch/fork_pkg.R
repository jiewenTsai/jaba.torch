# TD12：套件內 torch 物件的 fork 測試。用法：Rscript fork_pkg.R <wrap: 1 = 子行程先設 1 執行緒> <父行程執行緒> <mc.preschedule 0|1>
# 在 jaba.torch 根目錄跑（load_all(".")）
t0 <- proc.time()[[3]]
tm <- function(...) cat(sprintf("[%.1f s] ", proc.time()[[3]] - t0), ..., "\n")
suppressMessages(pkgload::load_all(".", quiet = TRUE)); tm("loaded")
source("tests/testthat/helper-torch.R")
a <- commandArgs(TRUE)
m <- jaba(tppcm_model(), tppcm_data(100, 5))
o <- dispatch_obj(m, "torch", torch = list(chunks = 2, threads = as.integer(a[2]))); tm("obj, threads", torch::torch_get_num_threads())
p <- o$par
f0 <- vapply(1:4, \(i) o$fn(p + 0.01 * i), numeric(1)); tm("f0")
f <- function(i) { cat("child", i, Sys.getpid(), "start\n"); r <- o$fn(p + 0.01 * i); cat("child", i, "done\n"); r }
g <- if (a[1] == "1") (function(i) { torch::torch_set_num_threads(1L); f(i) }) else f
res <- parallel::mclapply(1:4, g, mc.cores = 2, mc.preschedule = a[3] == "1")
tm("collected", max(abs(unlist(res) - f0)))
