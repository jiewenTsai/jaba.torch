# 小批次量測：rasch（15 題，1 維，每維 10 點），時間與記憶體對 N
# 用法：Rscript bench/scale.R <N> <r|tape> <chunk> <lumos 的 library>
args <- commandArgs(TRUE)
n <- as.integer(args[1])
backend <- args[2]
chunk <- as.integer(args[3])
if (!is.na(args[4])) .libPaths(c(args[4], .libPaths()))
source("R/engine.R")
source("R/tape.R")
torch_set_num_threads(1L)
rss <- function(key = "VmRSS") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
j <- 15L
set.seed(1)
b <- rnorm(j, 0.3, 0.8)
y <- matrix(rbinom(n * j, 1, plogis(outer(rnorm(n, 0, 1.2), b, "-"))), n)
lj <- function(par, u, dat) {
  eta <- par$ls$exp() * u - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
data <- list(y = advb_t(y))
rm(y)
par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(0))
m0 <- rss()
f <- if (backend == "tape") advb_tape_lj(lj, par0, data, 1L) else lj
eng <- advb_engine(f, data, n, 1L, advb_nodes(1L, "mml", points = 10L), chunk = chunk)
t0 <- proc.time()[[3]]
fit <- advb_optim(eng, par0)
t_fit <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
se <- advb_se(eng, fit$par)
t_se <- proc.time()[[3]] - t0
invisible(gc())
cat(sprintf("N %d | %s (%s) | chunk %d | fit %.1f s (%d evals) | se %.1f s | conv %d | obj %.4f | sigma %.4f (se of log %.4f) | max |b - true| %.4f | GB: after data %.3f, end %.3f, peak %.3f\n",
  n, backend, if (is.null(attr(f, "backend"))) "r" else attr(f, "backend"), chunk, t_fit, fit$counts[[1]], t_se, fit$convergence, fit$value, exp(as.numeric(fit$par$ls)), se$se[j + 1L],
  max(abs(as.numeric(fit$par$b) - b)), m0, rss(), rss("VmHWM")))
