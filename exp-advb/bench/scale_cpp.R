# 小批次量測，C++ 引擎：rasch（15 題，1 維，每維 10 點）
# 用法：Rscript bench/scale_cpp.R <N> <fixed|psi> <chunk> <threads> <有 lumos 副本的 library>
# fixed：b 是固定參數。psi：b ~ N(mu, sigma_b²) 放在 ψ 層，用 Laplace 積掉
args <- commandArgs(TRUE)
n <- as.integer(args[1])
kind <- args[2]
chunk <- as.integer(args[3])
threads <- as.integer(args[4])
.libPaths(c(args[5], .libPaths()))
source("R/engine.R")
source("R/cpp.R")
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
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$lb$exp())$pow(2) - par$lb - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y))
rm(y)
m0 <- rss()
nodes <- advb_nodes(1L, "mml", points = 10L)
t0 <- proc.time()[[3]]
if (kind == "psi") {
  par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(0), mu = advb_t(0), lb = advb_t(0))
  eng <- advb_engine_cpp(lj, data, 1L, nodes, par0, psi = "b", chunk = chunk, prior = prior, threads = threads)
} else {
  par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(0))
  eng <- advb_engine_cpp(lj, data, 1L, nodes, par0, chunk = chunk, threads = threads)
}
t_build <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fit <- advb_optim_cpp(eng, par0)
t_fit <- proc.time()[[3]] - t0
t_se <- NA
if (kind == "fixed") {
  t0 <- proc.time()[[3]]
  se <- sqrt(diag(solve(as.matrix(eng$hess(fit$par)))))
  t_se <- proc.time()[[3]] - t0
}
invisible(gc())
cat(sprintf("N %d | cpp %s | chunk %d | threads %d | build %.1f s | fit %.1f s (%d evals) | se %.1f s | conv %d | obj %.4f | sigma %.4f | max |b - true| %.4f | GB: after data %.3f, end %.3f, peak %.3f\n",
  n, kind, chunk, threads, t_build, t_fit, fit$counts[[1]], t_se, fit$convergence, fit$value, exp(as.numeric(fit$par$ls)), max(abs(as.numeric(fit$par$b) - b)), m0, rss(), rss("VmHWM")))
