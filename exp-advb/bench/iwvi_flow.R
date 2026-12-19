# 流程層的 IWVI（Laplace 起點、IWVI、一步到 MLE、Hessian 用較少節點）對解的 MML（擬合加 Hessian）
# 用法：Rscript bench/iwvi_flow.R <lumos library> <d> <N> <批次> <步數>   環境變數 THREADS
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
threads <- as.integer(Sys.getenv("THREADS", "1"))
torch_set_num_threads(threads)
d <- as.integer(a[2])
n <- as.integer(a[3])
per <- 5L
set.seed(20261219)
j <- per * d
dim_of <- rep(seq_len(d), each = per)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 2)), 2, rnorm(j)))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
load_t <- advb_t(load)
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
model <- list(lj = lj, par = par0, data = list(y = advb_t(y)), d = d)
tm <- function(expr) {
  t0 <- proc.time()[[3]]
  v <- expr
  list(v = v, t = proc.time()[[3]] - t0)
}
rss <- function() as.numeric(sub("\\D+(\\d+).*", "\\1", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1024^2
fits <- lapply(1:2, \(seed) tm(model |> advb_setup(embedding = "learned", objective = "iwae", K = 16L, seed = seed, iwvi = list(batch = as.integer(a[4]), steps = as.integer(a[5]))) |> advb_fit(chunk = 500L, threads = threads)))
m1 <- rss()
mml <- advb_engine_cpp(lj, model$data, d, advb_nodes(d, "iwae", K = 512L, M = 1L, per_unit = n, kind = "halton", seed = 1L), par0, chunk = 500L, threads = threads)
ref <- tm(advb_optim_cpp(mml, par0))
hs <- tm(as.matrix(mml$hess(ref$v$par)))
se <- sqrt(diag(solve(hs$v)))
cat(sprintf("IWVIFLOW d %d N %d threads %d | solved MML (halton K 512): fit %.1f s, Hessian %.1f s, total %.1f s\n", d, n, threads, ref$t, hs$t, ref$t + hs$t))
for (s in 1:2) {
  f <- fits[[s]]$v
  r <- f$records$iwvi
  cat(sprintf("    seed %d | total %.1f s (%.2f times the solved total) | %.4f SE from the solved fit | se max rel diff %.4f | moved %s SE, left %.4f | value %.4f against %.4f | backend %s | peak %.2f GB\n", s, fits[[s]]$t, fits[[s]]$t / (ref$t + hs$t),
    max(abs(advb_pack(f$par) - advb_pack(ref$v$par)) / se), max(abs(f$se / se - 1)), paste(sprintf("%.3f", r$moved), collapse = ", "), r$left, f$value, ref$v$value, f$backend, m1))
}
