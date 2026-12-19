# 加速 MML 的 Hessian：(a) 自動微分、K 512（現況） (b) 梯度的前向差分、K 512 (c)(d) 自動微分、節點較少
# 用法：Rscript bench/hess_speed.R <lumos library> <d> <N>   環境變數 THREADS
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp")) source(sprintf("R/%s.R", f))
threads <- as.integer(Sys.getenv("THREADS", "1"))
torch_set_num_threads(threads)
d <- as.integer(a[2])
n <- as.integer(a[3])
per <- 5L
set.seed(20261219)
j <- per * d
dim_of <- rep(seq_len(d), each = per)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 2)), 2, rnorm(j)))), n)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
eng <- function(K) advb_engine_cpp(lj, data, d, advb_nodes(d, "iwae", K = K, M = 1L, per_unit = n, kind = "halton"), par0, chunk = 500L, threads = threads)
tm <- function(expr) {
  t0 <- proc.time()[[3]]
  v <- expr
  list(v = v, t = proc.time()[[3]] - t0)
}
mml <- eng(512L)
fit <- advb_optim_cpp(mml, par0)
# 從最佳點挪開一點，像一步之前的點
x0 <- advb_pack(fit$par)
h0 <- tm(as.matrix(mml$hess(fit$par)))
se0 <- sqrt(diag(solve(h0$v)))
set.seed(5)
x <- x0 + 0.3 * se0 * sign(rnorm(length(x0)))
p <- advb_unpack(x, fit$par)
g <- mml$eval(p)$g
ref <- tm(as.matrix(mml$hess(p)))
x_ref <- x - solve(ref$v, g)
se_ref <- sqrt(diag(solve(ref$v)))
cat(sprintf("HESS d %d N %d threads %d, %d parameters | one gradient %.2f s\n", d, n, threads, length(x), tm(mml$eval(p))$t))
show <- function(name, H, t) cat(sprintf("    %-34s %6.1f s | se max rel diff %.4f | the step lands %.4f SE from the reference step, %.4f SE from the fit\n", name, t, max(abs(sqrt(diag(solve(H))) / se_ref - 1)),
  max(abs(x - solve(H, g) - x_ref) / se0), max(abs(x - solve(H, g) - x0) / se0)))
show("automatic differentiation, K 512", ref$v, ref$t)
fd <- tm({
  H <- vapply(seq_along(x), \(i) (mml$eval(advb_unpack(x + replace(numeric(length(x)), i, 1e-4), fit$par))$g - g) / 1e-4, numeric(length(x)))
  0.5 * (H + t(H))
})
show("forward differences of the gradient", fd$v, fd$t)
for (K in c(128L, 64L, 32L)) {
  e <- eng(K)
  r <- tm(as.matrix(e$hess(p)))
  show(sprintf("automatic differentiation, K %d", K), r$v, r$t)
}
