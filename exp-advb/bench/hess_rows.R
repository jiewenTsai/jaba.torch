# 估量：Hessian 改用「節點固定、逐列」的算法能快多少、差多少。不改 C++，借 ψ 層現成的逐列路徑：
# 把 a（自然尺度，線性）與 b 當成 ψ，eval() 內層的 Newton 就是對 MML 的 Newton，回傳的 H 是逐列算的 Hessian
# 用法：Rscript bench/hess_rows.R <lumos library> <K> <threads> [N] [d]
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
K <- as.integer(a[2])
thr <- as.integer(a[3])
n <- if (length(a) >= 4L) as.integer(a[4]) else 1000L
d <- if (length(a) >= 5L) as.integer(a[5]) else 4L
set.seed(2)
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
at <- runif(j, 0.8, 1.8)
bt <- rnorm(j)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(at), 2, bt))), n)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a - par$b + 0 * par$z0
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
}
data <- list(y = advb_t(y))
par <- list(z0 = advb_t(0), a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
nd <- advb_nodes(d, "iwae", K = K, M = 1L, seed = 1L, per_unit = n, kind = "halton")
nd$objective <- "mml"
now <- function() proc.time()[[3]]
e0 <- advb_engine_cpp(lj, data, d, nd, par, chunk = 125L, threads = thr)
t0 <- now()
fit <- advb_optim_cpp(e0, par)
t1 <- now()
H <- as.matrix(e0$hess(fit$par))[-1L, -1L]
t2 <- now()
cat(sprintf("HR d %d N %d K %d threads %d | L-BFGS fit %.1f s (%d evals) | outer-parameter Hessian (now in use) %.1f s\n", d, n, K, thr, t1 - t0, fit$counts[[1]], t2 - t1))
se <- \(H) sqrt(diag(solve(H)))
for (rows in c(TRUE, FALSE)) {
  e <- advb_engine_cpp(lj, data, d, nd, par, psi = c("a", "b"), chunk = 125L, threads = thr, rows = rows)
  t0 <- now()
  r <- e$eval(fit$par, grad = FALSE)
  t1 <- now()
  r2 <- e$eval(r$par, grad = FALSE)
  t2 <- now()
  Hr <- as.matrix(r2$H)
  cat(sprintf("HR psi path, rows %s | first call %.2f s (%d inner, with recording) | f, g and H once more %.2f s (%d inner) | moved %.2e | se rel diff against the Hessian in use: max %.4f median %.4f\n", rows, t1 - t0, r$inner_iter, t2 - t1, r2$inner_iter,
    max(abs(advb_pack(r2$par[c("a", "b")]) - advb_pack(fit$par[c("a", "b")])) * sqrt(diag(H))), max(abs(se(Hr) / se(H) - 1)), median(abs(se(Hr) / se(H) - 1))))
}
# 參考：同一組估計值上，8 倍節點、全程帶圖的 Hessian
nd8 <- advb_nodes(d, "iwae", K = 8L * K, M = 1L, seed = 1L, per_unit = n, kind = "halton")
nd8$objective <- "mml"
t0 <- now()
H8 <- as.matrix(advb_engine_cpp(lj, data, d, nd8, par, chunk = 32L, threads = thr)$hess(fit$par))[-1L, -1L]
cat(sprintf("HR reference K %d: %.1f s | se rel diff against it, max (median): Hessian in use %.4f (%.4f)", 8L * K, now() - t0, max(abs(se(H) / se(H8) - 1)), median(abs(se(H) / se(H8) - 1))))
e <- advb_engine_cpp(lj, data, d, nd, par, psi = c("a", "b"), chunk = 125L, threads = thr, rows = TRUE)
Hr <- as.matrix(e$eval(fit$par, grad = FALSE)$H)
cat(sprintf(" | rows %.4f (%.4f)\n", max(abs(se(Hr) / se(H8) - 1)), median(abs(se(Hr) / se(H8) - 1))))
