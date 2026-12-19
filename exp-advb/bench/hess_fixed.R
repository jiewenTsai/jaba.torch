# 外層參數的 Hessian：一般算法（每個參數一趟）對「節點固定、逐列」（lumos 副本的 "hess_fixed" 模式）
# 模式：d 維 2PL，每維 5 題。scale = "log"：鑑別度是 exp(la)（非線性轉換），"nat"：自然尺度
# 用法：Rscript bench/hess_fixed.R <lumos library> <K> <threads> [N] [d] [scale] [ref 倍數，0 = 不算參考]
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
K <- as.integer(a[2])
thr <- as.integer(a[3])
n <- if (length(a) >= 4L) as.integer(a[4]) else 1000L
d <- if (length(a) >= 5L) as.integer(a[5]) else 4L
scale <- if (length(a) >= 6L) a[6] else "log"
ref <- if (length(a) >= 7L) as.integer(a[7]) else 8L
set.seed(2)
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
at <- runif(j, 0.8, 1.8)
bt <- rnorm(j)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(at), 2, bt))), n)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  disc <- if (scale == "log") par$a$exp() else par$a
  eta <- torch_matmul(u, load_t$t()) * disc - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
}
data <- list(y = advb_t(y))
par <- list(a = advb_t(rep(if (scale == "log") 0 else 1, j)), b = advb_t(rep(0, j)))
mk <- function(K) {
  nd <- advb_nodes(d, "iwae", K = K, M = 1L, seed = 1L, per_unit = n, kind = "halton")
  nd$objective <- "mml"
  nd
}
now <- function() proc.time()[[3]]
e <- advb_engine_cpp(lj, data, d, mk(K), par, chunk = ceiling(n / thr), threads = thr)
t0 <- now()
fit <- advb_optim_cpp(e, par)
t1 <- now()
H <- as.matrix(e$hess(fit$par))
t2 <- now()
Hf <- as.matrix(e$hess(fit$par, fixed = TRUE))
t3 <- now()
Hf2 <- as.matrix(e$hess(fit$par, fixed = TRUE))
t4 <- now()
se <- \(H) sqrt(diag(solve(H)))
rel <- \(x, y) sprintf("%.4f (%.4f)", max(abs(x / y - 1)), median(abs(x / y - 1)))
cat(sprintf("HF d %d N %d K %d threads %d scale %s | fit %.1f s (%d evals) | Hessian: general %.2f s, fixed first call %.2f s, again %.2f s | H max abs rel diff %.2e | se fixed vs general, max (median): %s\n",
  d, n, K, thr, scale, t1 - t0, fit$counts[[1]], t2 - t1, t3 - t2, t4 - t3, max(abs(Hf - H)) / max(abs(H)), rel(se(Hf), se(H))))
if (ref > 0L) {
  t0 <- now()
  e8 <- advb_engine_cpp(lj, data, d, mk(ref * K), par, chunk = 32L, threads = thr)
  H8 <- as.matrix(e8$hess(fit$par))
  t1 <- now()
  H8f <- as.matrix(e8$hess(fit$par, fixed = TRUE))
  cat(sprintf("HF reference K %d: general %.1f s, fixed %.1f s | se against the general reference, max (median): general %s | fixed %s | fixed at K %d %s\n",
    ref * K, t1 - t0, now() - t1, rel(se(H), se(H8)), rel(se(Hf), se(H8)), ref * K, rel(se(H8f), se(H8))))
}
