# Hessian（全部節點）在多執行緒下的時間：4 維 N 1000，K 固定
# 用法：Rscript bench/hess_threads.R <lumos library> <K> <threads> [N] [d]
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
K <- as.integer(a[2])
thr <- as.integer(a[3])
n <- if (length(a) >= 4L) as.integer(a[4]) else 1000L
d <- if (length(a) >= 5L) as.integer(a[5]) else 4L
ck <- if (length(a) >= 6L) as.integer(a[6]) else 125L
set.seed(2)
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
at <- runif(j, 0.8, 1.8)
bt <- rnorm(j)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(at), 2, bt))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
})
now <- function() proc.time()[[3]]
tm <- new.env()
tm$ev <- numeric()
cb <- advb_callback("clock", on_fit_begin = \(ctx) tm$begin <- now(), on_eval_end = \(ctx) tm$ev <- c(tm$ev, now()), on_fit_end = \(ctx) tm$end <- now())
f <- gen |> advb_setup(d = d, K = K) |> advb_fit(list(y = y), se = TRUE, chunk = ck, threads = thr, callbacks = list(cb))
cat(sprintf("HT chunk %d | d %d N %d K %d threads %d | fit %.1f s in %d evals | hessian %.1f s | parameters %d | value %.4f | se[1] %.5f\n", ck, d, n, K, thr, tail(tm$ev, 1) - tm$begin, length(tm$ev), tm$end - tail(tm$ev, 1), length(f$se), f$value, f$se[1]))
