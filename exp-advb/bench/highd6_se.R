# 6 維種子 2 的標準誤差 5.3% 是哪裡來的：同一個 K 1024，Hessian 節點 256、512、1024，對 bench/highd6.R 存下的參考
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
d <- 6L
n <- 1000L
set.seed(20261219)
per <- 5L
j <- per * d
dim_of <- rep(seq_len(d), each = per)
a_true <- runif(j, 0.8, 2)
b_true <- rnorm(j)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(a_true), 2, b_true))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
})
ref <- readRDS("out/highd6_N1000.rds")$ref
for (fr in c(0.25, 0.5, 1)) {
  f <- suppressWarnings(gen |> advb_setup(d = d, K = 1024L, seed = 2L, hess_frac = fr) |> advb_fit(list(y = y), se = TRUE, chunk = 100L))
  r <- abs(f$se / ref$se - 1)
  cat(sprintf("d 6 seed 2 K 1024 | hessian nodes %d | est max diff %.4f SE | se rel diff max %.4f (parameter %d, se %.4f against %.4f) median %.4f\n", f$records$k_hess, max(abs(advb_pack(f$par) - unlist(ref$par)) / ref$se), max(r), which.max(r), f$se[which.max(r)], ref$se[which.max(r)], median(r)))
}
