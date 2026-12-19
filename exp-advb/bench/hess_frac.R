# Hessian 用較少節點時標準誤差多少：4 維，N 400 與 N 1000。對照是同一個 K 用全部節點，以及 7 點格點
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
mk <- function(n, d, per, seed) {
  set.seed(seed)
  j <- per * d
  dim_of <- rep(seq_len(d), each = per)
  a <- runif(j, 0.8, 1.8)
  b <- rnorm(j)
  list(y = matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(a), 2, b))), n), load = outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
}
gen_of <- function(load) nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(nrow(load)))
  self$b <- nn_parameter(torch_zeros(nrow(load)))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
})
for (n in c(400L, 1000L)) {
  s <- mk(n, 4L, 5L, 2L)
  g <- gen_of(s$load) |> advb_setup(d = 4L, points = 7L) |> advb_fit(list(y = s$y), se = TRUE)
  for (K in c(512L, 1024L)) for (seed in 1:2) {
    full <- NULL
    for (fr in c(1, 0.5, 0.25, 0.125)) {
      t0 <- proc.time()[[3]]
      f <- gen_of(s$load) |> advb_setup(d = 4L, K = K, hess_frac = fr, seed = seed) |> advb_fit(list(y = s$y), se = TRUE)
      if (fr == 1) full <- f
      cat(sprintf("N %d K %d seed %d | hessian nodes %4d | se rel diff: against all nodes max %.4f median %.4f | against grid max %.4f median %.4f | est against grid %.4f SE | %.1f s\n", n, K, seed, f$records$k_hess,
        max(abs(f$se / full$se - 1)), median(abs(f$se / full$se - 1)), max(abs(f$se / g$se - 1)), median(abs(f$se / g$se - 1)), max(abs(advb_pack(f$par) - advb_pack(g$par)) / g$se), proc.time()[[3]] - t0))
    }
  }
}
