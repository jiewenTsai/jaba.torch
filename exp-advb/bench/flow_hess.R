# 流程層整段的時間：hessian = "exact" 對 "fixed"，解的 MML 與 IWVI（一步到 MLE）各一次。threads 自動
# 用法：Rscript bench/flow_hess.R <lumos library> <d> <N>
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
d <- as.integer(a[2])
n <- as.integer(a[3])
set.seed(20261219)
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 2)), 2, rnorm(j)))), n)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
model <- list(d = d, par = list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j))), data = list(y = advb_t(y)),
  lj = function(par, u, dat) {
    eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
  })
run <- function(...) {
  t0 <- proc.time()[[3]]
  f <- model |> advb_setup(...) |> advb_fit(se = TRUE)
  list(f = f, t = proc.time()[[3]] - t0, se = sqrt(diag(f$vcov)))
}
for (kind in c("solved", "iwvi")) {
  r <- lapply(c("exact", "fixed"), \(h) if (kind == "solved") run(hessian = h) else run(embedding = "learned", objective = "iwae", K = 16L, hessian = h))
  cat(sprintf("FH d %d N %d %s | total: exact %.1f s, fixed %.1f s | recorded %s, %s | estimates max diff %.2e SE | se max (median) rel diff %.4f (%.4f)\n", d, n, kind, r[[1]]$t, r[[2]]$t,
    r[[1]]$f$records$hessian, r[[2]]$f$records$hessian, max(abs(advb_pack(r[[1]]$f$par) - advb_pack(r[[2]]$f$par)) / r[[1]]$se), max(abs(r[[2]]$se / r[[1]]$se - 1)), median(abs(r[[2]]$se / r[[1]]$se - 1))))
}
