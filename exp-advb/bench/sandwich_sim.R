# 三明治標準誤對不對：重複模擬，比較估計值的經驗標準差、三明治標準誤、Hessian 反矩陣的標準誤
# 用法：Rscript bench/sandwich_sim.R <lumos library> <目標：laplace 或 elbo> <重複次數>
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
obj <- a[2]
reps <- as.integer(a[3])
n <- 500L
j <- 6L
lj <- function(par, u, dat) {
  eta <- u * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
a_true <- c(0.8, 1.2, 1.6, 2.0, 1.0, 1.4)
b_true <- c(-1, -0.5, 0, 0.5, 1, 0)
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
nd <- advb_nodes(1L, obj, points = 5L)
est <- sw <- nv <- matrix(NA_real_, reps, 2L * j)
t0 <- proc.time()[[3]]
for (r in seq_len(reps)) {
  set.seed(1000L + r)
  data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(sweep(outer(rnorm(n), a_true), 2, b_true))), n)))
  res <- tryCatch({
    eng <- advb_engine_cpp(lj, data, 1L, nd, par0, chunk = 500L)
    fit <- advb_optim_cpp(eng, par0)
    s <- advb_sandwich(advb_engine(lj, data, n, 1L, nd, chunk = 500L), fit$par, eng$hess(fit$par))
    list(advb_pack(fit$par), s$se, s$se_naive)
  }, error = \(e) NULL)
  if (is.null(res)) next
  est[r, ] <- res[[1L]]
  sw[r, ] <- res[[2L]]
  nv[r, ] <- res[[3L]]
}
keep <- stats::complete.cases(est)
sd_emp <- apply(est[keep, ], 2L, sd)
out <- data.frame(par = c(paste0("log a", 1:j), paste0("b", 1:j)), bias = colMeans(est[keep, ]) - c(log(a_true), b_true), sd_emp = sd_emp,
  sandwich = colMeans(sw[keep, ]), naive = colMeans(nv[keep, ]))
out$ratio_sandwich <- out$sandwich / out$sd_emp
out$ratio_naive <- out$naive / out$sd_emp
print(out, digits = 3, row.names = FALSE)
cat(sprintf("objective %s | reps used %d of %d | mean ratio to the empirical sd: sandwich %.3f, naive %.3f | range sandwich %.3f to %.3f, naive %.3f to %.3f | %.0f s\n", obj, sum(keep), reps,
  mean(out$ratio_sandwich), mean(out$ratio_naive), min(out$ratio_sandwich), max(out$ratio_sandwich), min(out$ratio_naive), max(out$ratio_naive), proc.time()[[3]] - t0))
saveRDS(list(est = est, sw = sw, nv = nv, out = out), sprintf("out/sandwich_sim_%s.rds", obj))
