# 共用隨機節點的誤差會不會隨 N 變大（以 SE 為單位），以及換成低差異序列（Halton 加隨機平移）有沒有幫助
# 用法：Rscript bench/highd_n.R <有 wm 版 lumos 的 library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
d <- 2L
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
halton <- function(n, d, seed) {
  set.seed(seed)
  primes <- c(2, 3, 5, 7, 11, 13)[seq_len(d)]
  u <- vapply(primes, \(b) {
    i <- seq_len(n)
    f <- 1
    r <- numeric(n)
    while (any(i > 0)) {
      f <- f / b
      r <- r + f * (i %% b)
      i <- i %/% b
    }
    (r + runif(1)) %% 1
  }, numeric(n))
  qnorm(pmin(pmax(u, 1e-12), 1 - 1e-12))
}
# kind：rnorm 或 halton。M 組 × K 個
nodes_of <- function(kind, K, M, seed) {
  nd <- advb_nodes(d, "iwae", K = K, M = M, seed = seed)
  if (kind == "halton") {
    zz <- halton(M * K, d, seed)
    zz <- zz[sample.int(M * K), , drop = FALSE]
    nd$z <- advb_t(array(zz, c(M, K, d)))
    nd$logw <- advb_t(matrix(-log(K) - log_phi(zz), M, K))
  }
  nd
}
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
arms <- list(c(K = 1, M = 64), c(K = 16, M = 16), c(K = 256, M = 1))
out <- NULL
for (n in c(500L, 2000L, 8000L)) {
  set.seed(20261218)
  a <- runif(j, 0.8, 2)
  b <- rnorm(j, 0, 1)
  th <- matrix(rnorm(n * d), n)
  data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)))
  ref_eng <- advb_engine_cpp(lj, data, d, advb_nodes(d, "mml", points = 15L), par0, chunk = 500L)
  ref <- advb_optim_cpp(ref_eng, par0)
  se <- sqrt(diag(solve(as.matrix(ref_eng$hess(ref$par)))))
  for (arm in arms) for (kind in c("rnorm", "halton")) for (seed in 1:4) {
    t0 <- proc.time()[[3]]
    fit <- tryCatch(advb_optim_cpp(advb_engine_cpp(lj, data, d, nodes_of(kind, arm[["K"]], arm[["M"]], seed), par0, chunk = 500L), par0), error = \(e) NULL)
    dd <- if (is.null(fit)) NA_real_ else (advb_pack(fit$par) - advb_pack(ref$par)) / se
    out <- rbind(out, data.frame(n = n, K = arm[["K"]], M = arm[["M"]], kind = kind, seed = seed, max = max(abs(dd)), rms = sqrt(mean(dd^2)), time = proc.time()[[3]] - t0))
  }
  cat("done N", n, "\n")
  saveRDS(out, "out/highd_n.rds")
}
saveRDS(out, "out/highd_n.rds")
cat("failed fits:", sum(is.na(out$max)), "\n")
print(out[is.na(out$max), 1:5], row.names = FALSE)
agg <- aggregate(cbind(max, rms, time) ~ n + kind + K + M, out, mean)
print(agg[order(agg$K, agg$kind, agg$n), ], digits = 3, row.names = FALSE)
