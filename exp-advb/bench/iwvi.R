# IWVI：每個人學的對角常態 q，K 個節點的重要性加權下界，每步重抽，小批次，DReG 梯度，Adam，最後四分之一步取平均
# 之後用解的 MML 引擎（各自的 Halton 節點）往 MLE 走一步，Hessian 反矩陣當標準誤。另算每個人分數的外積當對照
# 用法：Rscript bench/iwvi.R <lumos library> <d> <N> <K> <批次大小> <步數>   環境變數 THREADS
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
threads <- as.integer(Sys.getenv("THREADS", "1"))
torch_set_num_threads(threads)
d <- as.integer(a[2])
n <- as.integer(a[3])
K <- as.integer(a[4])
bs <- as.integer(a[5])
steps <- as.integer(a[6])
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
tm <- function(expr) {
  t0 <- proc.time()[[3]]
  v <- expr
  list(v = v, t = proc.time()[[3]] - t0)
}
# 參考：解的 MML
mml <- advb_engine_cpp(lj, data, d, advb_nodes(d, "iwae", K = 512L, M = 1L, per_unit = n, kind = "halton"), par0, chunk = 500L, threads = threads)
ref <- tm(advb_optim_cpp(mml, par0))
hs <- tm(as.matrix(mml$hess(ref$v$par)))
se <- sqrt(diag(solve(hs$v)))
dist <- function(p) max(abs(advb_pack(p) - advb_pack(ref$v$par)) / se)
cat(sprintf("IWVI d %d N %d threads %d | solved MML (halton K 512): fit %.1f s (%d evaluations), Hessian %.1f s, total %.1f s\n", d, n, threads, ref$t, ref$v$counts[[1]], hs$t, ref$t + hs$t))
# IWVI
logw_of <- function(par, mb, lsb, eps, dat) {
  s <- lsb$exp()$unsqueeze(2L)
  z <- mb$unsqueeze(2L) + s * eps
  md <- mb$detach()$unsqueeze(2L)
  sd <- s$detach()
  lj(par, z, dat) - (-0.5 * ((z - md) / sd)$pow(2)$sum(dim = 3L) - lsb$detach()$sum(dim = 2L, keepdim = TRUE) - 0.5 * d * log(2 * pi))
}
fit_iwvi <- function(seed) {
  torch_manual_seed(seed)
  set.seed(seed)
  th <- lapply(par0, \(t) t$clone())
  st <- lapply(th, \(t) list(m = torch_zeros_like(t), v = torch_zeros_like(t)))
  avg <- lapply(th, torch_zeros_like)
  n_avg <- 0L
  m <- torch_zeros(c(n, d), dtype = advb_dt)
  ls <- torch_zeros(c(n, d), dtype = advb_dt)
  pm <- list(m = torch_zeros(c(n, 2L * d), dtype = advb_dt), v = torch_zeros(c(n, 2L * d), dtype = advb_dt), cnt = torch_zeros(c(n, 1L), dtype = advb_dt))
  perm <- integer(0)
  trace <- NULL
  for (it in seq_len(steps)) {
    if (length(perm) < bs) perm <- sample.int(n)
    idx <- perm[seq_len(bs)]
    perm <- perm[-seq_len(bs)]
    lr <- 0.003 + 0.5 * (0.05 - 0.003) * (1 + cos(pi * it / steps))
    p <- lapply(th, \(t) t$detach()$requires_grad_(TRUE))
    mb <- m[idx, ]$detach()$requires_grad_(TRUE)
    lsb <- ls[idx, ]$detach()$requires_grad_(TRUE)
    eps <- torch_randn(c(bs, K, d), dtype = advb_dt)
    lw <- logw_of(p, mb, lsb, eps, list(y = data$y[idx, ]))
    wt <- nnf_softmax(lw$detach(), dim = 2L)
    g_th <- autograd_grad(-(wt * lw)$sum() * (n / bs), unname(p), retain_graph = TRUE)
    g_ph <- torch_cat(autograd_grad(-(wt$pow(2) * lw)$sum(), list(mb, lsb)), dim = 2L)
    with_no_grad({
      for (i in seq_along(th)) {
        st[[i]]$m <- 0.9 * st[[i]]$m + 0.1 * g_th[[i]]
        st[[i]]$v <- 0.999 * st[[i]]$v + 0.001 * g_th[[i]]$pow(2)
        th[[i]] <- th[[i]] - lr * (st[[i]]$m / (1 - 0.9^it)) / ((st[[i]]$v / (1 - 0.999^it))$sqrt() + 1e-8)
      }
      cn <- pm$cnt[idx, ] + 1
      mm <- 0.9 * pm$m[idx, ] + 0.1 * g_ph
      vv <- 0.999 * pm$v[idx, ] + 0.001 * g_ph$pow(2)
      up <- 2 * lr * (mm / (1 - (cn * log(0.9))$exp())) / ((vv / (1 - (cn * log(0.999))$exp()))$sqrt() + 1e-8)
      pm$cnt[idx, ] <- cn
      pm$m[idx, ] <- mm
      pm$v[idx, ] <- vv
      m[idx, ] <- mb$detach() - up[, 1:d]
      ls[idx, ] <- lsb$detach() - up[, (d + 1L):(2L * d)]
      if (it > 0.75 * steps) {
        n_avg <- n_avg + 1L
        for (i in seq_along(th)) avg[[i]] <- avg[[i]] + th[[i]]
      }
    })
    if (it %% (steps %/% 4L) == 0L) trace <- c(trace, sprintf("%d: %.3f", it, dist(th)))
  }
  list(par = lapply(avg, \(t) t / n_avg), last = th, m = m, ls = ls, trace = trace)
}
step <- function(p) {
  r <- mml$eval(p)
  H <- as.matrix(mml$hess(p))
  list(par = advb_unpack(advb_pack(p) - solve(H, r$g), p), se = sqrt(diag(solve(H))))
}
# 每個人分數的外積：固定 256 個節點與學到的 q，每個人的下界對參數做中央差分
opg <- function(f) {
  torch_manual_seed(99L)
  eps <- torch_randn(c(1L, 256L, d), dtype = advb_dt)
  x0 <- advb_pack(f$par)
  uv <- function(x) as.numeric(with_no_grad(logw_of(advb_unpack(x, f$par), f$m, f$ls, eps, data)$logsumexp(dim = 2L)))
  G <- vapply(seq_along(x0), \(i) {
    e <- replace(numeric(length(x0)), i, 1e-4)
    (uv(x0 + e) - uv(x0 - e)) / 2e-4
  }, numeric(n))
  sqrt(diag(solve(crossprod(G))))
}
for (seed in 1:2) {
  f <- tm(fit_iwvi(seed))
  s1 <- tm(step(f$v$par))
  o <- tm(opg(f$v))
  cat(sprintf("    seed %d | K %d, batch %d, %d steps (%.0f passes over the data): %.1f s | from MML: last iterate %.3f SE, averaged %.3f SE | trace %s\n", seed, K, bs, steps, steps * bs / n, f$t, dist(f$v$last), dist(f$v$par),
    paste(f$v$trace, collapse = ", ")))
  cat(sprintf("        one step to the MLE (%.1f s): %.4f SE from MML, se max rel diff %.4f | total %.1f s, %.2f times the solved total\n", s1$t, dist(s1$v$par), max(abs(s1$v$se / se - 1)), f$t + s1$t, (f$t + s1$t) / (ref$t + hs$t)))
  cat(sprintf("        outer product of unit scores (%.1f s): se rel diff to MML: median %.4f, max %.4f\n", o$t, stats::median(abs(o$v / se - 1)), max(abs(o$v / se - 1))))
}
