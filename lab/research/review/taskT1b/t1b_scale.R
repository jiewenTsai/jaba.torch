# prep_T1b 第 2 項：D1 的 fn + gr 對 TMB 的比值怎麼隨 N 變（R6 的合成兩因素 SEM，每人 2 維一塊，N 人 × 6 題）。
# 每個 N：TMB 與 torch 各在兩個點（obj$par、obj$par + 1e-3）交替 fn、gr，7 次取中位數；torch 另記每次 fn 的
# 內層 Newton 步數、Hessian 次數，並在 N = 2000 用 Rprof 看時間花在哪。用法：Rscript t1b_scale.R <N...>
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch", quiet = TRUE))
torch::torch_set_num_threads(1L)
ns <- as.integer(commandArgs(trailingOnly = TRUE))
time_pair <- function(o, p, m = 1L) {
  tf <- tg <- 0
  for (i in seq_len(m)) {
    t0 <- proc.time()[[3]]
    o$fn(p)
    t1 <- proc.time()[[3]]
    o$gr(p)
    t2 <- proc.time()[[3]]
    tf <- tf + t1 - t0
    tg <- tg + t2 - t1
  }
  c(fn = tf / m, gr = tg / m)
}
calib <- function(o, p) {
  t0 <- proc.time()[[3]]
  k <- 0L
  while (proc.time()[[3]] - t0 < 0.05) {
    o$fn(p)
    o$gr(p)
    k <- k + 1L
  }
  max(1L, k)
}
for (n in ns) {
  set.seed(20261207)
  lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
  nu <- c(0, 0.2, -0.1, 0.1, 0, 0.3)
  sig <- c(0.6, 0.7, 0.5, 0.6, 0.8, 0.5)
  f1 <- c(1, 1, 1, 0, 0, 0)
  eta1 <- rnorm(n)
  eta2 <- 0.4 * eta1 + rnorm(n)
  ind <- rep(1:6, each = n)
  person <- rep(seq_len(n), 6)
  y <- nu[ind] + lam[ind] * (f1[ind] * eta1[person] + (1 - f1[ind]) * eta2[person]) + rnorm(6 * n, 0, sig[ind])
  dat <- list(y = y, person = person, ind = ind, f1 = f1, f2 = 1 - f1, n = n, n_ind = 6)
  m <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind)
    lambda ~ normal(0, 10, dim = n_ind)
    sigma ~ half_normal(10, dim = n_ind)
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
  b <- suppressMessages(jaba(m, data = dat))
  p0 <- b$obj$par
  pts <- list(p0, p0 + 1e-3)
  tob <- torch_laplace_obj(b, p0)
  tmb <- b$obj
  for (p in pts) { time_pair(tob, p); time_pair(tmb, p) }
  m_tmb <- calib(tmb, p0)
  m_tor <- calib(tob, p0)
  st <- tob$torch_stats
  s0 <- c(n_fn = st$n_fn, n_newton = st$n_newton, n_hess = st$n_hess, n_inner = st$n_inner)
  tm <- tt <- NULL
  for (r in 1:7) for (k in 1:2) {
    tm <- rbind(tm, time_pair(tmb, pts[[k]], m_tmb))
    tt <- rbind(tt, time_pair(tob, pts[[k]], m_tor))
  }
  s1 <- c(n_fn = st$n_fn, n_newton = st$n_newton, n_hess = st$n_hess, n_inner = st$n_inner)
  dd <- s1 - s0
  tob1 <- torch_laplace_obj(b, p0, n_chunk = 1L)
  for (p in pts) time_pair(tob1, p)
  m1 <- calib(tob1, p0)
  t1 <- NULL
  for (r in 1:7) for (k in 1:2) t1 <- rbind(t1, time_pair(tob1, pts[[k]], m1))
  cat(sprintf("N %6d | torch chunks = 1: fn %.1f gr %.1f ms, ratio fn+gr %.1f\n", n, 1000 * median(t1[, 1]),
    1000 * median(t1[, 2]), median(rowSums(t1)) / median(rowSums(tm))))
  cat(sprintf(paste0("N %6d | TMB fn %.2f gr %.2f ms | torch fn %.1f gr %.1f ms | ratio fn+gr %.1f | ",
    "per torch fn: newton steps %.2f, hess %.2f, inner solves %.2f\n"), n, 1000 * median(tm[, 1]),
    1000 * median(tm[, 2]), 1000 * median(tt[, 1]), 1000 * median(tt[, 2]),
    median(rowSums(tt)) / median(rowSums(tm)), dd[["n_newton"]] / dd[["n_fn"]], dd[["n_hess"]] / dd[["n_fn"]],
    dd[["n_inner"]] / dd[["n_fn"]]))
  if (n == 2000) {
    Rprof(pf <- tempfile(), interval = 0.002)
    for (r in 1:10) { tob$fn(pts[[r %% 2 + 1]]); tob$gr(pts[[r %% 2 + 1]]) }
    Rprof(NULL)
    sp <- summaryRprof(pf)$by.total
    cat("Rprof by.total (top 30):\n")
    print(head(sp[, c("total.pct", "self.pct")], 30))
    sps <- summaryRprof(pf)$by.self
    cat("Rprof by.self (top 15):\n")
    print(head(sps[, c("self.pct", "total.pct")], 15))
  }
  rm(b, tob, tob1, tmb)
  gc()
}
