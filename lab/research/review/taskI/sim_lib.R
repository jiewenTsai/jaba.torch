# 任務 I-2：P-H1-1 的模擬（共變項模式 cut 與 SAM，缺失依賴 y）。jaba a5f2cd6 快照，RTMB 版
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
snap <- file.path(root, "checks/golden/jaba_a5f2cd6")
suppressMessages(pkgload::load_all(snap, quiet = TRUE))

# 共變項情境：x ~ N(0, 1)，y = 0.5 x + e；mar = TRUE 時 y 在上半的人以 0.4 的機率缺 x，否則 MCAR 20%
gen_cov <- function(seed, n = 1000, mar = TRUE) {
  set.seed(seed)
  x <- rnorm(n)
  y <- 0.5 * x + rnorm(n)
  miss <- if (mar) (y > median(y)) & (runif(n) < 0.4) else runif(n) < 0.2
  x[miss] <- NA
  list(x = x, y = y, N = n)
}

# 測量情境：x1..x3 量 eta（負荷 0.8、0.7、0.6，截距 0，殘差 SD 0.6），y = 0.5 eta + e；
# mar = TRUE 時 x1 依 y 缺（規則同上）。長格式，缺的列直接拿掉
gen_mm <- function(seed, n = 1000, mar = FALSE) {
  set.seed(seed)
  eta <- rnorm(n)
  lam <- c(0.8, 0.7, 0.6)
  xw <- sapply(1:3, \(j) lam[j] * eta + rnorm(n, 0, 0.6))
  yy <- 0.5 * eta + rnorm(n)
  keep <- matrix(TRUE, n, 3)
  if (mar) keep[, 1] <- !((yy > median(yy)) & (runif(n) < 0.4))
  list(xi = as.vector(xw)[as.vector(keep)], person = rep(seq_len(n), 3)[as.vector(keep)],
    ind = rep(1:3, each = n)[as.vector(keep)], yy = yy, pid = seq_len(n), n = n, J = 3)
}

code_full <- quote({
  for (i in 1:N) {
    x[i] ~ dnorm(mx, sd = sx)
    y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  }
})
code_cut <- quote({
  for (i in 1:N) {
    x[i] ~ dnorm(cut(mx), sd = cut(sx))
    y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  }
})
inits_cov <- list(b0 = 0, b1 = 0, s = 1, mx = 0, sx = 1)

fit_cov_full <- function(d) {
  md <- suppressMessages(jaba(code_full, constants = list(N = d$N), data = d[c("x", "y")], inits = inits_cov,
    fixed = names(inits_cov), log_par = c("s", "sx"), random = "x"))
  f <- jaba_ml(md)
  f$par
}

# 手做兩步（cut ML 的點估計）：第一步 x 觀察值的 ML，第二步固定 mx、sx
fit_cov_twostep <- function(d) {
  xo <- d$x[!is.na(d$x)]
  mx <- mean(xo)
  sx <- sqrt(mean((xo - mx)^2))
  code2 <- quote({
    for (i in 1:N) {
      x[i] ~ dnorm(mx, sd = sx)
      y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
    }
  })
  md <- suppressMessages(jaba(code2, constants = list(N = d$N, mx = mx, sx = sx), data = d[c("x", "y")],
    inits = list(b0 = 0, b1 = 0, s = 1), fixed = c("b0", "b1", "s"), log_par = "s", random = "x"))
  f <- jaba_ml(md)
  c(f$par, mx = mx, sx = sx)
}

m_sam <- jaba_model({
  nu ~ normal(0, 10, dim = J) |> cut()
  lambda ~ normal(0, 10, dim = J) |> cut()
  sigma ~ half_normal(10, dim = J) |> cut()
  b0 ~ normal(0, 10)
  b1 ~ normal(0, 10)
  s ~ half_normal(10)
  eta ~ normal(0, 1, dim = n) |> laplace()
  xi ~ normal(nu[ind] + lambda[ind] * eta[person], sigma[ind])
  yy ~ normal(b0 + b1 * eta[pid], s)
})
fit_sam <- function(d) {
  f <- suppressMessages(jaba(m_sam, data = d, method = "ml"))
  c(f$par, nu1 = f$modular$psi_hat$nu[1], lambda1 = f$modular$psi_hat$lambda[1])
}

code_cut_p <- quote({
  mx ~ dnorm(0, sd = 10)
  sx ~ T(dnorm(0, sd = 10), 0, Inf)
  b0 ~ dnorm(0, sd = 10)
  b1 ~ dnorm(0, sd = 10)
  s ~ T(dnorm(0, sd = 10), 0, Inf)
  for (i in 1:N) {
    x[i] ~ dnorm(cut(mx), sd = cut(sx))
    y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  }
})
# jaba 自己的 cut ML（第一個資料集上和手做兩步相同到 1e-7，cut_try2.R）
fit_cov_cut <- function(d) {
  f <- suppressMessages(jaba(code_cut_p, constants = list(N = d$N), data = d[c("x", "y")],
    latent = list(laplace = "x"), method = "ml"))
  c(f$par[c("b0", "b1", "s")], mx = f$modular$psi_hat$mx, sx = f$modular$psi_hat$sx)
}
fit_cov_full_nat <- function(d) {
  p <- fit_cov_full(d)
  c(b0 = p[["b0"]], b1 = p[["b1"]], s = exp(p[["s"]]), mx = p[["mx"]], sx = exp(p[["sx"]]))
}
m_sem_full <- jaba_model({
  nu ~ normal(0, 10, dim = J)
  lambda ~ normal(0, 10, dim = J)
  sigma ~ half_normal(10, dim = J)
  b0 ~ normal(0, 10)
  b1 ~ normal(0, 10)
  s ~ half_normal(10)
  eta ~ normal(0, 1, dim = n) |> laplace()
  xi ~ normal(nu[ind] + lambda[ind] * eta[person], sigma[ind])
  yy ~ normal(b0 + b1 * eta[pid], s)
})
fit_sem_full <- function(d) {
  f <- suppressMessages(jaba(m_sem_full, data = d, method = "ml"))
  p <- f$par
  c(b0 = p[["b0"]], b1 = p[["b1"]], s = p[["s"]], nu1 = unname(p[names(p) == "nu"][1]),
    lambda1 = unname(p[names(p) == "lambda"][1]))
}
