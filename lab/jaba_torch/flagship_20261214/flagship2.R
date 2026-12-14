# TE84 主推模式旗艦案例（續）：LCA、DCM（DINA）、MNLFA、SHASH 潛在、IPCR
# 用法：Rscript flagship2.R <lca|dcm|mnlfa|shash|ipcr> [N]
suppressMessages({ library(jaba.torch); library(torch) })
torch_set_num_threads(4L)
a <- commandArgs(TRUE); type <- a[1]; N <- if (length(a) > 1) as.integer(a[2]) else 1000L
set.seed(20261215)
show <- function(f, truth, keep = NULL) {
  cat("convergence:", f$convergence, " backend:", f$objective$env$backend %||% f$backend %||% "?", "\n")
  cf <- coef(f); if (!is.null(keep)) cf <- cf[names(cf) %in% keep]; print(round(cf, 3)); print(truth)
}
`%||%` <- function(x, y) if (is.null(x)) y else x
t0 <- proc.time()[3]
if (type == "lca") {
  J <- 10L; C <- 3L; pc <- c(0.5, 0.3, 0.2)
  pr <- rbind(rep(0.8, J), rep(c(0.8, 0.2), each = J / 2), rep(0.2, J))
  cls <- sample.int(C, N, TRUE, pc)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, pr[cbind(cls[g$person], g$item)])
  dat <- list(y = y, person = g$person, item = g$item, n = N, J = J, alpha_p = rep(1, C))
  m <- jaba({
    p ~ dirichlet(alpha_p)
    lp ~ normal(0, 2, dim = c(J, 3))
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ bernoulli(logit = lp[item, cls[person]])
  })
  f <- m |> fit(dat, method = "ml", inits = list(lp = matrix(c(1, 0, -1), J, 3, byrow = TRUE)))
  cat("convergence:", f$convergence, "\n"); cat("class sizes:", round(f$report$p, 3), " truth", pc, "\n")
  lpm <- matrix(coef(f)[names(coef(f)) == "lp"], J, 3); cat("item-1 and item-6 prob by class:\n"); print(round(plogis(lpm[c(1, 6), ]), 2)); cat("truth classes (cols):\n"); print(pr[, c(1, 6)] |> t())
} else if (type == "dcm") {
  K <- 3L; J <- 15L; Q <- rbind(diag(K), diag(K), diag(K), matrix(c(1,1,0, 0,1,1, 1,0,1, 1,1,0, 0,1,1, 1,0,1), 6, byrow = TRUE))
  pk <- c(0.4, 0.5, 0.6); al <- sapply(pk, \(p) rbinom(N, 1, p))
  gs <- rep(0.15, J); sl <- rep(0.1, J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  eta <- apply(al[g$person, , drop = FALSE]^Q[g$item, , drop = FALSE], 1, prod)
  y <- rbinom(nrow(g), 1, (1 - sl[g$item]) * eta + gs[g$item] * (1 - eta))
  dat <- list(y = y, person = g$person, item = g$item, n = N, K = K, J = J, Q = Q)
  m <- jaba({
    pk ~ beta(2, 2, dim = K)
    guess ~ beta(1, 1, dim = J)
    slip ~ beta(1, 1, dim = J)
    alpha ~ bernoulli(pk, dim = c(n, K)) |> enumerate()
    eta <- prod(alpha[person, ]^Q[item, ])
    p_y <- (1 - slip[item]) * eta + guess[item] * (1 - eta)
    y ~ bernoulli(p = p_y)
  })
  f <- m |> fit(dat, method = "ml", inits = list(pk = rep(0.5, K), guess = rep(0.2, J), slip = rep(0.2, J)))
  cf <- coef(f); cat("convergence:", f$convergence, "\n")
  cat("pk (logit->p):", round(plogis(cf[names(cf) == "pk"]), 3), " truth", pk, "\n")
  cat("guess range:", round(range(plogis(cf[names(cf) == "guess"])), 3), " truth 0.15; slip range:", round(range(plogis(cf[names(cf) == "slip"])), 3), " truth 0.1\n")
} else if (type == "mnlfa") {
  J <- 10L; x <- rnorm(N)
  th <- rnorm(N, 0.5 * x, exp(0.5 * 0.4 * x))           # 因素平均 0.5x、log 變異數 0.4x
  a_t <- runif(J, 1, 2); b_t <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  d1 <- as.numeric(g$item == 1); d2 <- as.numeric(g$item == 2)
  la <- a_t[g$item] * exp(0.3 * d2 * x[g$person])        # 第 2 題負荷量 DIF：exp(0.3x)
  y <- rbinom(nrow(g), 1, plogis(la * th[g$person] - b_t[g$item] - 0.6 * d1 * x[g$person]))  # 第 1 題截距 DIF 0.6x
  dat <- list(y = y, person = g$person, item = g$item, x = x, d1 = d1, d2 = d2, N = N, J = J)
  m <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    gm ~ normal(0, 3)
    gv ~ normal(0, 3)
    dif_b ~ normal(0, 3)
    dif_a ~ normal(0, 3)
    theta ~ normal(gm * x, exp(0.5 * gv * x), dim = N) |> integrate(points = 15)
    y ~ bernoulli(logit = a[item] * exp(dif_a * d2 * x[person]) * theta[person] - b[item] - dif_b * d1 * x[person])
  })
  f <- m |> fit(dat, method = "ml")
  show(f, c(gm = 0.5, gv = 0.4, dif_b = 0.6, dif_a = 0.3), keep = c("gm", "gv", "dif_b", "dif_a"))
} else if (type == "shash") {
  J <- 20L
  z <- rnorm(N); th <- sinh((asinh(z) + 0.8) / 1)        # SHASH(0,1,skew = 0.8, tail = 1) 型的偏態潛在
  th <- (th - mean(th)) / sd(th)
  a_t <- runif(J, 1, 2); b_t <- seq(-1.5, 1.5, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(a_t[g$item] * th[g$person] - b_t[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)
  m <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    sk ~ normal(0, 1)
    theta ~ shash(0, 1, skew = sk, tail = 1, dim = N) |> integrate(points = 21)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item])
  })
  f <- m |> fit(dat, method = "ml")
  show(f, c(sk = "0.8 (generating; latent then standardized)"), keep = "sk")
} else if (type == "ipcr") {
  J <- 10L; z <- rnorm(N); th <- rnorm(N)
  a_t <- runif(J, 1, 2); b_t <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(a_t[g$item] * th[g$person] - b_t[g$item] - 0.8 * (g$item == 1) * z[g$person]))  # 第 1 題難度隨 z 變
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)
  m <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 21)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item])
  })
  f <- m |> fit(dat, method = "ml")
  S <- jaba_scores(f)                                     # [N, p] 每人的分數（對 log-lik 的梯度）
  ob <- f$objective; H <- if (is.function(ob$he)) ob$he(f$par) else NULL
  if (is.null(H)) H <- optimHess(f$par, ob$fn, ob$gr)
  A <- H / N                                              # fn 是負 log-lik：H = −Σ ∂s_i/∂θ
  IPC <- sweep(S %*% solve(A), 2, f$par, `+`)             # IPC_i = θ̂ + A^{-1} s_i（Arnold et al. 2020）
  cat("convergence:", f$convergence, " scores dim:", dim(S), "\n")
  nb <- which(names(f$par) == "b")
  sl <- sapply(nb, \(k) coef(summary(lm(IPC[, k] ~ z)))[2, c(1, 4)])
  cat("IPCR slope of b_j on z (truth: item 1 = -0.8 on the b scale sign as fitted, others 0):\n"); print(round(t(sl), 3))
}
cat(sprintf("time %.1f s\n", proc.time()[3] - t0))
