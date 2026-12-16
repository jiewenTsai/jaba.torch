# TE84 主推模式旗艦案例（TD54）：factor-structure CCREM 三型，從 jaba.ir 到 jaba.torch 端到端
# 用法：Rscript flagship.R <a|b|c> <method: ml|elgm> [N]
#   a：人 × 題目交叉，2 維相關因素（integrate），題目難度 = 題目特徵迴歸 + 隨機殘差（laplace）
#   b：人 × 評分者 × 題目，2 維相關因素（integrate），評分者嚴格度隨機（laplace）
#   c：縱貫，人 × 時間點交叉，成長因素（截距、斜率，integrate），時間點隨機衝擊（laplace）
suppressMessages({ library(jaba.torch); library(torch) })
torch_set_num_threads(4L)
a <- commandArgs(TRUE); type <- a[1]; method <- a[2]; N <- if (length(a) > 2) as.integer(a[3]) else 500L
set.seed(20261214)
R_true <- matrix(c(1, 0.5, 0.5, 1), 2); th <- matrix(rnorm(N * 2), N) %*% chol(R_true)

if (type == "a") {
  J <- 20L; dim_of <- rep(1:2, each = 10L); x <- rnorm(J)
  a_true <- runif(J, 1, 2); b_true <- 0.5 * x + rnorm(J, 0, 0.4)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(a_true[g$item] * th[cbind(g$person, dim_of[g$item])] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, dim_of = dim_of, x = x, N = N, J = J, K = 2L, zero = c(0, 0))
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    beta ~ normal(0, 3)
    sd_b ~ pc_sd(2, 0.01)
    b ~ normal(beta * x, sd_b, dim = J) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  })
  truth <- c(beta = 0.5, sd_b = 0.4, r12 = 0.5)
} else if (type == "b") {
  J <- 8L; dim_of <- rep(1:2, each = 4L); Rr <- 20L
  a_true <- runif(J, 1, 2); b_true <- seq(-1, 1, length.out = J); s_true <- rnorm(Rr, 0, 0.6)
  g <- expand.grid(person = seq_len(N), item = seq_len(J), k = 1:2)
  g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
  y <- rbinom(nrow(g), 1, plogis(a_true[g$item] * th[cbind(g$person, dim_of[g$item])] - b_true[g$item] - s_true[g$rater]))
  dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, dim_of = dim_of, N = N, J = J, Rr = Rr, K = 2L, zero = c(0, 0))
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item] - s[rater])
  })
  truth <- c(sd_r = 0.6, r12 = 0.5)
} else {
  J <- 6L; Tt <- 6L; tt <- (seq_len(Tt) - 1) / (Tt - 1)
  Sg <- matrix(c(1, 0.3 * 0.5, 0.3 * 0.5, 0.25), 2); eta <- matrix(rnorm(N * 2), N) %*% chol(Sg)
  tau_true <- rnorm(Tt, 0, 0.4); b_true <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  y <- rbinom(nrow(g), 1, plogis(eta[g$person, 1] + eta[g$person, 2] * tt[g$occ] + 0.5 * tt[g$occ] + tau_true[g$occ] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, occ = g$occ, tt = tt, N = N, J = J, Tt = Tt, K = 2L, zero = c(0, 0))
  m <- jaba({
    S ~ lkj_corr(eta = 2, dim = K)
    sd_eta ~ pc_sd(2, 0.01, dim = K)
    gam ~ normal(0, 3)
    b ~ normal(0, 3, dim = J)
    sd_t ~ pc_sd(2, 0.01)
    tau ~ normal(0, sd_t, dim = Tt) |> laplace()
    eta ~ multi_normal(zero, cov = S, dim = N) |> integrate(points = 7)   # 5 → 7（TE135：5 點時 sd_eta 偏，7 到 9 點已收斂；TD95）
    y ~ bernoulli(logit = sd_eta[1] * eta[person, 1] + sd_eta[2] * eta[person, 2] * tt[occ] + gam * tt[occ] + tau[occ] - b[item])
  })
  truth <- c(gam = 0.5, sd_t = 0.4, sd_eta1 = 1, sd_eta2 = 0.5, r12 = 0.3)
}
cat(sprintf("== type %s method %s N %d rows %d\n", type, method, N, length(dat$y)))
t0 <- proc.time()[3]
f <- tryCatch(m |> fit(dat, method = method), error = function(e) { cat("FIT ERROR:", conditionMessage(e), "\n"); NULL })
cat(sprintf("time %.1f s\n", proc.time()[3] - t0))
if (!is.null(f)) {
  cat("convergence:", f$convergence, "\n")
  cf <- tryCatch(coef(f), error = function(e) NULL); print(head(cf, 40))
  print(truth)
  if (!is.null(f$report)) print(f$report[intersect(names(f$report), c("R_cpc", "S_cpc"))])
}
