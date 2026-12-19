# 六個模式的資料與語法。THETA 由呼叫端換成 integrate(points = P)（jaba.torch）或 laplace()（jaba，給 NUTS 全部抽）
# PSI 同理：jaba.torch 寫 laplace()，jaba 不加標記（tmbstan laplace = FALSE 時全部一起抽，標不標都一樣）
make_data <- function(model, N = as.integer(Sys.getenv("BN", "500")), seed = 20261216L) {
  set.seed(seed)
  if (model == "rasch") {
    J <- 15L; th <- rnorm(N, 0, 1.2); b <- rnorm(J, 0.3, 0.8)
    g <- expand.grid(person = seq_len(N), item = seq_len(J))
    y <- rbinom(nrow(g), 1, plogis(th[g$person] - b[g$item]))
    list(dat = list(y = y, person = g$person, item = g$item, N = N, J = J),
      truth = c(sd_th = 1.2, mu_b = 0.3, sd_b = 0.8))
  } else if (model == "twopl") {
    J <- 15L; th <- rnorm(N); a <- exp(rnorm(J, 0, 0.3)); b <- rnorm(J)
    g <- expand.grid(person = seq_len(N), item = seq_len(J))
    y <- rbinom(nrow(g), 1, plogis(a[g$item] * th[g$person] - b[g$item]))
    list(dat = list(y = y, person = g$person, item = g$item, N = N, J = J), truth = c(a = a))
  } else if (model == "grm") {
    J <- 10L; th <- rnorm(N); a <- exp(rnorm(J, 0, 0.3))
    ct <- t(sapply(seq_len(J), \(j) sort(rnorm(3, c(-1, 0, 1), 0.3))))
    g <- expand.grid(person = seq_len(N), item = seq_len(J))
    eta <- a[g$item] * th[g$person]
    P <- cbind(0, plogis(eta - ct[g$item, , drop = FALSE]), 1)   # P(y > k)
    cum <- cbind(1, plogis(eta - ct[g$item, ]))
    pr <- cbind(cum[, 1:3] - cum[, 2:4], cum[, 4])
    y <- apply(pr, 1, \(p) sample.int(4L, 1L, prob = p))
    list(dat = list(y = y, person = g$person, item = g$item, N = N, J = J), truth = c(a = a))
  } else if (model %in% c("a", "b")) {
    R_true <- matrix(c(1, 0.5, 0.5, 1), 2); th <- matrix(rnorm(N * 2), N) %*% chol(R_true)
    if (model == "a") {
      J <- 20L; dim_of <- rep(1:2, each = 10L); x <- rnorm(J)
      a_true <- runif(J, 1, 2); b_true <- 0.5 * x + rnorm(J, 0, 0.4)
      g <- expand.grid(person = seq_len(N), item = seq_len(J))
      y <- rbinom(nrow(g), 1, plogis(a_true[g$item] * th[cbind(g$person, dim_of[g$item])] - b_true[g$item]))
      list(dat = list(y = y, person = g$person, item = g$item, dim_of = dim_of, x = x, N = N, J = J, K = 2L, zero = c(0, 0)),
        truth = c(beta = 0.5, sd_b = 0.4, r12 = 0.5))
    } else {
      J <- 8L; dim_of <- rep(1:2, each = 4L); Rr <- 20L
      a_true <- runif(J, 1, 2); b_true <- seq(-1, 1, length.out = J); s_true <- rnorm(Rr, 0, 0.6)
      g <- expand.grid(person = seq_len(N), item = seq_len(J), k = 1:2)
      g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
      y <- rbinom(nrow(g), 1, plogis(a_true[g$item] * th[cbind(g$person, dim_of[g$item])] - b_true[g$item] - s_true[g$rater]))
      list(dat = list(y = y, person = g$person, item = g$item, rater = g$rater, dim_of = dim_of, N = N, J = J, Rr = Rr, K = 2L, zero = c(0, 0)),
        truth = c(sd_r = 0.6, r12 = 0.5))
    }
  }
}
# 語法：THETA、PSI 為佔位
model_text <- list(
  rasch = "{
    sd_th ~ pc_sd(2, 0.01)
    mu_b ~ normal(0, 3)
    sd_b ~ pc_sd(2, 0.01)
    b ~ normal(mu_b, sd_b, dim = J) PSI
    theta ~ normal(0, sd_th, dim = N) THETA
    y ~ bernoulli(logit = theta[person] - b[item])
  }",
  twopl = "{
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 3, dim = J) PSI
    theta ~ normal(0, 1, dim = N) THETA
    y ~ bernoulli(logit = a[item] * theta[person] - b[item])
  }",
  grm = "{
    a ~ lognormal(0, 0.5, dim = J)
    cut ~ normal(0, 3, dim = c(J, 3)) PSI
    theta ~ normal(0, 1, dim = N) THETA
    y ~ ordered_logistic(a[item] * theta[person], cutpoints = cut[item, ])
  }",
  a = "{
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    beta ~ normal(0, 3)
    sd_b ~ pc_sd(2, 0.01)
    b ~ normal(beta * x, sd_b, dim = J) PSI
    theta ~ multi_normal(zero, cov = R, dim = N) THETA
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  }",
  b = "{
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J) PSI
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) PSI
    theta ~ multi_normal(zero, cov = R, dim = N) THETA
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item] - s[rater])
  }")
psi_vars <- list(rasch = "b", twopl = "b", grm = "cut", a = "b", b = c("b", "s"))
theta_points <- c(rasch = 10L, twopl = 10L, grm = 10L, a = 7L, b = 7L)
fill <- function(txt, theta, psi) gsub("PSI", psi, gsub("THETA", theta, txt, fixed = TRUE), fixed = TRUE)
model_inits <- function(model, dat) if (model == "grm") list(cut = matrix(c(-1, 0, 1), dat$J, 3, byrow = TRUE)) else list()
# 型 c：金標準 flagship_c_N300 的資料與語法（給短 NUTS 量時間用）
make_data_c <- function(N = as.integer(Sys.getenv("BN", "300"))) {
  source(file.path(Sys.getenv("JABA_GOLDEN", "../../jaba-golden"), "golden/posterior/flagship_c_N300/data_c.R"), local = TRUE)
  list(dat = make_c(N = N), truth = c(gam = 0.5))
}
model_text$c <- "{
  S ~ lkj_corr(eta = 2, dim = K)
  sd_eta ~ lognormal(0, 0.5, dim = K)
  gam ~ normal(0, 3) PSI
  b ~ normal(0, 3, dim = J) PSI
  sd_t ~ pc_sd(1, 0.01)
  tau ~ normal(0, sd_t, dim = Tt) PSI
  eta ~ multi_normal(zero, cov = S, dim = N) THETA
  y ~ bernoulli(logit = sd_eta[1] * eta[person, 1] + sd_eta[2] * eta[person, 2] * tt[occ] + gam * tt[occ] + tau[occ] - b[item])
}"

psi_vars$c <- c("gam", "b", "tau")
theta_points["c"] <- 7L
