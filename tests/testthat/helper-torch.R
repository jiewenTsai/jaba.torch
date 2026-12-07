# torch 引擎測試共用的小模式（工程組 TD12）。skip_if_no_torch()：沒裝 libtorch 時跳過
skip_if_no_torch <- function() {
  testthat::skip_if_not_installed("torch")
  testthat::skip_if_not(torch::torch_is_installed(), "libtorch is not installed")
}

# TPPCM：題目參數 log_a、b 是 Laplace（ψ 稠密），θ 是適應性求積。和研究組 jax/r_head.R 同一個生成方式
tppcm_data <- function(n_person, n_item, seed = 2026) {
  set.seed(seed)
  n_step <- 3
  log_a0 <- matrix(rnorm(n_item * n_step, 0, 0.3), n_item, n_step)
  b0 <- matrix(rnorm(n_item * n_step, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, n_step)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- integer(length(person))
  for (r in seq_along(y)) {
    eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
    logit <- c(0, cumsum(eta))
    y[r] <- sample.int(n_step + 1, 1, prob = exp(logit - max(logit)))
  }
  list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
}
tppcm_model <- function() {
  jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3, dim = 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
  })
}

# C1：每人兩個 Laplace 元素 u，積掉 θ 之後 ψ 的 Hessian 是每人一塊（工程組 t1b_c1.R）
c1_data <- function(n_person, n_item = 10, seed = 2026) {
  set.seed(seed)
  tl_item <- rep(1:2, each = n_item / 2)
  b0 <- rnorm(n_item)
  theta0 <- rnorm(n_person)
  u0 <- matrix(rnorm(n_person * 2, 0, 0.6), n_person, 2)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  tl <- tl_item[item]
  y <- rbinom(length(person), 1, plogis(theta0[person] + u0[cbind(person, tl)] - b0[item]))
  list(y = y, person = person, item = item, tl = tl, n_person = n_person, n_item = n_item)
}
c1_model <- function() {
  jaba_model({
    b ~ normal(0, 3, dim = n_item)
    sigma_u ~ half_normal(1)
    u ~ normal(0, sigma_u, dim = c(n_person, 2)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ bernoulli(logit = theta[person] + u[person, tl] - b[item])
  })
}

# adaptive_ml() 第一輪之前的物件：在 par 用 TMB Laplace 的眾數放點，再走 louis_dispatch()
dispatch_obj <- function(model, engine, par = model$obj$par, torch = NULL) {
  model$laplace_engine <- engine
  model$torch_control <- torch_control(torch)
  model$sr_units <- sr_unit_info(model)
  adaptive_obj(model, par, 10)
}

# D1：純 Laplace 的兩因素 SEM（每人 2 維一塊；eng_D1 §0.2 的模式加一個共變數 x）
sem_data <- function(n, binary = FALSE, seed = 1) {
  set.seed(seed)
  lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
  nu0 <- c(0, 0.2, -0.1, 0.1, 0, 0.3)
  sig <- c(0.6, 0.7, 0.5, 0.6, 0.8, 0.5)
  f1 <- c(1, 1, 1, 0, 0, 0)
  eta1 <- rnorm(n)
  eta2 <- 0.4 * eta1 + rnorm(n)
  ind <- rep(1:6, each = n)
  person <- rep(seq_len(n), 6)
  lin <- lam[ind] * (f1[ind] * eta1[person] + (1 - f1[ind]) * eta2[person])
  y <- if (binary) rbinom(6 * n, 1, plogis(lin - 0.2)) else nu0[ind] + lin + rnorm(6 * n, 0, sig[ind])
  # x：不是整數的共變數（float64 的陷阱，torch_num_consts()）
  list(y = y, person = person, ind = ind, f1 = f1, f2 = 1 - f1, n = n, n_ind = 6, x = round(rnorm(n), 3))
}
sem_model <- function(binary = FALSE) {
  if (binary) {
    return(jaba_model({
      nu ~ normal(0, 10, dim = n_ind)
      lambda ~ normal(0, 10, dim = n_ind)
      beta ~ normal(0, 10)
      gam ~ normal(0, 10)
      eta1 ~ normal(gam * x, 1, dim = n) |> laplace()
      eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
      y ~ bernoulli(logit = nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]))
    }))
  }
  jaba_model({
    nu ~ normal(0, 10, dim = n_ind)
    lambda ~ normal(0, 10, dim = n_ind)
    sigma ~ half_normal(10, dim = n_ind)
    beta ~ normal(0, 10)
    gam ~ normal(0, 10)
    eta1 ~ normal(gam * x, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
}

