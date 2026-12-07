# T2a-2 (lab/jaba_torch/eng_T2a2.md): cut ML、global SAM 與純 Laplace 之 ELGM 驗證

test_that("T2a-2: jaba_elgm with laplace_engine = 'torch' (D1 and ELGM template) matches TMB on pure Laplace", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  dat <- sem_data(40)
  m_tmb <- jaba(sem_model(), dat, bayes = TRUE)
  ft_k1 <- suppressMessages(jaba_elgm(m_tmb, k = 1L, control = list(laplace_engine = "tmb")))

  for (use_elgm in c(FALSE, TRUE)) {
    m_tc <- jaba(sem_model(), dat, bayes = TRUE)
    fc <- suppressMessages(jaba_elgm(
      m_tc,
      k = 1L,
      control = list(laplace_engine = "torch", torch = list(elgm = use_elgm))
    ))
    expect_identical(fc$model$laplace_engine, "torch")
    expect_lte(max(abs(fc$summary$mean - ft_k1$summary$mean)), 1e-6)
    expect_lte(max(abs(fc$summary$sd - ft_k1$summary$sd)), 1e-6)
    expect_lte(abs(fc$log_ml - ft_k1$log_ml), 1e-6)
  }

  # Low-dimensional pure-Laplace model with k = 3 product grid
  set.seed(11L)
  n_g <- 25L
  g_idx <- rep(seq_len(n_g), each = 4L)
  y_n <- 1.0 + rnorm(n_g, 0, 0.7)[g_idx] + rnorm(length(g_idx), 0, 0.5)
  m_ri <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(2)
    sigma ~ half_normal(2)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(mu + u[g], sigma)
  })
  dat_ri <- list(y = y_n, g = g_idx, n_g = n_g)
  ft_k3 <- suppressMessages(jaba_elgm(m_ri, dat_ri, k = 3L, control = list(laplace_engine = "tmb")))
  fc_k3 <- suppressMessages(jaba_elgm(m_ri, dat_ri, k = 3L, control = list(laplace_engine = "torch")))
  expect_identical(fc_k3$model$laplace_engine, "torch")
  expect_lte(max(abs(fc_k3$summary$mean - ft_k3$summary$mean)), 1e-6)
  expect_lte(max(abs(fc_k3$summary$sd - ft_k3$summary$sd)), 1e-6)
  expect_lte(abs(fc_k3$log_ml - ft_k3$log_ml), 1e-6)
})

test_that("T2a-2: jaba_elgm with torch_schur on crossed pure-Laplace matches TMB", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(22L)
  n_p <- 14L
  n_i <- 5L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  y_c <- rbinom(length(p_idx), 1L, plogis(-0.1 + rnorm(n_p, 0, 0.7)[p_idx] + rnorm(n_i, 0, 0.5)[i_idx]))
  m_cr <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  })
  dat_cr <- list(y = y_c, person = p_idx, item = i_idx, n_p = n_p, n_i = n_i)

  ft <- suppressMessages(jaba_elgm(m_cr, dat_cr, k = 1L, control = list(laplace_engine = "tmb")))
  fc <- suppressMessages(jaba_elgm(m_cr, dat_cr, k = 1L, control = list(laplace_engine = "torch")))
  expect_identical(fc$model$obj$jaba_torch_laplace$backend, "torch_schur")
  expect_lte(max(abs(fc$summary$mean - ft$summary$mean)), 1e-6)
  expect_lte(max(abs(fc$summary$sd - ft$summary$sd)), 1e-6)
  expect_lte(abs(fc$log_ml - ft$log_ml), 1e-6)
})

test_that("T2a-2: cut(se = 'naive' / 'corrected') matches TMB, while 'sandwich' and jaba_mcmc reject", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(33L)
  n_u <- 35L
  n_i <- 4L
  u_idx <- rep(seq_len(n_u), each = n_i)
  th_true <- rnorm(n_u, 0, 0.9)
  y_m1 <- rbinom(length(u_idx), 1L, plogis(0.2 + th_true[u_idx] + rnorm(n_i, 0, 0.3)[rep(1:n_i, n_u)]))
  x_m2 <- 0.5 * th_true + rnorm(n_u, 0, 0.8)

  dat_cut <- list(y = y_m1, person = u_idx, x = x_m2, n_u = n_u)
  m_naive <- jaba_model({
    mu1 ~ normal(0, 5) |> cut(se = "naive")
    th ~ laplace(normal(0, 1, dim = n_u))
    y ~ bernoulli(logit = mu1 + th[person])
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    se2 ~ half_normal(2)
    x ~ normal(b0 + b1 * th, se2)
  })
  m_corr <- jaba_model({
    mu1 ~ normal(0, 5) |> cut(se = "corrected")
    th ~ laplace(normal(0, 1, dim = n_u))
    y ~ bernoulli(logit = mu1 + th[person])
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    se2 ~ half_normal(2)
    x ~ normal(b0 + b1 * th, se2)
  })
  m_sand <- jaba_model({
    mu1 ~ normal(0, 5) |> cut(se = "sandwich")
    th ~ laplace(normal(0, 1, dim = n_u))
    y ~ bernoulli(logit = mu1 + th[person])
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    se2 ~ half_normal(2)
    x ~ normal(b0 + b1 * th, se2)
  })

  for (m_c in list(m_naive, m_corr)) {
    ft <- suppressMessages(jaba(m_c, dat_cut, method = "ml", control = list(laplace_engine = "tmb")))
    fc <- suppressMessages(jaba(m_c, dat_cut, method = "ml", control = list(laplace_engine = "torch")))
    expect_lte(max(abs(fc$par - ft$par)), 1e-6)
    expect_lte(max(abs(sqrt(diag(vcov(fc))) / sqrt(diag(vcov(ft))) - 1)), 1e-3)
  }

  # cut(se = "sandwich") and jaba_mcmc must reject cleanly
  expect_error(
    suppressMessages(jaba(m_sand, dat_cut, method = "ml", control = list(laplace_engine = "torch"))),
    "per-unit scores"
  )
  m_b <- jaba(sem_model(), sem_data(30), bayes = TRUE)
  expect_error(
    suppressMessages(jaba_mcmc(m_b, iter = 20, warmup = 10, chains = 1, control = list(laplace_engine = "torch"))),
    "jaba_ml\\(\\) and jaba_elgm\\(\\) only"
  )
})
