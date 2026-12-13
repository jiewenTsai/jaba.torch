test_that("cut(se = 'corrected') in pure torch matches RTMB estimates and corrected SEs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(901)
  mu_true <- 1.2; s_true <- 0.6; b_true <- 1.8; s2_true <- 0.4
  y1 <- rnorm(40, mu_true, s_true)
  y2 <- rnorm(40, b_true * mu_true, s2_true)
  dat <- list(y1 = y1, y2 = y2)

  m_cut <- jaba({
    mu ~ normal(0, 5) |> cut(se = "corrected")
    s ~ pc_sd(2, 0.01) |> cut(se = "corrected")
    y1 ~ normal(mu, s)
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    y2 ~ normal(b * mu, s2)
  })

  fit_t <- m_cut |> fit(dat, method = "ml")
  fit_r <- suppressWarnings(jaba(m_cut, data = dat, method = "ml"))

  expect_s3_class(fit_t, "jaba_torch_cut")
  expect_equal(fit_t$convergence, 0L)
  expect_lt(max(abs(coef(fit_t) - fit_r$par)), 1e-4)
  expect_lt(max(abs(diag(fit_t$vcov) - diag(vcov(fit_r)))), 1e-4)
  expect_gt(fit_t$vcov["b", "b"], fit_t$modular$cov_naive["b", "b"])

  # 故意顛倒 Stage-2 與 Stage-1 宣告順序，確認 joint 與 m1/m2 拓撲順序不同時參數名稱仍精確對齊！
  m_cut_rev <- jaba({
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    mu ~ normal(0, 5) |> cut(se = "corrected")
    s ~ pc_sd(2, 0.01) |> cut(se = "corrected")
    y2 ~ normal(b * mu, s2)
    y1 ~ normal(mu, s)
  })
  fit_rev <- m_cut_rev |> fit(dat, method = "ml")
  expect_lt(max(abs(coef(fit_rev)[names(coef(fit_t))] - coef(fit_t))), 1e-5)
  expect_lt(max(abs(fit_rev$vcov[rownames(fit_t$vcov), colnames(fit_t$vcov)] - fit_t$vcov)), 1e-5)
})

test_that("Multilevel Rasch with cut() (integrate + nested laplace+integrate) works in pure torch", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(902)
  S <- 6L
  n_per_s <- 10L
  N <- S * n_per_s
  J <- 5L
  sch_of_p <- rep(seq_len(S), each = n_per_s)
  u_s <- rnorm(S, 0, 0.6)
  th <- rnorm(N, u_s[sch_of_p], 1.0)
  b_true <- seq(-1.0, 1.0, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, sch = sch_of_p, S = S, N = N, J = J)

  m_ml_cut <- jaba({
    b ~ normal(0, 3, dim = J) |> cut(se = "corrected")
    sd_s ~ pc_sd(2, 0.01)
    school ~ normal(0, sd_s, dim = S) |> laplace()
    theta ~ normal(school[sch], 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  inits <- list(b = rep(0, J), sd_s = 0.5)

  fit_ml <- suppressWarnings(m_ml_cut |> fit(dat, method = "ml", inits = inits))
  expect_s3_class(fit_ml, "jaba_torch_cut")
  expect_equal(fit_ml$convergence, 0L)
  expect_true(all(is.finite(diag(fit_ml$vcov))))
  expect_equal(fit_ml$modular$se, "corrected")
})

test_that("Bayesian cut posterior (method = 'elgm') propagates stage-1 uncertainty", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(903)
  y1 <- rnorm(35, 1.1, 0.5)
  y2 <- rnorm(35, 2.0 * 1.1, 0.4)
  dat <- list(y1 = y1, y2 = y2)

  m_cut <- jaba({
    mu ~ normal(0, 5) |> cut()
    s ~ pc_sd(2, 0.01) |> cut()
    y1 ~ normal(mu, s)
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    y2 ~ normal(b * mu, s2)
  })

  fit_bc <- m_cut |> fit(dat, method = "elgm", n_draws = 40L, seed = 42L)
  expect_s3_class(fit_bc, "jaba_torch_cut")
  expect_equal(fit_bc$modular$method, "bayes_cut")
  expect_equal(nrow(fit_bc$modular$bayes_cut$draws), 40L)
  expect_gt(fit_bc$vcov["b", "b"], fit_bc$modular$cov_naive["b", "b"])
  # 解析檢查：b * mu ≈ mean(y2) => b_hat ≈ mean(y2) / mean(y1)
  expect_lt(abs(fit_bc$summary$mean[fit_bc$summary$par == "b"] - (mean(y2) / mean(y1))), 0.15)
})

test_that("a non-PD stage-1 Hessian gives NA two-step SEs with a warning, not naive SEs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  # 第一步只認得 mu + nu，不認得 mu（review_r4 §6）
  set.seed(901)
  dat <- list(y1 = rnorm(40, 1.2, 0.6), y2 = rnorm(40, 1.8 * 1.2, 0.4))
  for (se in c("corrected", "sandwich")) {
    m <- eval(bquote(jaba({
      mu ~ normal(0, 5) |> cut(se = .(se))
      nu ~ normal(0, 5)
      s ~ pc_sd(2, 0.01) |> cut(se = .(se))
      y1 ~ normal(mu + nu, s)
      b ~ normal(0, 5)
      s2 ~ pc_sd(2, 0.01)
      y2 ~ normal(b * mu, s2)
    })))
    w <- character()
    f <- withCallingHandlers(m |> fit(dat, method = "ml"), warning = function(e) {
      w <<- c(w, conditionMessage(e))
      invokeRestart("muffleWarning")
    })
    expect_true(any(grepl("are NA because the stage-1 covariance is not available", w, fixed = TRUE)))
    expect_true(is.na(f$vcov["b", "b"]))
    expect_true(is.finite(f$modular$cov_naive["b", "b"]))
  }
})
