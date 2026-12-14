# jaba_laplace_check()：內層 Laplace 的逐單位 IS 檢查（P0-2，2026-12-13）

test_that("jaba_laplace_check recovers the Laplace error of a sparse binary random-intercept model", {
  skip_if_no_torch()
  skip_if_not_installed("loo")
  torch::torch_set_num_threads(1L)
  set.seed(77)
  J <- 150L
  n <- 4L
  g <- rep(seq_len(J), each = n)
  u <- rnorm(J, 0, 1.5)
  y <- rbinom(J * n, 1, plogis(0.2 + u[g]))
  m <- jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> laplace()
    y ~ bernoulli(logit = b0 + u[g])
  })
  f <- suppressWarnings(jaba_fit(m, list(y = y, g = g), method = "ml"))
  # 參考答案：同一外層值、同一個模型改成 |> quadrature(points = 25)（每單位 25 點 AGHQ）
  m_q <- jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> quadrature(points = 25)
    y ~ bernoulli(logit = b0 + u[g])
  })
  p <- as.numeric(f$par)
  ob25 <- as_objective(m_q, list(y = y, g = g), bayes = FALSE)
  expect_identical(names(ob25$par), names(f$par))
  delta_true <- f$objective$fn(p) - ob25$fn(p)
  r <- jaba_laplace_check(f, S = 2000L)
  expect_s3_class(r, "jaba_laplace_check")
  expect_length(r$pareto_k, J)
  expect_lt(abs(r$delta - delta_true), 3 * r$delta_se)
  expect_gt(delta_true, 1) # 每單位 4 個二元觀察：Laplace 的誤差夠大，要被抓到
  expect_true(r$advise)
})

test_that("jaba_laplace_check finds no correction for a Gaussian random-intercept model", {
  skip_if_no_torch()
  skip_if_not_installed("loo")
  torch::torch_set_num_threads(1L)
  set.seed(78)
  g <- rep(1:40, each = 5)
  y <- rnorm(200, 1 + rnorm(40, 0, 0.8)[g], 0.6)
  m <- jaba({
    s ~ half_normal(2)
    se ~ half_normal(2)
    b0 ~ normal(0, 5)
    u ~ normal(0, s, dim = 40) |> laplace()
    y ~ normal(b0 + u[g], se)
  })
  f <- jaba_fit(m, list(y = y, g = g), method = "ml")
  r <- jaba_laplace_check(f, S = 1000L)
  expect_lt(abs(r$delta), 3 * r$delta_se + 1e-8)
  expect_lt(max(r$pareto_k), 0.5)
})

test_that("ELGM with control$laplace_is moves the variance component toward the AGHQ answer", {
  skip_if_no_torch()
  skip_if_not_installed("loo")
  torch::torch_set_num_threads(1L)
  set.seed(77)
  J <- 150L
  g <- rep(seq_len(J), each = 4L)
  y <- rbinom(J * 4L, 1, plogis(0.2 + rnorm(J, 0, 1.5)[g]))
  d <- list(y = y, g = g)
  m_lap <- jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> laplace()
    y ~ bernoulli(logit = b0 + u[g])
  })
  m_q <- jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> quadrature(points = 25)
    y ~ bernoulli(logit = b0 + u[g])
  })
  f_lap <- suppressWarnings(jaba_fit(m_lap, d, method = "elgm"))
  f_is <- suppressWarnings(jaba_fit(m_lap, d, method = "elgm", control = list(laplace_is = 1000L)))
  f_q <- suppressWarnings(jaba_fit(m_q, d, method = "elgm"))
  s_lap <- f_lap$summary$mean[1]
  s_is <- f_is$summary$mean[1]
  s_q <- f_q$summary$mean[1]
  # 2026-12-13 實測：Laplace 1.0350、IS 1.1406、AGHQ25 1.1355；log p(y)：-401.4523、-399.4161、-399.4091
  expect_lt(abs(s_is - s_q), 0.25 * abs(s_lap - s_q))
  expect_lt(abs(f_is$log_ml - f_q$log_ml), 0.1)
  expect_gt(abs(f_lap$log_ml - f_q$log_ml), 1)
  expect_false(is.null(f_is$elgm_diag$laplace_is))
})
