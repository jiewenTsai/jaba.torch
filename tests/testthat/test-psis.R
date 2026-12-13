# jaba_psis()：PSIS 診斷統一入口（P0-1，2026-12-13）

test_that("jaba_psis matches loo::psis when loo is installed", {
  skip_if_not_installed("loo")
  set.seed(301)
  lr <- cbind(rnorm(2000, 0, 0.3), rnorm(2000, 0, 1.5))
  ps <- jaba_psis(lr)
  ref <- suppressWarnings(loo::psis(lr, r_eff = c(1, 1)))
  expect_equal(ps$engine, "loo")
  expect_equal(ps$pareto_k, as.numeric(loo::pareto_k_values(ref)))
  expect_equal(ps$n_eff, as.numeric(loo::psis_n_eff_values(ref)))
  expect_equal(colSums(exp(ps$log_weights)), c(1, 1), tolerance = 1e-10)
  expect_equal(ps$k_threshold, min(1 - 1 / log10(2000), 0.7))
})

test_that("jaba_psis: a good proposal gives k < 0.5 and a too-light proposal gives k > 0.7", {
  skip_if_not_installed("loo")
  set.seed(302)
  S <- 4000L
  # 好：目標 N(0, 1)，提案 t_6（尾巴比目標重）
  x <- rt(S, 6)
  lr_good <- dnorm(x, log = TRUE) - dt(x, 6, log = TRUE)
  # 壞：目標 Cauchy，提案 N(0, 1)（尾巴比目標輕）
  z <- rnorm(S)
  lr_bad <- dcauchy(z, log = TRUE) - dnorm(z, log = TRUE)
  ps <- jaba_psis(cbind(good = lr_good, bad = lr_bad))
  expect_lt(ps$pareto_k[1], 0.5)
  expect_gt(ps$pareto_k[2], 0.7)
})

test_that("jaba_psis treats non-finite log ratios as zero weight", {
  skip_if_not_installed("loo")
  set.seed(303)
  lr <- rnorm(500, 0, 0.5)
  lr[c(4, 9)] <- c(-Inf, NA)
  ps <- jaba_psis(lr)
  expect_true(is.finite(ps$pareto_k))
  expect_equal(exp(ps$log_weights[c(4, 9), 1]), c(0, 0))
})
