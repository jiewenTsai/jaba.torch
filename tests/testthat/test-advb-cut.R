test_that("jaba_cut runs two-stage Cut with corrected SEs for scalar and 2D matrix cuts", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(12)
  N <- 120L
  x1 <- rnorm(N)
  z1 <- 0.5 + 0.8 * x1 + rnorm(N, 0, 0.7)
  y2 <- -0.3 + 0.6 * x1 + rnorm(N, 0, 0.9)
  # Standard cut syntax check with a simple two-stage measurement->structural model
  m_std <- jaba_model({
    mu ~ normal(0, 5) |> cut(from = z1)
    beta ~ normal(0, 5)
    z1 ~ normal(mu, 0.5, observed = TRUE)
    y2 ~ normal(mu + beta * x1, 0.8, observed = TRUE)
  })
  cf <- jaba_cut(m_std, list(z1 = z1, y2 = y2, x1 = x1), se = "corrected", threads = 1L)
  expect_equal(cf$se_kind, "corrected")
  expect_true(all(is.finite(diag(cf$vcov))))
  expect_gt(cf$vcov[1, 1], cf$vcov_naive[1, 1])
  # 交叉項只編譯一次（ψc 當成第二步模式的參數）
  expect_true(cf$cross_single_compile)

  # 2D matrix cut parameter reconstruction
  set.seed(13)
  K <- 3L
  M <- 2L
  n_obs <- 150L
  g1 <- sample.int(K, n_obs, replace = TRUE)
  g2 <- sample.int(M, n_obs, replace = TRUE)
  A_true <- matrix(c(-1.0, 0.5, 1.2, 0.2, -0.7, 0.8), K, M)
  z_m <- A_true[cbind(g1, g2)] + rnorm(n_obs, 0, 0.4)
  y_m <- 0.3 + A_true[cbind(g1, g2)] + rnorm(n_obs, 0, 0.6)
  m_mat <- jaba_model({
    A ~ normal(0, 3, dim = c(K, M)) |> cut(from = z)
    b ~ normal(0, 3)
    s ~ lognormal(0, 0.5)
    z ~ normal(A[g1, g2], 0.4, observed = TRUE)
    y ~ normal(b + A[g1, g2], s, observed = TRUE)
  })
  cf2 <- jaba_cut(m_mat, list(K = K, M = M, g1 = g1, g2 = g2, z = z_m, y = y_m), se = "corrected", threads = 1L)
  expect_identical(dim(cf2$cut_values$A), c(K, M))
  expect_equal(cf2$se_kind, "corrected")
  expect_lt(max(abs(cf2$cut_values$A - A_true)), 0.25)
})
