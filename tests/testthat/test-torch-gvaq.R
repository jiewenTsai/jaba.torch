test_that("GVAQ matches exact product GHQ on 1D logistic GLMM to machine precision", {
  skip_if_not_installed("torch")
  set.seed(101)
  P <- 25L
  J <- 6L
  p_idx <- rep(seq_len(P), each = J)
  x_val <- rnorm(P * J)
  u_true <- rnorm(P, 0, 0.9)
  eta <- -0.2 + 0.7 * x_val + u_true[p_idx]
  y <- rbinom(P * J, 1L, plogis(eta))
  dat <- list(P = P, N = P * J, p = p_idx, x = x_val, y = y)

  m <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sig ~ pc_sd(1, 0.01)
    u ~ normal(0, sig, dim = P) |> integrate()
    y ~ bernoulli(logit = b0 + b1 * x + u[p])
  })

  f_gh <- jaba_gva(m, dat, rule = "gh", gh_points = 9L, tol = 1e-8)
  f_gq <- jaba_gva(m, dat, rule = "gvaq", gh_points = 9L, tol = 1e-8)
  f_auto <- jaba_gva(m, dat, rule = "auto", gh_points = 9L, tol = 1e-8)

  expect_identical(f_gq$variational$rule, "gvaq")
  expect_identical(f_auto$variational$rule, "gvaq")
  expect_identical(f_gq$convergence, 0L)
  expect_lt(abs(f_gq$elbo - f_gh$elbo), 1e-9)
  expect_lt(max(abs(coef(f_gq) - coef(f_gh))), 1e-7)
  expect_lt(max(abs(vcov(f_gq) - vcov(f_gh))), 1e-6)
})

test_that("GVAQ affine projection is exact on 2D correlated random-intercept-and-slope LMM", {
  skip_if_not_installed("torch")
  set.seed(202)
  P <- 25L
  J <- 5L
  p_idx <- rep(seq_len(P), each = J)
  x_val <- rep(seq(-1, 1, length.out = J), times = P)
  L_true <- matrix(c(0.8, 0.3, 0, 0.6), 2, 2)
  U_true <- matrix(rnorm(P * 2L), P, 2L) %*% t(L_true)
  y <- 1.2 + 0.5 * x_val + U_true[p_idx, 1L] + U_true[p_idx, 2L] * x_val + rnorm(P * J, 0, 0.7)
  dat <- list(P = P, N = P * J, p = p_idx, x = x_val, y = y, zero2 = c(0, 0))

  m <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s_y ~ pc_sd(1, 0.01)
    s_u ~ pc_sd(1, 0.01, dim = 2)
    R ~ lkj_corr(eta = 2, dim = 2)
    u ~ multi_normal(zero2, cov = R, dim = P) |> laplace()
    y ~ normal(b0 + b1 * x + s_u[1] * u[p, 1] + s_u[2] * u[p, 2] * x, s_y)
  })

  f_gq <- jaba_gva(m, dat, bayes = FALSE, cov = "full", rule = "gvaq", gh_points = 7L, tol = 1e-7)
  f_ml <- jaba_fit(m, dat, method = "ml")

  expect_identical(f_gq$variational$rule, "gvaq")
  expect_identical(f_gq$convergence, 0L)
  expect_true("gh1d_affine" %in% names(f_gq$variational$gvaq_rules))
  expect_true("sigma2d" %in% names(f_gq$variational$gvaq_rules))
  # For Gaussian LMM, GVAQ ELBO equals exact marginal log-likelihood!
  expect_lt(abs(f_gq$elbo - as.numeric(logLik(f_ml))), 1e-6)
  expect_lt(max(abs(coef(f_gq) - coef(f_ml))), 1e-4)
})

test_that("GVAQ handles 3D between-item and within-item MIRT without q^D blowup or MC noise", {
  skip_if_not_installed("torch")
  set.seed(303)
  P <- 40L
  J <- 9L
  p_idx <- rep(seq_len(P), each = J)
  i_idx <- rep(seq_len(J), times = P)
  dim_i <- rep(1:3, each = 3L)
  th_true <- matrix(rnorm(P * 3L), P, 3L)
  b_true <- seq(-1, 1, length.out = J)

  # 1. 3D between-item MIRT (uses sigma2d + gh1d_coord)
  eta_bw <- th_true[cbind(p_idx, dim_i[i_idx])] - b_true[i_idx]
  y_bw <- rbinom(P * J, 1L, plogis(eta_bw))
  dat_bw <- list(P = P, J = J, N = P * J, p = p_idx, i = i_idx, d = dim_i[i_idx], y = y_bw, zero3 = rep(0, 3))

  m_bw <- jaba({
    b ~ normal(0, 3, dim = J)
    R ~ lkj_corr(eta = 2, dim = 3)
    th ~ multi_normal(zero3, cov = R, dim = P) |> integrate()
    y ~ bernoulli(logit = th[p, d] - b[i])
  })

  f_bw <- jaba_gva(m_bw, dat_bw, rule = "auto", gh_points = 7L, tol = 1e-6)
  expect_identical(f_bw$variational$rule, "gvaq")
  expect_identical(f_bw$convergence, 0L)
  expect_true(any(c("gh1d_coord", "gh1d_affine") %in% names(f_bw$variational$gvaq_rules)))
  expect_true(all(is.finite(f_bw$summary$sd)))

  # 2. 3D within-item MIRT (uses sigma2d + gh1d_affine)
  w1 <- c(1, 1, 1, 0.5, 0, 0, 0.5, 0, 0.5)
  w2 <- c(0, 0, 0, 1, 1, 1, 0, 0.5, 0.5)
  w3 <- c(0, 0, 0, 0, 0, 0, 1, 1, 1)
  eta_wi <- w1[i_idx] * th_true[p_idx, 1L] + w2[i_idx] * th_true[p_idx, 2L] +
    w3[i_idx] * th_true[p_idx, 3L] - b_true[i_idx]
  y_wi <- rbinom(P * J, 1L, plogis(eta_wi))
  dat_wi <- list(
    P = P, J = J, N = P * J, p = p_idx, i = i_idx,
    w1 = w1[i_idx], w2 = w2[i_idx], w3 = w3[i_idx], y = y_wi,
    zero3 = rep(0, 3), I3 = diag(3)
  )

  m_wi <- jaba({
    b ~ normal(0, 3, dim = J)
    th ~ multi_normal(zero3, cov = I3, dim = P) |> integrate()
    y ~ bernoulli(logit = w1 * th[p, 1] + w2 * th[p, 2] + w3 * th[p, 3] - b[i])
  })

  f_wi <- jaba_gva(m_wi, dat_wi, rule = "gvaq", gh_points = 7L, se = "sandwich", tol = 1e-6)
  expect_identical(f_wi$variational$rule, "gvaq")
  expect_identical(f_wi$convergence, 0L)
  expect_true("gh1d_affine" %in% names(f_wi$variational$gvaq_rules))
  expect_identical(f_wi$variational$se_type, "sandwich")
  expect_true(all(is.finite(f_wi$summary$sd)))
})
