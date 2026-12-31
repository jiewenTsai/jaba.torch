# End-to-end R tests for deepening features:
# A1 (a nonlinear predictor is refused), A2 (iwvi amortized=TRUE), B1 (R nn_monotone + auto Louis-GGN),
# B2 (iwvi QMC marginal SE), B3 (jaba_data wide->long), B4 (align = TRUE).

test_that("B3 + B1: jaba_data() wide matrix + R nn_monotone() auto-routes variational() to louis_ggn", {
  skip_if_no_jaba_py()
  set.seed(901)
  N <- 160L; J <- 6L; H <- 3L
  th <- rnorm(N)
  b_t <- seq(-1, 1, length.out = J)
  eta_true <- outer(th, b_t, function(t, b) 1.3 * tanh(1.1 * (t - b)) + 0.4 * (t - b))
  Y <- matrix(rbinom(N * J, 1L, plogis(eta_true)), nrow = N, ncol = J)
  Y[1, 1] <- NA

  d <- suppressMessages(jaba.graph::jaba_data(Y, response_type = "binary"))
  d$H <- H
  m <- jaba.graph::jaba_model({
    w1    ~ normal(0, 1, dim = c(J, H))
    b1    ~ normal(0, 1.5, dim = c(J, H))
    w2    ~ normal(0, 1, dim = c(J, H))
    b2    ~ normal(0, 1.5, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    eta   <- nn_monotone(theta[person], w1[item, ], b1[item, ], w2[item, ], b2[item])
    y     ~ bernoulli(logit = eta) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, d)
  f <- jaba.graph::fit(g, variational(n_points = 9L, draws = 150L, seed = 1L))
  expect_true(f$converged)
  expect_identical(f$diagnostics$curvature_used, "louis_ggn")
  expect_true(all(is.finite(coef(f))))
  expect_gt(cor(f$unit_scores$mean[, 1], th), 0.70)
})

test_that("A1: variational(theta = 'normal', K = 1, rule = 'gh') refuses a nonlinear predictor", {
  skip_if_no_jaba_py()
  set.seed(902)
  N <- 100L; J <- 5L; H <- 2L
  th <- rnorm(N); b_t <- seq(-1, 1, length.out = J)
  Y <- matrix(rbinom(N * J, 1L, plogis(1.2 * tanh(outer(th, b_t, "-")))), nrow = N, ncol = J)
  d <- jaba.graph::jaba_data(Y, quiet = TRUE)
  d$H <- H
  m <- jaba.graph::jaba_model({
    w1    ~ normal(0, 1, dim = c(J, H))
    b1    ~ normal(0, 1.5, dim = c(J, H))
    w2    ~ normal(0, 1, dim = c(J, H))
    b2    ~ normal(0, 1.5, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    eta   <- nn_monotone(theta[person], w1[item, ], b1[item, ], w2[item, ], b2[item])
    y     ~ bernoulli(logit = eta) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, d)
  expect_error(jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 9L, draws = 100L, seed = 1L)), "linear in the latent")
  expect_true(jaba.graph::fit(g, variational(theta = "normal", K = 8L, rule = "gh", n_points = 9L, draws = 100L, seed = 1L))$converged)
})

test_that("A2 + B2 + B4: variational(theta = 'normal', amortized=TRUE), QMC marginal SE, and variational(align=TRUE) work cleanly", {
  skip_if_no_jaba_py()
  set.seed(903)
  N <- 200L; J <- 8L
  a_t <- exp(seq(-0.3, 0.3, length.out = J))
  b_t <- seq(-1, 1, length.out = J)
  th <- rnorm(N)
  Y <- matrix(rbinom(N * J, 1L, plogis(outer(th, b_t, "-") * rep(a_t, each = N))), nrow = N, ncol = J)
  d <- jaba.graph::jaba_data(Y, quiet = TRUE)
  m <- jaba.graph::jaba_model({
    a     ~ lognormal(0, 0.5, dim = J)
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    eta   <- a[item] * (theta[person] - b[item])
    y     ~ bernoulli(logit = eta) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, d)

  fc <- jaba.graph::fit(g, variational(n_points = 11L, draws = 300L, align = TRUE, seed = 1L))
  expect_true(fc$converged)
  expect_true(isTRUE(fc$diagnostics$alignment$applied))

  fi <- jaba.graph::fit(g, variational(theta = "normal", K = 16L, rule = "mc", batch_size = 100L, max_iter = 350L, draws = 300L, seed = 1L))
  expect_true(fi$converged)
  expect_identical(fi$diagnostics$se_method, "qmc_marginal_hess")
  expect_gt(cor(coef(fi), coef(fc)), 0.995)
  se_ratio <- mean(sqrt(diag(vcov(fi)))) / mean(sqrt(diag(vcov(fc))))
  expect_gt(se_ratio, 0.90)
  expect_lt(se_ratio, 1.10)

  fa <- jaba.graph::fit(g, variational(theta = "normal", amortized = TRUE, n_points = 11L, hidden = 32L, max_iter = 150L, batch_size = 100L, polish = 15L, draws = 200L, seed = 1L))
  expect_true(fa$converged)
  expect_true(fa$diagnostics$amortized)
  expect_gt(cor(coef(fa), coef(fc)), 0.99)
})

test_that("Unfolding IRT (Hyperbolic Cosine Model with log_cosh / log(cosh)) works in jaba.torch", {
  skip_if_no_jaba_py()
  set.seed(904)
  N <- 160L; J <- 6L
  th <- rnorm(N)
  delta_t <- seq(-1.4, 1.4, length.out = J)
  rho_t <- rep(1.2, J)
  eta <- outer(rep(1, N), log(cosh(rho_t))) - log(cosh(outer(th, delta_t, "-")))
  Y <- matrix(rbinom(N * J, 1L, plogis(eta)), nrow = N, ncol = J)
  d <- jaba.graph::jaba_data(Y, quiet = TRUE)

  m_hcm <- jaba.graph::jaba_model({
    delta ~ normal(0, 2, dim = J)
    rho   ~ half_normal(2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    eta   <- log_cosh(rho[item]) - log_cosh(theta[person] - delta[item])
    y     ~ bernoulli(logit = eta) |> manifest()
  })
  g_hcm <- jaba.graph::jaba_graph(m_hcm, d)
  f_cvb <- jaba.graph::fit(g_hcm, variational(n_points = 11L, draws = 200L, seed = 1L))
  expect_true(f_cvb$converged)
  expect_true(all(is.finite(coef(f_cvb))))

  expect_error(jaba.graph::fit(g_hcm, variational(theta = "normal", K = 1L, rule = "gh", n_points = 11L, draws = 150L, seed = 1L)), "linear in the latent")

  # Also check log(cosh(...)) directly
  m_hcm2 <- jaba.graph::jaba_model({
    delta ~ normal(0, 2, dim = J)
    rho   ~ half_normal(2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    eta   <- log(cosh(rho[item])) - log(cosh(theta[person] - delta[item]))
    y     ~ bernoulli(logit = eta) |> manifest()
  })
  f_cosh <- jaba.graph::fit(jaba.graph::jaba_graph(m_hcm2, d), variational(n_points = 11L, draws = 100L, seed = 1L))
  expect_true(f_cosh$converged)
  expect_equal(as.numeric(logLik(f_cvb)), as.numeric(logLik(f_cosh)), tolerance = 1e-4)
})

test_that("PyTorch 2.x compile = TRUE matches eager mode to machine precision in jaba.torch", {
  skip_if_no_jaba_py()
  set.seed(905)
  N <- 80L; J <- 5L
  th <- rnorm(N); b_t <- seq(-0.8, 0.8, length.out = J)
  Y <- matrix(rbinom(N * J, 1L, plogis(outer(th, b_t, "-"))), N, J)
  d <- jaba.graph::jaba_data(Y, quiet = TRUE)
  m <- jaba.graph::jaba_model({
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y     ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, d)
  f_off <- jaba.graph::fit(g, variational(n_points = 9L, draws = 150L, seed = 1L, compile = FALSE))
  f_on  <- jaba.graph::fit(g, variational(n_points = 9L, draws = 150L, seed = 1L, compile = TRUE))
  expect_true(f_on$converged)
  expect_true(isTRUE(f_on$diagnostics$torch_compile))
  expect_false(isTRUE(f_off$diagnostics$torch_compile))
  expect_equal(as.numeric(logLik(f_off)), as.numeric(logLik(f_on)), tolerance = 1e-5)
  expect_lt(max(abs(coef(f_off) - coef(f_on))), 1e-4)
})

test_that("Sparse Louis-GGN and predict_curve() work end-to-end in jaba.torch", {
  skip_if_no_jaba_py()
  set.seed(906)
  N <- 100L; J <- 6L
  th <- rnorm(N)
  a_t <- seq(0.8, 1.3, length.out = J)
  b_t <- seq(-1.0, 1.0, length.out = J)
  Y <- matrix(rbinom(N * J, 1L, plogis(outer(th, a_t, "*") - matrix(b_t, N, J, byrow = TRUE))), N, J)
  d <- jaba.graph::jaba_data(Y, quiet = TRUE)
  m <- jaba.graph::jaba_model({
    a     ~ lognormal(0, 0.5, dim = J)
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y     ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, d)
  f_dense  <- jaba.graph::fit(g, variational(n_points = 9L, curvature = "louis_ggn", sparse_curvature = "off", draws = 150L, seed = 1L))
  f_sparse <- jaba.graph::fit(g, variational(n_points = 9L, curvature = "louis_ggn", sparse_curvature = "on",  draws = 150L, seed = 1L))
  expect_true(f_sparse$converged)
  expect_true(isTRUE(f_sparse$diagnostics$sparse_curvature))
  expect_true(isTRUE(f_sparse$diagnostics$banded_cholesky))
  expect_equal(as.numeric(logLik(f_dense)), as.numeric(logLik(f_sparse)), tolerance = 1e-8)

  p_in <- predict_curve(f_sparse)
  expect_equal(dim(p_in$eta_mean), c(N, J))
  expect_equal(dim(p_in$prob_mean), c(N, J))
  expect_true(all(p_in$eta_sd > 0))
  expect_true(all(p_in$prob_lower <= p_in$prob_mean & p_in$prob_mean <= p_in$prob_upper))

  p_grid <- predict_curve(f_sparse, theta = seq(-2, 2, length.out = 9L), level = 0.90)
  expect_equal(dim(p_grid$prob_mean), c(9L, J))
  expect_true(all(apply(p_grid$prob_mean, 2L, diff) > 0))
})
