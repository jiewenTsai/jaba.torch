test_that("GVEM on 1D 2PL IRT matches ML estimates and ELBO <= logLik", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(801)
  N <- 100L
  J <- 6L
  th_true <- rnorm(N, 0, 1)
  a_true <- seq(0.8, 1.8, length.out = J)
  b_true <- seq(-1.2, 1.2, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(a_true[g$item] * (th_true[g$person] - b_true[g$item])))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)

  m_2pl <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
  })
  inits <- list(a = rep(1.0, J), b = rep(0.0, J))

  fit_ml <- suppressWarnings(m_2pl |> fit(dat, method = "ml", inits = inits))
  fit_gvem <- suppressWarnings(m_2pl |> fit(dat, method = "gvem", inits = inits))

  expect_equal(fit_gvem$convergence, 0L)
  expect_lte(fit_gvem$elbo, as.numeric(logLik(fit_ml)) + 1e-3)
  expect_gt(cor(coef(fit_gvem), coef(fit_ml)), 0.98)
  expect_gt(cor(fit_gvem$variational$mean[, 1L], th_true), 0.78)
})

test_that("GVEM on 3D correlated MIRT (full cov + antithetic MC) recovers items and abilities", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(802)
  N <- 120L
  J <- 9L
  D <- 3L
  R_true <- matrix(c(
    1.0, 0.4, 0.3,
    0.4, 1.0, 0.5,
    0.3, 0.5, 1.0
  ), D, D)
  L_R <- chol(R_true)
  th_true <- matrix(rnorm(N * D), N, D) %*% L_R

  dim_of <- rep(1:3, each = 3L)
  a_true <- rep(c(1.1, 1.3, 1.5), 3L)
  b_true <- seq(-1.0, 1.0, length.out = J)

  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  eta <- a_true[g$item] * th_true[cbind(g$person, dim_of[g$item])] - b_true[g$item]
  y <- rbinom(nrow(g), 1L, plogis(eta))
  dat <- list(
    y = y, person = g$person, item = g$item, dim_of = dim_of,
    N = N, J = J, zero = rep(0, D), R_fix = R_true
  )

  m_3d <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ multi_normal(zero, cov = R_fix, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  })
  inits <- list(a = rep(1.0, J), b = rep(0.0, J))

  fit_3d <- suppressWarnings(
    jaba_gvem(m_3d, dat, inits = inits, cov = "full", n_mc = 16L, max_iter = 60L)
  )

  expect_equal(fit_3d$variational$rule, "mc")
  expect_equal(fit_3d$variational$cov_type, "full")
  expect_equal(dim(fit_3d$variational$mean), c(N, D))
  expect_equal(dim(fit_3d$variational$cov), c(N, D, D))
  expect_gt(tail(fit_3d$elbo_trace, 1L), fit_3d$elbo_trace[1L])

  b_hat <- fit_3d$par[names(fit_3d$par) == "b"]
  expect_gt(cor(b_hat, b_true), 0.85)
  for (d in seq_len(D)) {
    expect_gt(cor(fit_3d$variational$mean[, d], th_true[, d]), 0.60)
  }
})

test_that("GVEM supports cov = 'diag' and bayes = TRUE on 1D Rasch", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(803)
  N <- 60L
  J <- 5L
  th <- rnorm(N, 0, 1)
  b_true <- seq(-1, 1, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)

  m_rasch <- jaba({
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  fit_diag <- suppressWarnings(
    m_rasch |> fit(dat, method = "gvem", inits = list(b = rep(0, J)), cov = "diag", bayes = TRUE)
  )
  expect_equal(fit_diag$convergence, 0L)
  expect_true(is.finite(fit_diag$elbo))
  expect_equal(fit_diag$variational$cov_type, "diag")
  expect_null(fit_diag$variational$cov)
})
