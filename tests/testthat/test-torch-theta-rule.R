test_that("the default theta rule is RQMC only for 5 and 6 dimensions without points", {
  withr::local_options(jaba.torch.theta_rule = NULL)
  K <- function(d, points = NULL, n = 1000L, adaptive = TRUE, grid = FALSE) theta_is_K(d, n, points, adaptive, grid)
  expect_null(K(4L))
  expect_identical(K(5L), 512L)
  expect_identical(K(6L), 512L)
  expect_identical(K(5L, n = 50L), 256L)
  expect_identical(K(5L, n = 1e6), 4096L)
  expect_null(K(7L)) # unverified: torch_quad_obj() stops, as before
  expect_null(K(5L, points = 4L)) # below 32: Gauss-Hermite points per dimension
  expect_identical(K(5L, points = 1001L), 1002L)
  expect_null(K(5L, adaptive = FALSE))
  expect_null(K(5L, grid = TRUE))
  withr::local_options(jaba.torch.theta_rule = "gh")
  expect_null(K(5L))
})

test_that("a 5-dimensional fit uses RQMC by default and its quad_check uses a new randomisation", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed())
  withr::local_options(jaba.torch.theta_rule = NULL)
  set.seed(11)
  N <- 80L
  D <- 5L
  J <- 15L
  dm <- rep(seq_len(D), 3L)
  th <- matrix(rnorm(N * D), N)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, D = D, person = g$person, dim_of = dm[g$item], other = dm[g$item] %% D + 1L,
    y = rbinom(nrow(g), 1L, plogis(0.3 + 1.2 * th[cbind(g$person, dm[g$item])] + 0.5 * th[cbind(g$person, dm[g$item] %% D + 1L)])))
  m <- jaba_model({
    b ~ normal(0, 2)
    a ~ normal(1, 1)
    theta ~ normal(0, 1, dim = c(N, D)) |> integrate()
    y ~ bernoulli(logit = b + a * theta[person, dim_of] + 0.5 * theta[person, other])
  })
  ini <- list(a = 1, b = 0)
  f <- suppressMessages(jaba_fit(m, dat, method = "ml", inits = ini))
  expect_identical(f$quad_check$rule, "is")
  expect_identical(f$quad_check$q, 256L)
  expect_identical(f$quad_check$q2, 512L)
  expect_lt(abs(f$quad_check$diff_q_fit), 1e-3) # same seed: the fitted value is reproduced
  expect_gt(abs(f$quad_check$diff_2q_q), 0)
  expect_true(f$quad_check$ok)
  mc <- f$mc_error
  expect_identical(names(mc$sd), names(f$par))
  expect_true(all(mc$sd > 0) && mc$loglik_sd > 0)
  expect_equal(mc$ratio, mc$sd / sqrt(diag(f$vcov)), tolerance = 1e-6, ignore_attr = TRUE)
  expect_output(print(f), "Monte Carlo error")
  f_gh <- suppressMessages(jaba_fit(m, dat, method = "ml", inits = ini, points = 5L))
  expect_identical(f_gh$quad_check$rule, "product")
  expect_null(f_gh$mc_error)
  expect_lt(max(abs(f$par - f_gh$par) / sqrt(diag(f_gh$vcov))), 0.1)
})

test_that("an unknown theta rule is an error, not a silent fallback to auto", {
  withr::local_options(jaba.torch.theta_rule = "rqmc")
  expect_error(theta_is_K(5, 1000L, NULL, TRUE, FALSE), '"auto", "gh" or "is"', fixed = TRUE)
})
