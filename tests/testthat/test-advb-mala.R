test_that("jaba_draws runs preconditioned batched MALA accurately on conjugate normal hierarchy", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(123)
  n <- 50L
  tau <- 1.0
  sigma <- 1.0
  y <- rnorm(n, 0.7, sqrt(tau^2 + sigma^2))
  mod <- list(
    d = 1L,
    par = list(mu = jaba.torch:::advb_t(0)),
    data = list(y = jaba.torch:::advb_t(matrix(y, n, 1L))),
    lj = function(par, u, dat) {
      th <- u$squeeze(3L)
      -0.5 * (dat$y - th)$pow(2) / sigma^2 - 0.5 * log(2 * pi * sigma^2) -
        0.5 * th$pow(2) / tau^2 - 0.5 * log(2 * pi * tau^2)
    },
    prior = function(par) 0.5 * (par$mu / 2)^2 + 0.5 * log(2 * pi * 4)
  )
  # Wait: mu enters the prior of theta!
  mod$lj <- function(par, u, dat) {
    th <- u$squeeze(3L)
    -0.5 * (dat$y - th)$pow(2) / sigma^2 - 0.5 * log(2 * pi * sigma^2) -
      0.5 * (th - par$mu)$pow(2) / tau^2 - 0.5 * log(2 * pi * tau^2)
  }
  f <- mod |> advb_setup(points = 9L) |> advb_fit(se = TRUE, threads = 1L)
  old_t <- as.integer(torch::torch_get_rng_state()$cpu())
  res <- jaba_draws(f, n_chains = 8L, n_warmup = 80L, n_samples = 100L, seed = 1L, threads = 2L, units = TRUE, unit_draws = 80L)
  expect_identical(as.integer(torch::torch_get_rng_state()$cpu()), old_t)
  expect_s3_class(res, "advb_mala")
  v_post <- 1 / (n / (tau^2 + sigma^2) + 1 / 4)
  m_post <- v_post * (sum(y) / (tau^2 + sigma^2))
  expect_lt(abs(res$summary$mean[1] - m_post), 0.05)
  expect_lt(abs(res$summary$sd[1] - sqrt(v_post)), 0.04)
  expect_lt(res$summary$rhat[1], 1.05)
  expect_gt(cor(res$units$mean[, 1], y), 0.98)
})

test_that("batched multi-chain MALA matches sequential exactly for q = 0 and q > 0 (psi layer)", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(123)
  N <- 100L
  J <- 4L
  th <- rnorm(N)
  y <- matrix(rbinom(N * J, 1L, plogis(outer(th, c(1.0, 1.3, 0.9, 1.2)) - rep(c(-0.4, -0.1, 0.2, 0.5), each = N))), N, J)
  dat <- list(N = N, J = J, person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), y = as.integer(y))

  m0 <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  f0 <- jaba_fit(m0, dat, method = "map", se = TRUE, threads = 1L)
  r0_seq <- jaba_draws(f0, n_chains = 4L, n_warmup = 8L, n_samples = 10L, seed = 7L, threads = 1L)
  r0_bat <- jaba_draws(f0, n_chains = 4L, n_warmup = 8L, n_samples = 10L, seed = 7L, threads = 2L)
  expect_lt(max(abs(r0_seq$draws - r0_bat$draws)), 1e-10)

  m1 <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  f1 <- jaba_fit(m1, dat, method = "map", se = TRUE, threads = 1L)
  r1_seq <- jaba_draws(f1, n_chains = 4L, n_warmup = 8L, n_samples = 10L, seed = 7L, threads = 1L)
  r1_bat <- jaba_draws(f1, n_chains = 4L, n_warmup = 8L, n_samples = 10L, seed = 7L, threads = 2L)
  expect_lt(max(abs(r1_seq$draws - r1_bat$draws)), 1e-10)

  # Joint-space sampling via C++ mode "joint_fg"
  rj <- jaba_draws(f0, sampler = "mala", space = "joint", n_chains = 4L, n_warmup = 20L, n_samples = 30L, seed = 7L, threads = 2L, units = TRUE)
  expect_s3_class(rj, "advb_mala")
  expect_equal(rj$space, "joint")
  expect_equal(dim(rj$draws), c(30L, 4L, 2L * J))
  expect_equal(dim(rj$units$mean), c(N, 1L))
  expect_true(all(is.finite(rj$natural$summary$mean)))
})
