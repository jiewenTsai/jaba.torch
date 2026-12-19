test_that("Preconditioned Batched MALA (method = 'mala' / grid = 'mala') recovers 10D LSAT7 2PL posterior SDs and integrates with torch_draws, jaba_post, and cut()", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(2L)

  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y); J <- ncol(Y)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item], observed = TRUE)
  })

  # Frozen 200k-draw IS gold standard from test-torch-elgm-level.R
  is_mean <- c(1.00160, 1.06905, 1.60886, 0.79229, 0.75987)
  is_sd <- c(0.17231, 0.16588, 0.28581, 0.13190, 0.14281)

  f_mala <- jaba_fit(m, dat, method = "mala",
    control = list(mala_chains = 8L, mala_warmup = 100L, mala_samples = 200L, mala_seed = 42L))

  expect_s3_class(f_mala, "jaba_torch_fit")
  expect_identical(f_mala$method, "elgm")
  expect_identical(f_mala$elgm_diag$grid, "mala")
  expect_equal(f_mala$elgm_diag$weight_cancel, 1.0)
  expect_equal(f_mala$elgm_diag$neg_weight_mass, 0.0)
  expect_lt(f_mala$elgm_diag$max_rhat, 1.08)
  expect_gt(f_mala$elgm_diag$min_ess, 120)

  a_orig <- f_mala$summary_orig[seq_len(J), ]
  expect_lt(max(abs(a_orig$mean - is_mean) / is_sd), 0.15)
  # Unlike k = 3 sparse grid (which systematically understates SDs at 0.93..0.97), MALA recovers full SD scale
  sd_ratio <- a_orig$sd / is_sd
  expect_true(all(sd_ratio > 0.90 & sd_ratio < 1.12))

  # Downstream ecosystem: torch_draws(), jaba_post(), jaba_log_lik()
  dr_auto <- torch_draws(f_mala, S = 200L, seed = 7L)
  expect_equal(dim(dr_auto), c(200L, 10L))
  p_post <- jaba_post(f_mala)
  expect_s3_class(p_post, "jaba_posterior")
  ll_mat <- jaba_log_lik(f_mala, S = 40L, seed = 7L)
  expect_equal(dim(ll_mat), c(40L, N))

  # Modular |> cut() with method = "mala" propagates real Stage-1 MALA posterior draws
  set.seed(2410)
  Nc <- 50L
  xc <- rnorm(Nc)
  z1 <- rnorm(Nc, 1.0, 0.4)
  y2 <- rnorm(Nc, 1.8 + 0.6 * xc, 0.6)
  m_cut <- jaba_model({
    psi ~ normal(0, 3) |> cut(from = z1, draws = 15)
    beta ~ normal(0, 3)
    z1 ~ normal(psi, 0.4, observed = TRUE)
    y2 ~ normal(psi + beta * xc, 0.6, observed = TRUE)
  })
  fc <- jaba_fit(m_cut, list(z1 = z1, y2 = y2, xc = xc), method = "mala",
    control = list(mala_chains = 4L, mala_warmup = 60L, mala_samples = 80L, mala_seed = 11L))
  expect_s3_class(fc, "jaba_torch_cut")
  expect_identical(fc$modular$stage1$elgm_diag$grid, "mala")
  expect_lt(abs(fc$modular$stage1$summary$mean[1L] - mean(z1)), 0.15)
})

test_that("Two-layer torch_laplace_quad activates self-verified cross-chain batched tensor MALA", {
  skip_if_no_torch()
  torch::torch_set_num_threads(2L)

  set.seed(2411)
  N <- 40L; J <- 4L; Tt <- 5L
  tt <- (seq_len(Tt) - 1) / (Tt - 1)
  eta <- rnorm(N, 0, 0.9)
  tau <- rnorm(Tt, 0, 0.45)
  b <- seq(-0.8, 0.8, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J), occ = seq_len(Tt))
  y <- rbinom(nrow(g), 1L, plogis(eta[g$person] + 0.6 * tt[g$occ] + tau[g$occ] - b[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, occ = g$occ, tt = tt, N = N, J = J, Tt = Tt)

  m2 <- jaba_model({
    sd_e ~ lognormal(0, 0.5)
    gam ~ normal(0, 3)
    b ~ normal(0, 3, dim = J)
    sd_t ~ pc_sd(1, 0.01)
    tau ~ normal(0, sd_t, dim = Tt) |> laplace()
    eta ~ normal(0, sd_e, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = eta[person] + gam * tt[occ] + tau[occ] - b[item], observed = TRUE)
  })

  f2 <- jaba_fit(m2, dat, method = "mala",
    control = list(mala_chains = 8L, mala_warmup = 100L, mala_samples = 150L, mala_seed = 19L))
  expect_s3_class(f2, "jaba_torch_fit")
  expect_identical(f2$backend, "torch_laplace_quad")
  expect_true(isTRUE(f2$elgm_diag$batched_tensor))
  expect_identical(f2$elgm_diag$rule, "precond_batched_mala_tensor")
  expect_lt(f2$elgm_diag$max_rhat, 1.08)
  expect_gt(f2$elgm_diag$min_ess, 80)

  # Three-level hierarchical nested school IRT (u[school] inside integrate() prior mean, is_block = TRUE)
  set.seed(2412)
  n_school <- 12L; n_person <- 144L; J3 <- 5L
  school <- rep(seq_len(n_school), each = n_person %/% n_school)
  u_s <- rnorm(n_school, 0, 0.85)
  th_p <- rnorm(n_person, u_s[school], 0.80)
  b3 <- seq(-0.8, 0.8, length.out = J3)
  g3 <- expand.grid(person = seq_len(n_person), item = seq_len(J3))
  y3 <- rbinom(nrow(g3), 1L, plogis(th_p[g3$person] - b3[g3$item]))
  dat3 <- list(y = y3, person = g3$person, item = g3$item, school = school,
    n_school = n_school, n_person = n_person, J3 = J3)

  m3 <- jaba_model({
    b ~ normal(0, 3, dim = J3)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(0, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n_person) |> quadrature(points = 7)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  f3 <- jaba_fit(m3, dat3, method = "mala",
    control = list(mala_chains = 8L, mala_warmup = 100L, mala_samples = 150L, mala_seed = 23L))
  expect_identical(f3$backend, "torch_laplace_quad")
  expect_true(isTRUE(f3$elgm_diag$batched_tensor))
  expect_true(isTRUE(f3$elgm_diag$diag_tau))
  expect_equal(as.numeric(f3$mcmc$draws), as.numeric(f3$mcmc$draws_mat))
  expect_lt(f3$elgm_diag$max_rhat, 1.08)
  expect_gt(f3$elgm_diag$min_ess, 80)

  # Two-layer Gaussian outcome (tests float64 scalar log2pi parity and exact Markovian determinism)
  set.seed(2415)
  n_p4 <- 30L; J4 <- 4L
  g4 <- expand.grid(person = seq_len(n_p4), item = seq_len(J4))
  y4 <- 0.5 + rnorm(n_p4, 0, 0.7)[g4$person] + rnorm(J4, 0, 0.5)[g4$item] + rnorm(nrow(g4), 0, 0.6)
  m4 <- jaba_model({
    mu ~ normal(0, 3)
    se_y ~ half_normal(2)
    su ~ half_normal(2)
    u ~ normal(0, su, dim = J4) |> laplace()
    theta ~ normal(0, 1, dim = n_p4) |> quadrature(points = 7)
    y ~ normal(mu + theta[person] + u[item], se_y, observed = TRUE)
  })
  f4 <- jaba_fit(m4, list(y = y4, person = g4$person, item = g4$item, n_p4 = n_p4, J4 = J4),
    method = "mala", control = list(mala_chains = 8L, mala_warmup = 60L, mala_samples = 80L, mala_seed = 29L))
  expect_true(isTRUE(f4$elgm_diag$batched_tensor))
  expect_lt(f4$elgm_diag$max_rhat, 1.08)
})
