test_that("Tier-3b: dshash, dordprobit_cols, and dmnorm_rows match RTMB on fn and gr", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  td <- make_t_dist(list(n_x = 0L, xcache = list()))

  # 1. Direct density checks (< 1e-12)
  x_sh <- c(-1.5, 0.2, 2.3)
  expect_lt(
    max(abs(as.numeric(td$dshash(tt(x_sh), 0.5, 1.3, 0.4, 0.8)) -
      rtmb_ref("tier3b_dshash", RTMB::dSHASHo(x_sh, 0.5, 1.3, 0.4, 0.8, log = TRUE)))),
    1e-12
  )

  x_op <- c(1L, 2L, 3L)
  eta_op <- tt(c(-0.4, 0.2, 0.9))
  c1 <- tt(-0.5); c2 <- tt(0.7)
  expect_lt(
    max(abs(as.numeric(td$dordprobit_cols(x_op, eta_op, c1, c2)) -
      as.numeric(td$dordprobit(x_op, eta_op, tt(c(-0.5, 0.7)))))),
    1e-12
  )

  X_mv <- matrix(c(0.2, -0.5, 1.1, 0.4, -0.2, 0.7), 3, 2)
  mu_mv <- c(0.1, -0.3)
  S_mv <- matrix(c(1.4, 0.3, 0.3, 0.9), 2, 2)
  expect_lt(
    max(abs(as.numeric(td$dmnorm_rows(tt(X_mv), tt(mu_mv), tt(as.vector(S_mv)))) -
      rtmb_ref("tier3b_dmvnorm", RTMB::dmvnorm(sweep(X_mv, 2, mu_mv, "-"), c(0, 0), S_mv, log = TRUE)))),
    1e-12
  )

  # 2. End-to-end SHASH regression vs RTMB + ML fit
  set.seed(701)
  N <- 60L
  x <- rnorm(N)
  y <- 1.2 + 0.6 * x + 0.8 * sinh((asinh(rnorm(N)) + 0.3) / 0.85)
  dat_sh <- list(y = y, x = x)
  m_sh <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    nu ~ normal(0, 2)
    tau ~ pc_sd(2, 0.01)
    y ~ shash(mu = b0 + b1 * x, sigma = sig, skew = nu, tail = tau)
  })
  inits_sh <- list(b0 = 1.0, b1 = 0.5, sig = 0.8, nu = 0.2, tau = 0.9)
  rtmb_sh <- rtmb_proxy("tier3b_shash", jaba_rtmb_build(m_sh, data = dat_sh, inits = inits_sh, bayes = FALSE))
  obj_sh <- as_objective(m_sh, data = dat_sh, inits = inits_sh, bayes = FALSE)
  p0 <- rtmb_sh$obj$par
  expect_lt(abs(obj_sh$fn(p0) - rtmb_sh$obj$fn(p0)), 1e-8)
  expect_lt(max(abs(obj_sh$gr(p0) - as.numeric(rtmb_sh$obj$gr(p0)))), 1e-7)

  fit_sh <- suppressWarnings(m_sh |> fit(dat_sh, method = "ml", inits = inits_sh))
  expect_equal(fit_sh$convergence, 0L)
  expect_true(is.finite(as.numeric(logLik(fit_sh))))

  # 3. End-to-end ordered_probit vs RTMB
  set.seed(702)
  N2 <- 50L
  x2 <- rnorm(N2)
  eta2 <- 0.8 * x2
  pr <- cbind(pnorm(-0.7 - eta2), pnorm(0.7 - eta2) - pnorm(-0.7 - eta2), 1 - pnorm(0.7 - eta2))
  y2 <- apply(pr, 1, \(p) sample.int(3L, 1L, prob = p))
  dat_op <- list(y = y2, x = x2)
  m_op <- jaba({
    b ~ normal(0, 5)
    cut ~ normal(0, 5, dim = 2)
    y ~ ordered_probit(b * x, cutpoints = cut)
  })
  inits_op <- list(b = 0.6, cut = c(-0.6, 0.6))
  rtmb_op <- rtmb_proxy("tier3b_op", jaba_rtmb_build(m_op, data = dat_op, inits = inits_op, bayes = FALSE))
  obj_op <- as_objective(m_op, data = dat_op, inits = inits_op, bayes = FALSE)
  p_op <- rtmb_op$obj$par
  expect_lt(abs(obj_op$fn(p_op) - rtmb_op$obj$fn(p_op)), 1e-8)
  expect_lt(max(abs(obj_op$gr(p_op) - as.numeric(rtmb_op$obj$gr(p_op)))), 1e-7)
})

test_that("Tier-3b: Mixture Rasch (enumerate + integrate) matches FD gradient and converges", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(703)
  N <- 60L
  J <- 5L
  cls_true <- sample(1:2, N, replace = TRUE, prob = c(0.6, 0.4))
  th_true <- rnorm(N, ifelse(cls_true == 1L, -0.4, 0.5), 1.0)
  b_true <- cbind(seq(-1.0, 1.0, length.out = J), seq(1.0, -1.0, length.out = J))
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th_true[g$person] - b_true[cbind(g$item, cls_true[g$person])]))
  dat_mix <- list(y = y, person = g$person, item = g$item, N = N, J = J, C = 2L)

  m_mix <- jaba({
    pi ~ dirichlet(c(1, 1))
    b ~ normal(0, 3, dim = c(J, 2))
    cls ~ categorical(pi, dim = N) |> enumerate()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[person] - b[item, cls[person]])
  })
  inits_mix <- list(pi = c(0.55, 0.45), b = matrix(0, J, 2))

  obj_m <- as_objective(m_mix, data = dat_mix, inits = inits_mix, bayes = FALSE, adaptive = FALSE)
  p0 <- obj_m$par
  g0 <- obj_m$gr(p0)
  eps <- 1e-6
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj_m$fn(p0 + dp) - obj_m$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g0 - g_fd)), 1e-6)

  fit_m <- suppressWarnings(m_mix |> fit(dat_mix, method = "ml", inits = inits_mix, adaptive = FALSE))
  expect_equal(fit_m$convergence, 0L)
  expect_true(is.finite(as.numeric(logLik(fit_m))))
})
