test_that("dpcm, dtppcm, dbin_logit+laplace, loglik+lgamma, max(), and R-recycling match RTMB", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. dpcm (GPCM) & dtppcm (TPPCM)
  set.seed(1101)
  N <- 40L; J <- 4L; K <- 3L
  th <- rnorm(N)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- sample.int(K, nrow(g), replace = TRUE)
  dat_pcm <- list(y = y, person = g$person, item = g$item, N = N, J = J)

  m_gpcm <- jaba({
    a ~ pc_sd(2, 0.01, dim = J)
    delta ~ normal(0, 3, dim = c(J, K - 1L))
    theta ~ normal(0, 1, dim = N) |> integrate(points = 9)
    y ~ partial_credit(theta[person], delta[item, ], disc = a[item])
  })
  obj_gpcm <- as_objective(m_gpcm, dat_pcm, bayes = FALSE, adaptive = FALSE)
  rt_gpcm <- rtmb_proxy("gaps_gpcm", jaba_rtmb_build(m_gpcm, dat_pcm, bayes = FALSE))
  expect_true(is.finite(obj_gpcm$fn(rt_gpcm$obj$par)))
  eps <- 1e-6
  p0 <- obj_gpcm$par
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj_gpcm$fn(p0 + dp) - obj_gpcm$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(obj_gpcm$gr(p0) - g_fd)), 1e-6)

  m_tppcm <- jaba({
    a ~ normal(1, 2, dim = c(J, K - 1L))
    b ~ normal(0, 3, dim = c(J, K - 1L))
    theta ~ normal(0, 1, dim = N) |> integrate(points = 9)
    y ~ partial_credit(theta[person], b[item, ], disc = a[item, ])
  })
  obj_tp <- as_objective(m_tppcm, dat_pcm, bayes = FALSE, adaptive = FALSE)
  p_tp <- obj_tp$par
  g_tp_fd <- vapply(seq_along(p_tp), \(j) {
    dp <- numeric(length(p_tp)); dp[j] <- eps
    (obj_tp$fn(p_tp + dp) - obj_tp$fn(p_tp - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(obj_tp$gr(p_tp) - g_tp_fd)), 1e-6)

  # 2. dbin_logit + laplace (Seeds)
  set.seed(1102)
  n_plate <- 12L
  n_trials <- rep(20L, n_plate)
  x1 <- rep(c(0, 1), each = 6L)
  r_obs <- rbinom(n_plate, n_trials, plogis(-0.2 + 0.5 * x1 + rnorm(n_plate, 0, 0.4)))
  dat_bin <- list(r = r_obs, n = n_trials, x1 = x1, n_plate = n_plate)
  m_bin <- jaba({
    a0 ~ normal(0, 5)
    a1 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    b ~ normal(0, sig, dim = n_plate) |> laplace()
    r ~ binomial(n, logit = a0 + a1 * x1 + b)
  })
  obj_bin <- as_objective(m_bin, dat_bin, bayes = FALSE)
  rt_bin <- rtmb_proxy("gaps_bin", jaba_rtmb_build(m_bin, dat_bin, bayes = FALSE))
  p_b <- rt_bin$obj$par
  expect_lt(abs(obj_bin$fn(p_b) - rt_bin$obj$fn(p_b)), 1e-6)
  expect_lt(max(abs(obj_bin$gr(p_b) - as.numeric(rt_bin$obj$gr(p_b)))), 1e-5)

  # 3. loglik() + lgamma() & elementwise max(0, x) & R-recycling NRM / HETOP
  set.seed(1103)
  x_p <- rnorm(30)
  y_p <- rpois(30, exp(0.3 + 0.4 * pmax(0, x_p)))
  m_ll <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    eta <- b0 + b1 * max(0, x_p)
    y_p ~ loglik(y_p * eta - exp(eta) - lgamma(y_p + 1))
  })
  dat_ll <- list(y_p = y_p, x_p = x_p)
  obj_ll <- as_objective(m_ll, dat_ll, bayes = FALSE)
  rt_ll <- rtmb_proxy("gaps_ll", jaba_rtmb_build(m_ll, dat_ll, bayes = FALSE))
  expect_lt(abs(obj_ll$fn(rt_ll$obj$par) - rt_ll$obj$fn(rt_ll$obj$par)), 1e-8)
  expect_lt(max(abs(obj_ll$gr(rt_ll$obj$par) - as.numeric(rt_ll$obj$gr(rt_ll$obj$par)))), 1e-7)

  # R-recycling: (N, K) * (N) in NRM & (K) / (N) in HETOP
  dat_nrm <- list(y = y, person = g$person, item = g$item, N = N, J = J)
  m_nrm <- jaba({
    a ~ normal(0, 3, dim = c(J, K))
    c ~ normal(0, 3, dim = c(J, K))
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ categorical(logit = a[item, ] * theta[person] + c[item, ])
  })
  obj_nrm <- as_objective(m_nrm, dat_nrm, bayes = FALSE, adaptive = FALSE)
  expect_true(is.finite(obj_nrm$fn(obj_nrm$par)) && all(is.finite(obj_nrm$gr(obj_nrm$par))))

  dat_hetop <- list(y = sample.int(3L, 40L, replace = TRUE), g = rep(1:2, each = 20L), n_g = 2L)
  m_hetop <- jaba({
    mu ~ normal(0, 3, dim = n_g)
    s ~ pc_sd(2, 0.01, dim = n_g)
    cut ~ normal(0, 3, dim = 2L)
    y ~ ordered_probit(mu[g] / s[g], cutpoints = cut / s[g])
  })
  obj_h <- as_objective(m_hetop, dat_hetop, bayes = FALSE)
  rt_h <- rtmb_proxy("gaps_hetop", jaba_rtmb_build(m_hetop, dat_hetop, bayes = FALSE))
  expect_lt(abs(obj_h$fn(rt_h$obj$par) - rt_h$obj$fn(rt_h$obj$par)), 1e-8)
  expect_lt(max(abs(obj_h$gr(rt_h$obj$par) - as.numeric(rt_h$obj$gr(rt_h$obj$par)))), 1e-7)
})

test_that("Multi-sr 2D quad, 3D quad, and dinterval censoring have exact FD gradients", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. Multi-sr (z1 + z2) + right-censored dinterval
  set.seed(1104)
  N <- 25L; J <- 4L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y_bin <- rbinom(nrow(g), 1L, 0.5)
  limit <- rep(1.2, J)
  t_raw <- rnorm(nrow(g), 0.7, 0.5)
  is_cens <- t_raw > limit[g$item]
  t_obs <- pmin(t_raw, limit[g$item])
  t_cens <- ifelse(is_cens, 1L, 0L)
  t_limits <- cbind(rep(-100, nrow(g)), limit[g$item])

  dat_c <- list(
    y = y_bin, t = t_obs, limit = limit,
    person = g$person, item = g$item, N = N, J = J
  )
  m_cens <- jaba({
    d ~ normal(0, 3, dim = J)
    lam ~ pc_sd(2, 0.01, dim = J)
    xi ~ normal(0, 5, dim = J)
    sig ~ pc_sd(2, 0.01, dim = J)
    s_sp ~ pc_sd(2, 0.01)
    ab ~ normal(0, 1, dim = N) |> integrate(points = 5)
    sp ~ normal(0, s_sp, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = d[item] + lam[item] * ab[person])
    t ~ censor(normal(xi[item] - sp[person], sig[item]), upper = limit[item])
  })
  obj_c <- as_objective(m_cens, dat_c, bayes = FALSE, adaptive = FALSE)
  p0 <- obj_c$par
  g0 <- obj_c$gr(p0)
  eps <- 1e-6
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj_c$fn(p0 + dp) - obj_c$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g0 - g_fd)), 1e-6)

  # 2. 3D quadrature (theta[N, 3])
  set.seed(1105)
  N3 <- 20L; J3 <- 6L
  g3 <- expand.grid(person = seq_len(N3), item = seq_len(J3))
  dat_3 <- list(
    y = rbinom(nrow(g3), 1L, 0.5),
    person = g3$person, item = g3$item,
    dim_of = rep(1:3, each = 2L), N = N3, J = J3
  )
  m_3 <- jaba({
    b ~ normal(0, 3, dim = J3)
    theta ~ normal(0, 1, dim = c(N3, 3)) |> integrate(points = 3)
    y ~ bernoulli(logit = theta[person, dim_of[item]] - b[item])
  })
  obj_3 <- as_objective(m_3, dat_3, bayes = FALSE, adaptive = FALSE)
  p3 <- obj_3$par
  g3_t <- obj_3$gr(p3)
  g3_fd <- vapply(seq_along(p3), \(j) {
    dp <- numeric(length(p3)); dp[j] <- eps
    (obj_3$fn(p3 + dp) - obj_3$fn(p3 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g3_t - g3_fd)), 1e-6)
})

test_that("BUGS golden audit fixes: inverse, recursive determ, scalar dordlogit, ZI dpois, 2D dcat, batched 3D dmnorm", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. inverse() + dmnorm(prec = W) + dwish
  set.seed(1201)
  y_mv <- matrix(rnorm(40), 20, 2)
  code_inv <- quote({
    W[1:2, 1:2] ~ dwish(R[1:2, 1:2], 5)
    for (i in 1:N) y[i, 1:2] ~ dmnorm(mu[1:2], prec = W[1:2, 1:2])
  })
  ir_inv <- jaba.ir::ir_compile(code_inv, list(y = y_mv, N = 20L, R = diag(2), mu = c(0, 0)),
    inits = list(W = diag(2)))
  ir_inv <- jaba.ir::ir_layer(ir_inv, list(y = y_mv), fixed = "W", pd_par = "W", bayes = TRUE)
  obj_inv <- torch_outer_obj(torch_program(ir_inv), he_mode = "none")
  expect_true(is.finite(obj_inv$fn(obj_inv$par)))
  expect_true(all(is.finite(obj_inv$gr(obj_inv$par))))

  # 2. Recursive determ (cut[k+1] <- cut[k] + gap[k]) + scalar eta in dordlogit
  y_ord <- sample.int(3L, 30L, replace = TRUE)
  code_ord <- quote({
    c1 ~ dnorm(0, sd = 5)
    gap ~ dexp(1)
    cut[1] <- c1
    for (k in 1:1) cut[k + 1] <- cut[k] + gap
    for (i in 1:N) y[i] ~ dordlogit(0, cut[1:2])
  })
  ir_ord <- jaba.ir::ir_compile(code_ord, list(y = y_ord, N = 30L), inits = list(c1 = -0.5, gap = 1))
  ir_ord <- jaba.ir::ir_layer(ir_ord, list(y = y_ord), fixed = c("c1", "gap"), log_par = "gap", bayes = TRUE)
  obj_ord <- torch_outer_obj(torch_program(ir_ord), he_mode = "none")
  expect_true(is.finite(obj_ord$fn(obj_ord$par)))
  expect_true(all(is.finite(obj_ord$gr(obj_ord$par))))

  # 3. Zero-inflated dpois (lambda = 0 when z = 1) with discrete marginalization
  y_zip <- c(rep(0L, 15L), rpois(15L, 2))
  code_zip <- quote({
    g0 ~ dnorm(0, sd = 5)
    b0 ~ dnorm(0, sd = 5)
    for (i in 1:N) {
      z0[i] ~ dbern(ilogit(g0))
      y[i] ~ dpois(exp(b0) * (1 - z0[i]))
    }
  })
  ir_zip <- jaba.ir::ir_compile(code_zip, list(y = y_zip, N = 30L), inits = list(g0 = 0, b0 = 0.5))
  ir_zip <- jaba.ir::ir_layer(ir_zip, list(y = y_zip), fixed = c("g0", "b0"), marginalize = "z0", bayes = TRUE)
  obj_zip <- torch_enum_obj(torch_program(ir_zip), he_mode = "none")
  expect_true(is.finite(obj_zip$fn(obj_zip$par)))
  expect_true(all(is.finite(obj_zip$gr(obj_zip$par))))

  # 4. 2D dcat + 3D array slicing + partial determ inherited from outer_steps
  set.seed(1202)
  y_cat <- matrix(sample.int(3L, 20L, replace = TRUE), 10L, 2L)
  code_cat <- quote({
    for (j in 1:J) a[j] ~ dlnorm(0, sdlog = 1)
    for (p in 1:P) {
      theta[p] ~ dnorm(0, sd = 1)
      for (j in 1:J) {
        e[p, j, 1] <- exp(a[j] * theta[p])
        e[p, j, 2] <- exp(-a[j] * theta[p])
        e[p, j, 3] <- 1
        for (k in 1:3) pc[p, j, k] <- e[p, j, k] / sum(e[p, j, 1:3])
        y[p, j] ~ dcat(pc[p, j, 1:3])
      }
    }
  })
  ir_cat <- jaba.ir::ir_compile(code_cat, list(y = y_cat, P = 10L, J = 2L),
    inits = list(a = c(1, 1), theta = rep(0, 10L)))
  ir_cat <- jaba.ir::ir_layer(ir_cat, list(y = y_cat), fixed = "a", sr = "theta", log_par = "a", bayes = FALSE)
  obj_cat <- torch_quad_obj(torch_program(ir_cat), points = 11L, adaptive = TRUE, he_mode = "none")
  expect_true(is.finite(obj_cat$fn(obj_cat$par)))
  expect_lt(obj_cat$fn(obj_cat$par), 40)
  expect_true(all(is.finite(obj_cat$gr(obj_cat$par))))
})
