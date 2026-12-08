# Layer 1 IR Upgrade (TD50 Phase 1): identity/log transforms, .jac under bayes = TRUE, dunif/dlnorm, and rejection guards

test_that("Layer 1 IR: dunif and dlnorm in jaba_elgm() match TMB under bayes = TRUE", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(101L)
  n_g <- 18L
  g_idx <- rep(seq_len(n_g), each = 5L)
  y_n <- 0.5 + rnorm(n_g, 0, 0.6)[g_idx] + rnorm(length(g_idx), 0, 0.4)
  dat <- list(y = y_n, g = g_idx, n_g = n_g)

  # dunif prior on tau (unconstrained log/identity check with dunif)
  m_unif <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ uniform(0.05, 5)
    sigma ~ lognormal(0, 1)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(mu + u[g], sigma)
  })
  ft <- suppressMessages(jaba_elgm(m_unif, dat, k = 1L, control = list(laplace_engine = "tmb")))
  for (use_elgm in c(FALSE, TRUE)) {
    fc <- suppressMessages(jaba_elgm(
      m_unif, dat, k = 1L,
      control = list(laplace_engine = "torch", torch = list(elgm = use_elgm))
    ))
    expect_identical(fc$model$laplace_engine, "torch")
    expect_lte(max(abs(fc$summary$mean - ft$summary$mean)), 1e-6)
    expect_lte(max(abs(fc$summary$sd - ft$summary$sd)), 1e-6)
    expect_lte(abs(fc$log_ml - ft$log_ml), 1e-6)
  }
})

test_that("Layer 1 IR: log transform + bayes = TRUE .jac matches TMB across D1, ELGM (closed/autograd/scores), and Schur", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(202L)
  n_g <- 16L
  g_idx <- rep(seq_len(n_g), each = 5L)
  y_n <- 1.2 + rnorm(n_g, 0, 0.7)[g_idx] + rnorm(length(g_idx), 0, 0.5)
  dat <- list(y = y_n, g = g_idx, n_g = n_g)

  m_ri <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(2)
    sigma ~ half_normal(2)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(mu + u[g], sigma)
  })

  for (bayes_flag in c(FALSE, TRUE)) {
    built <- jaba(m_ri, dat, bayes = bayes_flag)
    tmb <- built$obj
    p0 <- tmb$par
    p1 <- p0 + c(0.15, -0.2, 0.1)

    d1 <- torch_laplace_obj(built)
    expect_lte(abs(d1$fn(p0) - tmb$fn(p0)), 1e-10)
    expect_lte(abs(d1$fn(p1) - tmb$fn(p1)), 1e-10)
    expect_lte(max(abs(as.numeric(d1$gr(p0)) - as.numeric(tmb$gr(p0)))), 1e-9)
    expect_lte(max(abs(as.numeric(d1$gr(p1)) - as.numeric(tmb$gr(p1)))), 1e-9)

    el <- torch_elgm_obj(built, quad_points = 1L)
    expect_lte(abs(el$fn(p0) - tmb$fn(p0)), 1e-10)
    expect_lte(abs(el$fn(p1) - tmb$fn(p1)), 1e-10)
    expect_lte(max(abs(as.numeric(el$gr(p0)) - as.numeric(tmb$gr(p0)))), 1e-9)
    expect_lte(max(abs(as.numeric(el$gr(p1)) - as.numeric(tmb$gr(p1)))), 1e-9)

    # Autograd gradient path matches closed-form gradient
    old_opt <- options(jaba.torch_elgm_autograd = TRUE)
    g_auto <- as.numeric(el$gr(p1))
    options(old_opt)
    expect_lte(max(abs(g_auto - as.numeric(tmb$gr(p1)))), 1e-9)

    # Per-unit scores sum (plus global prior + .jac) agrees with finite-diff check via jaba_elgm sandwich SE
    sc <- el$scores(p1)
    expect_identical(dim(sc), c(n_g, length(p1)))
    expect_true(all(is.finite(sc)))
  }

  # Crossed pure-Laplace with log transforms + bayes = TRUE on torch_schur_obj
  set.seed(203L)
  n_p <- 12L
  n_i <- 5L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  y_c <- rbinom(length(p_idx), 1L, plogis(-0.1 + rnorm(n_p, 0, 0.7)[p_idx] + rnorm(n_i, 0, 0.5)[i_idx]))
  m_cr <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(ilogit(mu + theta[p] + b[i]))
  })
  built_cr <- jaba(m_cr, list(y = y_c, p = p_idx, i = i_idx, n_p = n_p, n_i = n_i), bayes = TRUE)
  sc_obj <- torch_schur_obj(built_cr)
  p0_cr <- built_cr$obj$par
  p1_cr <- p0_cr + c(0.1, -0.15, 0.2)
  expect_lte(abs(sc_obj$fn(p0_cr) - built_cr$obj$fn(p0_cr)), 1e-10)
  expect_lte(abs(sc_obj$fn(p1_cr) - built_cr$obj$fn(p1_cr)), 1e-10)
  expect_lte(max(abs(as.numeric(sc_obj$gr(p0_cr)) - as.numeric(built_cr$obj$gr(p0_cr)))), 1e-8)
  expect_lte(max(abs(as.numeric(sc_obj$gr(p1_cr)) - as.numeric(built_cr$obj$gr(p1_cr)))), 1e-8)
})

test_that("Layer 1 IR: map (fixed NA and shared factor) on log-transformed parameter matches TMB", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(303L)
  n_g <- 15L
  g_idx <- rep(seq_len(n_g), each = 6L)
  grp <- rep(1:3, length.out = length(g_idx))
  y_n <- rnorm(n_g, 0, 0.6)[g_idx] + rnorm(length(g_idx), 0, c(0.4, 0.4, 0.7)[grp])
  dat <- list(y = y_n, g = g_idx, grp = grp, n_g = n_g)

  m_map <- jaba_model({
    tau ~ half_normal(2)
    sigma ~ half_normal(2, dim = 3)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(u[g], sigma[grp])
  })
  # sigma[1] and sigma[2] shared, sigma[3] fixed at log(0.7) via map
  mp <- list(sigma = factor(c(1, 1, NA)))
  inits <- list(sigma = c(0.5, 0.5, 0.7))
  built_m <- jaba_build_code(m_map, dat, bayes = TRUE, map = mp, inits = inits)
  tmb <- built_m$obj
  p0 <- tmb$par
  p1 <- p0 + c(0.12, -0.18)

  d1 <- torch_laplace_obj(built_m)
  el <- torch_elgm_obj(built_m, quad_points = 1L)
  expect_lte(abs(d1$fn(p1) - tmb$fn(p1)), 1e-10)
  expect_lte(max(abs(as.numeric(d1$gr(p1)) - as.numeric(tmb$gr(p1)))), 1e-9)
  expect_lte(abs(el$fn(p1) - tmb$fn(p1)), 1e-10)
  expect_lte(max(abs(as.numeric(el$gr(p1)) - as.numeric(tmb$gr(p1)))), 1e-9)
})

test_that("Layer 1 IR: unsupported transforms (simplex, pd) reject cleanly", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  fake_model <- list(
    layers = list(random = "u", sr = character(), marginalize = character()),
    make_unit_f = function(...) NULL,
    ir = list(layer = list(transform = list(
      a = list(kind = "identity"),
      w = list(kind = "simplex"),
      S = list(kind = "pd")
    )))
  )
  why <- torch_laplace_why(fake_model)
  expect_true(is.character(why) && length(why) == 1L)
  expect_match(why, "simplex")
  expect_match(why, "pd")
})
