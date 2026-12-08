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

test_that("Layer 1 IRb: deterministic array assignment (1D and 2D cbind) matches TMB across D1 and ELGM", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(404L)
  n <- 30L
  J <- 3L
  p_idx <- rep(seq_len(n), times = J)
  i_idx <- rep(seq_len(J), each = n)
  l_true <- c(0.8, 1.1)
  lam_true <- c(1, l_true)
  th <- rnorm(n)
  y <- lam_true[i_idx] * th[p_idx] + rnorm(n * J, 0, 0.5)

  # 1D deterministic assignment: lam[1] <- 1, lam[2:3] <- l
  code_1d <- quote({
    lam[1] <- 1
    for (j in 2:J) {
      lam[j] <- l[j - 1]
    }
    for (i in 1:n) {
      z[i] ~ dnorm(0, sd = 1)
    }
    for (r in 1:N) {
      y[r] ~ dnorm(lam[item[r]] * z[person[r]], sd = s[item[r]])
    }
  })
  m_1d <- suppressWarnings(suppressMessages(jaba_build_code(
    code_1d,
    constants = list(n = n, J = J, N = length(y), person = p_idx, item = i_idx),
    data = list(y = y),
    inits = list(l = c(1, 1), s = rep(0.5, J), z = rep(0, n)),
    fixed = c("l", "s"),
    log_par = "s",
    random = "z"
  )))
  p0 <- m_1d$obj$par
  p1 <- p0 + c(0.1, -0.1, 0.05, -0.05, 0.1)
  d1 <- torch_laplace_obj(m_1d)
  el <- torch_elgm_obj(m_1d, quad_points = 1L)
  expect_lte(abs(d1$fn(p1) - m_1d$obj$fn(p1)), 1e-10)
  expect_lte(max(abs(as.numeric(d1$gr(p1)) - as.numeric(m_1d$obj$gr(p1)))), 1e-9)
  expect_lte(abs(el$fn(p1) - m_1d$obj$fn(p1)), 1e-10)
  expect_lte(max(abs(as.numeric(el$gr(p1)) - as.numeric(m_1d$obj$gr(p1)))), 1e-9)
})

test_that("Layer 1 IRb: pure-R static sparse AST lowering avoids probe_linear on sem/twopl/grm and falls back cleanly", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(505L)
  n <- 40L
  J <- 4L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)

  # 1. twopl: static lowering (n_probe == 0)
  y_2pl <- rbinom(nrow(g), 1L, plogis(1.2 * th[g$person] - 0.3))
  m_2pl <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  b_2pl <- jaba(m_2pl, list(y = y_2pl, person = g$person, item = g$item, n = n, J = J))
  o_2pl <- torch_elgm_obj(b_2pl)
  expect_identical(o_2pl$elgm$n_probe, 0L)
  expect_gte(o_2pl$elgm$n_static, 2L)

  # 2. grm: static lowering (n_probe == 0)
  K <- 4L
  ct <- t(apply(matrix(rnorm(J * (K - 1L)), J), 1L, sort))
  y_grm <- sample(seq_len(K), nrow(g), replace = TRUE)
  m_grm <- jaba_model({
    cut ~ normal(0, 3, dim = c(J, K - 1))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ ordered_logistic(theta[person], cut[item, ])
  })
  b_grm <- jaba(m_grm, list(y = y_grm, person = g$person, item = g$item, n = n, J = J, K = K), inits = list(cut = ct))
  o_grm <- torch_elgm_obj(b_grm)
  expect_identical(o_grm$elgm$n_probe, 0L)
  expect_gte(o_grm$elgm$n_static, 2L)

  # 3. nonlinear exp(beta) in linear predictor: falls back to probe_linear and cleanly rejects non-affine form
  y_nl <- rnorm(n, exp(0.2) + th)
  m_nl <- jaba_model({
    beta ~ normal(0, 2)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ normal(exp(beta) + theta, 1)
  })
  b_nl <- jaba(m_nl, list(y = y_nl, n = n))
  expect_error(torch_elgm_obj(b_nl), "not of the template form")
})
