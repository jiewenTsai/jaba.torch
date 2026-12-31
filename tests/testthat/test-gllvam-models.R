# End-to-end GLLVAM accuracy tests + PSIS Pareto-k sign check + NA/edge-case tests

test_that("PSIS GPD Pareto-k has exact positive sign on heavy tails and small k on Gaussian weights", {
  skip_if_no_jaba_py()
  py <- jaba_py_python()
  py_root <- system.file("python", package = "jaba.torch")
  old_pp <- Sys.getenv("PYTHONPATH", unset = "")
  new_pp <- if (nzchar(old_pp)) paste(py_root, old_pp, sep = .Platform$path.sep) else py_root

  code <- paste(
    "import numpy as np, json",
    "from jaba_py import psis_smooth_log_weights",
    "rng = np.random.default_rng(123)",
    "# Heavy Pareto(alpha=1 -> true k=1.0) importance weights: k_hat MUST be > 0.7!",
    "w_heavy = rng.pareto(1.0, size=1000) + 1.0",
    "_, k_heavy, _ = psis_smooth_log_weights(np.log(w_heavy))",
    "# Benign light/normal importance ratios: k_hat MUST be < 0.25!",
    "lw_light = rng.normal(0.0, 0.3, size=1000)",
    "_, k_light, _ = psis_smooth_log_weights(lw_light)",
    "print(json.dumps({'k_heavy': k_heavy, 'k_light': k_light}))",
    sep = "\n"
  )
  out <- processx::run(py, args = c("-c", code), env = c("current", PYTHONPATH = new_pp, PYTHONDONTWRITEBYTECODE = "1"))
  expect_equal(out$status, 0L)
  res <- jsonlite::fromJSON(trimws(out$stdout))
  expect_gt(res$k_heavy, 0.7)
  expect_lt(res$k_light, 0.25)
})

test_that("2PL writing invariance (lognormal vs exp(la)), NA in y, and non-standard index column names", {
  skip_if_no_jaba_py()
  set.seed(101)
  N <- 250L; J <- 6L
  a_t <- exp(rnorm(J, 0, 0.3)); d_t <- rnorm(J, 0, 0.8); th_t <- rnorm(N)
  student <- rep(seq_len(N), each = J)
  question <- as.double(rep(seq_len(J), N)) # R double + non-standard name
  y <- rbinom(N * J, 1L, plogis(a_t[question] * th_t[student] - d_t[question]))
  # Inject missing observations (NA_integer_) to test pre-loglik NaN sanitization!
  y[c(3L, 17L, 55L)] <- NA_integer_
  dat <- list(y = y, student = student, question = question, N = N, J = J)

  mA <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = a[question] * theta[student] - d[question], observed = TRUE)
  })
  mB <- jaba.graph::jaba_model({
    la ~ normal(0, 0.5, dim = J)
    a <- exp(la)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = a[question] * theta[student] - d[question], observed = TRUE)
  })

  fA <- jaba.graph::fit(jaba.graph::jaba_graph(mA, dat) |> jaba.graph::integrate_out(theta), variational(n_points = 11L, draws = 400L, seed = 7L))
  fB <- jaba.graph::fit(jaba.graph::jaba_graph(mB, dat) |> jaba.graph::integrate_out(theta), variational(n_points = 11L, draws = 400L, seed = 7L))

  expect_true(fA$converged)
  expect_true(all(is.finite(coef(fA))))
  expect_equal(as.numeric(logLik(fA)), as.numeric(logLik(fB)), tolerance = 1e-8)
  expect_equal(unname(coef(fA)[sprintf("d[%d]", 1:J)]), unname(coef(fB)[sprintf("d[%d]", 1:J)]), tolerance = 1e-8)
  expect_gt(cor(jaba.graph::fit_scores(fA, "theta")$mean, th_t), 0.70)
})

test_that("Crossed Raters 3-layer REML, P-spline smooth_curve(), 3PL, and DINA C=8 all recover truth", {
  skip_if_no_jaba_py()

  # 1. Crossed Raters (3-layer REML + AGHQ)
  set.seed(202)
  N2 <- 250L; J2 <- 5L; R2 <- 6L
  b2_t <- seq(-0.8, 0.8, length.out = J2); u2_t <- rnorm(R2, 0, 0.45); th2_t <- rnorm(N2)
  p2 <- rep(seq_len(N2), each = J2); i2 <- rep(seq_len(J2), N2); r2 <- sample.int(R2, N2 * J2, replace = TRUE)
  y2 <- rbinom(N2 * J2, 1L, plogis(th2_t[p2] + u2_t[r2] + b2_t[i2]))
  m2 <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    s_u ~ half_normal(1)
    u ~ normal(0, s_u, dim = R)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person] + u[rater] + b[item], observed = TRUE)
  })
  f2 <- jaba.graph::fit(
    jaba.graph::jaba_graph(m2, list(y = y2, person = p2, item = i2, rater = r2, N = N2, J = J2, R = R2)) |>
      jaba.graph::integrate_out(theta, u),
    variational(n_points = 9L, outer_n_points = 5L, draws = 400L, seed = 202L)
  )
  expect_true(f2$converged)
  expect_gt(coef(f2)[["s_u"]], 0.1)
  expect_gt(cor(coef(f2)[sprintf("b[%d]", 1:J2)], b2_t), 0.90)

  # 2. P-spline smooth_basis() + smooth_curve()
  set.seed(401)
  N4 <- 200L; age4 <- runif(N4, 6, 18)
  wave_fn <- function(x) 0.8 * sin((x - 6) / 12 * 1.5 * pi)
  y4 <- 1.0 + wave_fn(age4) + rnorm(N4, 0, 0.45)
  sm4 <- jaba.graph::smooth_basis(age4, k = 10)
  m4 <- jaba.graph::jaba_model({
    level ~ normal(0, 5)
    slope ~ normal(0, 1)
    curve_sd ~ gamma(2, 2)
    sigma ~ half_normal(1)
    w ~ normal(0, curve_sd, dim = K)
    curve <- level + slope * line + wiggle %*% w
    y ~ normal(curve, sigma, observed = TRUE)
  })
  f4 <- jaba.graph::fit(
    jaba.graph::jaba_graph(m4, list(y = y4, line = sm4$line, wiggle = sm4$wiggle, K = sm4$K)) |>
      jaba.graph::integrate_out(w),
    variational(outer_n_points = 5L, draws = 400L, seed = 401L)
  )
  cv4 <- jaba.graph::smooth_curve(f4, sm4, at = seq(7, 17, by = 1))
  truth4 <- wave_fn(cv4$x) - mean(wave_fn(age4))
  expect_lt(sqrt(mean((cv4$curve - truth4)^2)), 0.20)
  expect_gte(mean(truth4 >= cv4$lower & truth4 <= cv4$upper), 0.70)

  # 3. 3PL IRT
  set.seed(505)
  N5 <- 400L; J5 <- 6L
  a5_t <- runif(J5, 1.0, 1.8); d5_t <- seq(-1.2, 1.2, length.out = J5); g5_t <- rep(0.22, J5)
  p5 <- rep(seq_len(N5), each = J5); i5 <- rep(seq_len(J5), N5)
  y5 <- rbinom(N5 * J5, 1L, g5_t[i5] + (1 - g5_t[i5]) * plogis(a5_t[i5] * rnorm(N5)[p5] - d5_t[i5]))
  m5 <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    g ~ beta(5, 17, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(g[item] + (1 - g[item]) * plogis(a[item] * theta[person] - d[item]), observed = TRUE)
  })
  f5 <- jaba.graph::fit(
    jaba.graph::jaba_graph(m5, list(y = y5, person = p5, item = i5, N = N5, J = J5)) |> jaba.graph::integrate_out(theta),
    variational(n_points = 11L, draws = 400L, seed = 505L)
  )
  expect_gt(cor(coef(f5)[sprintf("d[%d]", 1:J5)], d5_t), 0.90)
  expect_true(all(coef(f5)[sprintf("g[%d]", 1:J5)] > 0.05 & coef(f5)[sprintf("g[%d]", 1:J5)] < 0.45))

  # 4. DINA (K=3, C=8) discrete Layer 1 enumeration
  set.seed(606)
  N6 <- 350L; J6 <- 12L; C6 <- 8L
  A_prof <- as.matrix(expand.grid(a1 = 0:1, a2 = 0:1, a3 = 0:1))
  Q6 <- rbind(diag(3), diag(3), diag(3), c(1, 1, 0), c(1, 0, 1), c(0, 1, 1))
  eta6 <- matrix(0, C6, J6)
  for (cc in 1:C6) for (jj in 1:J6) eta6[cc, jj] <- as.numeric(all(A_prof[cc, ] >= Q6[jj, ]))
  pi6_t <- rep(1 / C6, C6); s6_t <- rep(0.12, J6); g6_t <- rep(0.15, J6)
  c6_t <- sample.int(C6, N6, replace = TRUE, prob = pi6_t)
  p6 <- rep(seq_len(N6), each = J6); i6 <- rep(seq_len(J6), N6)
  y6 <- rbinom(N6 * J6, 1L, eta6[cbind(c6_t[p6], i6)] * (1 - s6_t[i6]) + (1 - eta6[cbind(c6_t[p6], i6)]) * g6_t[i6])
  m6 <- jaba.graph::jaba_model({
    pi ~ dirichlet(alpha_prior)
    s ~ beta(2, 8, dim = J)
    g ~ beta(2, 8, dim = J)
    c ~ categorical(pi, dim = N)
    y ~ bernoulli(eta[c[person], item] * (1 - s[item]) + (1 - eta[c[person], item]) * g[item], observed = TRUE)
  })
  f6 <- jaba.graph::fit(
    jaba.graph::jaba_graph(m6, list(y = y6, person = p6, item = i6, eta = eta6, alpha_prior = rep(1.5, C6), N = N6, J = J6)) |>
      jaba.graph::integrate_out(c),
    variational(draws = 400L, seed = 606L)
  )
  expect_lt(abs(mean(coef(f6)[sprintf("s[%d]", 1:J6)]) - 0.12), 0.06)
  expect_lt(abs(mean(coef(f6)[sprintf("g[%d]", 1:J6)]) - 0.15), 0.06)
  expect_equal(sum(coef(f6)[sprintf("pi[%d]", 1:C6)]), 1.0, tolerance = 1e-6)
})

test_that("Growth 4D exercises outer PSIS with corrected Pareto-k sign", {
  skip_if_no_jaba_py()
  set.seed(303)
  N3 <- 180L; T3 <- 4L
  alpha3 <- rnorm(N3, 1.5, 0.8); beta3 <- rnorm(N3, 0.5, 0.35); tau3 <- rnorm(T3, 0, 0.25)
  p3 <- rep(seq_len(N3), each = T3); w3 <- rep(seq_len(T3), N3); time3 <- (w3 - 1) / 3
  y3 <- rnorm(N3 * T3, alpha3[p3] + beta3[p3] * time3 + tau3[w3], 0.5)
  m3 <- jaba.graph::jaba_model({
    mu_a ~ normal(0, 3); mu_b ~ normal(0, 2)
    s_a ~ half_normal(2); s_b ~ half_normal(1); s_t ~ half_normal(1); sigma ~ half_normal(1)
    tau ~ normal(0, s_t, dim = TT)
    alpha ~ normal(mu_a, s_a, dim = N)
    beta ~ normal(mu_b, s_b, dim = N)
    y ~ normal(alpha[person] + beta[person] * time + tau[wave], sigma, observed = TRUE)
  })
  f3 <- jaba.graph::fit(
    jaba.graph::jaba_graph(m3, list(y = y3, person = p3, wave = w3, time = time3, N = N3, TT = T3)) |>
      jaba.graph::integrate_out(alpha, beta, tau),
    variational(n_points = 5L, outer_method = "psis", outer_draws = 100L, draws = 300L, seed = 303L)
  )
  expect_equal(f3$diagnostics$outer_method, "psis")
  expect_lt(f3$diagnostics$pareto_k_h, 0.7)
  expect_lt(abs(coef(f3)[["sigma"]] - 0.5), 0.1)
  expect_lt(abs(coef(f3)[["s_a"]] - 0.8), 0.2)
})
