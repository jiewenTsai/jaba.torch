# High-dim VI (`variational(theta = "normal")`), full S3 contract (`predict`, `reliability`, `simulate`), and governance refusals

test_that("variational(theta = 'normal') works on 2PL and scale to 4D MIRT (d_theta = 4 > cvb cap)", {
  skip_if_no_jaba_py()
  set.seed(707)
  N <- 150L; J <- 8L
  th1 <- rnorm(N); th2 <- rnorm(N); th3 <- rnorm(N); th4 <- rnorm(N)
  b_t <- seq(-0.8, 0.8, length.out = J)
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  d_map <- ((i - 1L) %% 4L) + 1L
  eta <- ifelse(d_map == 1L, th1[p], ifelse(d_map == 2L, th2[p], ifelse(d_map == 3L, th3[p], th4[p]))) - b_t[i]
  y <- rbinom(N * J, 1L, plogis(eta))

  m4d <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    th1 ~ normal(0, 1, dim = N)
    th2 ~ normal(0, 1, dim = N)
    th3 ~ normal(0, 1, dim = N)
    th4 ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = w1 * th1[person] + w2 * th2[person] + w3 * th3[person] + w4 * th4[person] - b[item], observed = TRUE)
  })
  dat4d <- list(
    y = y, person = p, item = i, N = N, J = J,
    w1 = as.numeric(d_map == 1L), w2 = as.numeric(d_map == 2L),
    w3 = as.numeric(d_map == 3L), w4 = as.numeric(d_map == 4L)
  )
  g4d <- jaba.graph::jaba_graph(m4d, dat4d) |> jaba.graph::integrate_out(th1, th2, th3, th4)

  # variational() must refuse d_theta = 4 > 3 cleanly BEFORE spawning Python!
  expect_error(jaba.graph::fit(g4d, variational(theta = "exact")), "d_theta <= 3")

  # variational(theta = "normal") with one draw or several handles d_theta = 4 cleanly!
  fg <- jaba.graph::fit(g4d, variational(theta = "normal", K = 1L, max_iter = 250L, draws = 200L, seed = 707L))
  fi <- jaba.graph::fit(g4d, variational(theta = "normal", K = 8L, rule = "mc", batch_size = 100L, max_iter = 250L, draws = 200L, seed = 707L))
  fi_k1 <- jaba.graph::fit(g4d, variational(theta = "normal", K = 1L, rule = "mc", batch_size = 0L, max_iter = 250L, draws = 200L, seed = 707L))
  expect_gt(cor(coef(fg), b_t), 0.85)
  expect_gt(cor(coef(fi), b_t), 0.85)
  expect_gt(cor(coef(fi_k1), b_t), 0.80)
  expect_identical(fi$diagnostics$objective, "iwvi")
  expect_identical(fi_k1$diagnostics$objective, "elbo")
  expect_true(all(is.finite(diag(vcov(fg)))))
  expect_true(all(is.finite(diag(vcov(fi)))))

  # variational(theta = "normal", K > 1, rule = "gh") refuses d_theta = 4 > 3 cleanly; 1D-GH variational(theta = "normal", K = 1) scales to d_theta = 4!
  expect_error(jaba.graph::fit(g4d, variational(theta = "normal", K = 16L, rule = "gh")), "d_theta <= 3")
  fq4 <- jaba.graph::fit(g4d, variational(theta = "normal", K = 1L, rule = "gh", n_points = 11L, draws = 200L, seed = 707L))
  expect_gt(cor(coef(fq4), b_t), 0.85)
})

test_that("variational(theta = 'normal', rule = 'gh') match variational() tightly and are seed-invariant", {
  skip_if_no_jaba_py()
  set.seed(709)
  N <- 100L; J <- 6L
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  b_t <- seq(-1, 1, length.out = J)
  y <- rbinom(N * J, 1L, plogis(rnorm(N)[p] - b_t[i]))
  m <- jaba.graph::jaba_model({
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y     ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J))

  fc  <- jaba.graph::fit(g, variational(n_points = 11L, draws = 200L, seed = 1L))
  fq1 <- jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 11L, draws = 200L, seed = 1L))
  fq2 <- jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 11L, max_iter = 200L, draws = 200L, seed = 999L))
  fq_iw <- jaba.graph::fit(g, variational(theta = "normal", K = 16L, rule = "gh", n_points = 11L, max_iter = 200L, draws = 200L, seed = 1L))

  expect_true(fq1$converged)
  expect_true(fq_iw$converged)
  expect_identical(fq1$diagnostics$objective, "gvaq")
  expect_identical(fq2$diagnostics$objective, "gvaq")
  expect_identical(fq_iw$diagnostics$objective, "iwvi_gh")
  expect_identical(fq1$diagnostics$optimizer, "natural gradient, lbfgs")
  expect_equal(fq1$log_lik, fq2$log_lik, tolerance = 1e-6)
  expect_gte(fq_iw$log_lik, fq1$log_lik - 1e-4)
  expect_error(stats::logLik(fq1), "variational")
  expect_gt(cor(coef(fq1), coef(fc)), 0.995)
  expect_gt(cor(coef(fq_iw), coef(fc)), 0.995)

  # 2PL regression check: variational-anchored variational(theta = "normal", K>1, rule='gh') stays locked to variational() at 200 & 600 steps
  set.seed(710)
  N2 <- 150L; J2 <- 8L
  p2 <- rep(seq_len(N2), each = J2); i2 <- rep(seq_len(J2), N2)
  a2 <- exp(seq(-0.3, 0.3, length.out = J2)); b2 <- seq(-1, 1, length.out = J2)
  y2 <- rbinom(N2 * J2, 1L, plogis(a2[i2] * (rnorm(N2)[p2] - b2[i2])))
  m2 <- jaba.graph::jaba_model({
    a     ~ lognormal(0, 0.5, dim = J)
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y     ~ bernoulli(logit = a[item] * (theta[person] - b[item])) |> manifest()
  })
  g2 <- jaba.graph::jaba_graph(m2, list(y = y2, person = p2, item = i2, N = N2, J = J2))
  fc2 <- jaba.graph::fit(g2, variational(n_points = 11L, draws = 200L, seed = 1L))
  fw2 <- jaba.graph::fit(g2, variational(theta = "normal", K = 16L, rule = "gh", n_points = 11L, max_iter = 400L, draws = 200L, seed = 1L))
  expect_true(fw2$converged)
  expect_gt(cor(coef(fw2), coef(fc2)), 0.995)
  expect_lt(max(abs(coef(fw2) - coef(fc2))), 0.15)
})

test_that("full jaba.graph S3 contract works: coef, vcov, confint, logLik, nobs, predict, reliability, simulate", {
  skip_if_no_jaba_py()
  set.seed(808)
  N <- 80L; J <- 5L
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  y <- rbinom(N * J, 1L, plogis(rnorm(N)[p] - seq(-0.6, 0.6, length.out = J)[i]))
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |> jaba.graph::integrate_out(theta)
  f <- jaba.graph::fit(g, variational(n_points = 9L, draws = 200L, seed = 808L))

  expect_s3_class(f, "jaba_graph_fit")
  expect_s3_class(f, "jaba_torch_fit")
  expect_equal(length(coef(f)), J)
  expect_equal(dim(vcov(f)), c(J, J))
  expect_equal(dim(confint(f)), c(J, 2L))
  expect_s3_class(logLik(f), "logLik")
  expect_equal(stats::nobs(f), N)
  expect_error(stats::AIC(f), "maximum|mode|point") # Bayesian marginal fit blocks AIC!

  # fit_worlds() and fit_values() power predict(), reliability(), and simulate()!
  pr_th <- stats::predict(f, type = "theta")
  expect_equal(nrow(pr_th), N)
  pr_y <- stats::predict(f, type = "response")
  expect_equal(if (is.data.frame(pr_y) || is.matrix(pr_y)) nrow(pr_y) else length(pr_y), N * J)
  rel <- jaba.graph::reliability(f)
  expect_true(is.numeric(rel) || is.list(rel))
  sim <- stats::simulate(f, nsim = 2L)
  expect_equal(length(sim), 2L)
})

test_that("governance: zero elgm exports, zero *.jaba_graph_fit methods, and clean GLLVAM refusals", {
  ns <- asNamespace("jaba.torch")
  expect_false(exists("elgm", envir = ns, inherits = FALSE))
  expect_false(any(grepl("\\.jaba_graph_fit$", ls(ns, all.names = TRUE))))
  expect_error(variational(objective = "ml"), "objective")

  # Non-GLLVAM refusal runs purely offline without starting Python
  m_bad <- jaba.graph::jaba_model({
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person]^2, observed = TRUE)
  })
  g_bad <- jaba.graph::jaba_graph(m_bad, list(y = c(0L, 1L, 1L, 0L), person = c(1L, 1L, 2L, 2L), N = 2L)) |>
    jaba.graph::integrate_out(theta)
  expect_error(jaba.graph::fit(g_bad, variational()), "has_nonlinear_latent")
})
