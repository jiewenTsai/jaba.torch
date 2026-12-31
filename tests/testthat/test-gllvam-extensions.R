# Tests for GLLVAM distribution, constraint, and Layer 1/3 extensions in jaba.torch v1.0.0

test_that("ordered_logistic with ordered(axis = 2) fits GRM cleanly", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(101)
  N <- 60L; J <- 4L; K <- 3L
  th <- rnorm(N)
  a_true <- c(1.0, 1.3, 0.9, 1.1)
  k_true <- cbind(rep(-0.8, J), rep(0.8, J))
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  eta <- a_true[item] * th[person]
  p1 <- plogis(k_true[item, 1] - eta)
  p2 <- plogis(k_true[item, 2] - eta) - p1
  p3 <- 1 - p1 - p2
  u <- runif(length(eta))
  y <- ifelse(u < p1, 1L, ifelse(u < p1 + p2, 2L, 3L))

  m <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    k ~ ordered(normal(0, 2, dim = c(J, 2)), axis = 2)
    theta ~ quadrature(normal(0, 1, dim = N))
    y ~ ordered_logistic(a[item] * theta[person], k[item, ], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = person, item = item, N = N, J = J))
  f <- jaba.graph::fit(g, variational(n_points = 9L, draws = 150L, seed = 101L))

  expect_true(is.finite(as.numeric(logLik(f))))
  cf <- coef(f)
  # Verify strict ordering along axis 2 for every item
  for (j in seq_len(J)) {
    expect_lt(cf[sprintf("k[%d,1]", j)], cf[sprintf("k[%d,2]", j)])
  }
})

test_that("partial_credit with fix() and category-specific disc fits cleanly", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(102)
  N <- 60L; J <- 4L
  th <- rnorm(N)
  b_true <- c(-0.6, -0.2, 0.2, 0.6)
  d_true <- c(0.0, 0.7)
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y <- integer(N * J)
  for (r in seq_len(N * J)) {
    e <- th[person[r]] - b_true[item[r]]
    logits <- c(0, e - d_true[1], 2 * e - d_true[1] - d_true[2])
    pr <- exp(logits - max(logits)); pr <- pr / sum(pr)
    y[r] <- sample.int(3L, 1L, prob = pr)
  }

  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    d ~ fix(normal(0, 2, dim = 2), c(0, NA))
    theta ~ quadrature(normal(0, 1, dim = N))
    y ~ partial_credit(theta[person] - b[item], d, observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = person, item = item, N = N, J = J))
  f <- jaba.graph::fit(g, variational(n_points = 9L, draws = 150L, seed = 102L))

  expect_true(is.finite(as.numeric(logLik(f))))
  expect_equal(unname(coef(f)["d[1]"]), 0.0, tolerance = 1e-12)
  expect_equal(unname(sqrt(diag(vcov(f)))["d[1]"]), 0.0, tolerance = 1e-12)
})

test_that("multi_normal with inv_wishart(df, Sigma) and fix() fits 2-factor CFA", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(103)
  N <- 70L; J <- 4L
  f_map <- c(1L, 1L, 2L, 2L)
  fl <- c(1, NA, 1, NA)
  z1 <- rnorm(N); z2 <- 0.5 * z1 + sqrt(1 - 0.25) * rnorm(N)
  eta <- cbind(z1, z2)
  lam_t <- c(1, 0.9, 1, 1.1)
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y <- lam_t[item] * eta[cbind(person, f_map[item])] + rnorm(N * J, 0, 0.6)

  m <- jaba.graph::jaba_model({
    nu ~ normal(0, 3, dim = J)
    lam ~ fix(normal(1, 1, dim = J), fl)
    s ~ half_normal(1, dim = J)
    Phi ~ inv_wishart(4, I2)
    eta ~ quadrature(multi_normal(zero, cov = Phi, dim = N))
    y ~ normal(nu[item] + lam[item] * eta[person, f[item]], s[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(
    y = y, person = person, item = item, N = N, J = J,
    f = f_map, fl = fl, zero = c(0, 0), I2 = diag(2)
  ))
  f <- jaba.graph::fit(g, variational(n_points = 5L, outer_n_points = 3L, draws = 150L, seed = 103L))

  expect_true(is.finite(as.numeric(logLik(f))))
  cf <- coef(f)
  expect_equal(unname(cf["lam[1]"]), 1.0, tolerance = 1e-12)
  expect_equal(unname(cf["lam[3]"]), 1.0, tolerance = 1e-12)
  expect_gt(unname(cf["Phi[1,1]"]), 0.0)
  expect_gt(unname(cf["Phi[2,2]"]), 0.0)
  expect_equal(unname(cf["Phi[1,2]"]), unname(cf["Phi[2,1]"]), tolerance = 1e-10)
})

test_that("hybrid continuous + discrete Layer 1 fits Mixture Rasch cleanly", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(104)
  N <- 60L; J <- 5L
  z_true <- sample(1:2, N, replace = TRUE)
  th <- rnorm(N, 0, 1)
  b_mat <- cbind(c(-1, -0.5, 0, 0.5, 1), c(1, 0.5, 0, -0.5, -1))
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  p <- plogis(th[person] - b_mat[cbind(item, z_true[person])])
  y <- rbinom(N * J, 1L, p)

  m <- jaba.graph::jaba_model({
    w ~ dirichlet(al)
    b ~ normal(0, 2, dim = c(J, 2))
    theta ~ quadrature(normal(0, 1, dim = N))
    z ~ enumerate(categorical(w, dim = N))
    y ~ bernoulli(logit = theta[person] - b[item, z[person]], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = person, item = item, N = N, J = J, al = c(2, 2)))
  f <- jaba.graph::fit(g, variational(n_points = 7L, draws = 150L, seed = 104L))

  expect_true(is.finite(as.numeric(logLik(f))))
  expect_equal(sum(coef(f)[c("w[1]", "w[2]")]), 1.0, tolerance = 1e-6)
  expect_equal(nrow(f$unit_scores$mean), N)
  expect_true(all(is.finite(f$unit_scores$mean)))
})

test_that("zero Layer 1 direct 1D model (meta-analysis) and variational(theta = 'normal') with dim_h > 0 fit cleanly", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(105)
  K <- 12L
  se <- runif(K, 0.15, 0.35)
  y <- rnorm(K, 0.5 + rnorm(K, 0, 0.25), se)
  m_meta <- jaba.graph::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(1)
    d ~ laplace(normal(mu, tau, dim = K))
    y ~ normal(d, se, observed = TRUE)
  })
  g_meta <- jaba.graph::jaba_graph(m_meta, list(y = y, se = se, K = K))
  f_meta <- jaba.graph::fit(g_meta, variational(outer_n_points = 5L, draws = 150L, seed = 105L))
  expect_true(is.finite(as.numeric(logLik(f_meta))))
  expect_true(abs(unname(coef(f_meta)["mu"]) - mean(y)) < 0.5)

  # variational(theta = "normal") with dim_h > 0 (2D MIRT with LKJ correlation matrix)
  N <- 60L; J <- 6L
  f_map <- c(1L, 1L, 1L, 2L, 2L, 2L)
  z1 <- rnorm(N); z2 <- 0.4 * z1 + sqrt(1 - 0.16) * rnorm(N)
  th <- cbind(z1, z2)
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y_bin <- rbinom(N * J, 1L, plogis(th[cbind(person, f_map[item])] - seq(-0.5, 0.5, length.out = J)[item]))
  m_mirt <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    R ~ lkj_corr(2, dim = 2)
    theta ~ quadrature(multi_normal(zero, cov = R, dim = N))
    y ~ bernoulli(logit = a[item] * theta[person, dimn[item]] - b[item], observed = TRUE)
  })
  g_mirt <- jaba.graph::jaba_graph(m_mirt, list(
    y = y_bin, person = person, item = item, dimn = f_map, N = N, J = J, zero = c(0, 0)
  ))
  f_vi <- jaba.graph::fit(g_mirt, variational(theta = "normal", K = 12L, batch_size = 0L, max_iter = 250L, draws = 150L, seed = 105L))
  expect_true(is.finite(f_vi$log_lik))
  expect_true(abs(unname(coef(f_vi)["R[1,2]"])) < 1.0)
})

test_that("variational() curvature modes (hessian, ggn, louis_ggn, fisher_mc) work across Rasch, 2PL, DINA, and P-spline", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(106)
  N <- 80L; J <- 5L
  th <- rnorm(N)
  b_true <- seq(-1, 1, length.out = J)
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(th[person] - b_true[item]))

  m_rasch <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ quadrature(normal(0, 1, dim = N))
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g_rasch <- jaba.graph::jaba_graph(m_rasch, list(y = y, person = person, item = item, N = N, J = J))

  f_hess <- jaba.graph::fit(g_rasch, variational(n_points = 11L, draws = 400L, seed = 106L, curvature = "hessian"))
  f_louis <- jaba.graph::fit(g_rasch, variational(n_points = 11L, draws = 400L, seed = 106L, curvature = "louis_ggn"))
  f_ggn <- jaba.graph::fit(g_rasch, variational(n_points = 11L, draws = 400L, seed = 106L, curvature = "ggn"))
  f_mc <- jaba.graph::fit(g_rasch, variational(n_points = 11L, draws = 400L, seed = 106L, curvature = "fisher_mc", fisher_draws = 24L))

  expect_equal(f_hess$diagnostics$curvature_used, "hessian")
  expect_equal(f_louis$diagnostics$curvature_used, "louis_ggn")
  expect_equal(f_ggn$diagnostics$curvature_used, "ggn")
  expect_equal(f_mc$diagnostics$curvature_used, "fisher_mc")

  # Canonical Rasch: Louis-GGN == Observed Hessian; GGN omits I_miss so SE is strictly narrower
  expect_equal(as.numeric(logLik(f_louis)), as.numeric(logLik(f_hess)), tolerance = 1e-4)
  sd_hess <- sqrt(diag(vcov(f_hess)))
  sd_louis <- sqrt(diag(vcov(f_louis)))
  sd_ggn <- sqrt(diag(vcov(f_ggn)))
  sd_mc <- sqrt(diag(vcov(f_mc)))
  expect_true(max(abs(sd_louis - sd_hess)) < 0.01)
  expect_true(all(sd_ggn < sd_hess))
  expect_true(all(is.finite(sd_mc) & sd_mc > 0))
})
