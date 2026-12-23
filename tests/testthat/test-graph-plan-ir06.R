skip_if_not_installed("jaba.ir")

test_that("gen_model attaches compact ir_graph_plan, static nz_pattern, and positive ordered() inits", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(101)
  N <- 40L
  J <- 4L
  K <- 3L
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  th <- rnorm(N)
  y <- sample.int(K, N * J, replace = TRUE)
  dat <- list(N = N, J = J, K = K, Km1 = K - 1L, person = person, item = item, y = y)

  m <- jaba.ir::jaba_model({
    a ~ gamma(2, 2, dim = J) |> ordered()
    kappa ~ normal(0, 2, dim = c(J, Km1)) |> ordered()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ ordered_logistic(a[item] * theta[person], kappa[item, ], observed = TRUE)
  })
  gm <- jaba.torch:::gen_model(m, dat, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm))
  expect_identical(gm$graph_plan$elim_tree$kind, "independent_1d")
  expect_true(is.matrix(gm$nz_pattern))
  expect_identical(rownames(gm$nz_pattern), c("a", "kappa"))
  expect_true(gm$nz_pattern["a", "kappa"])

  # Positive-support ordered() parameter `a` initialized strictly positive and strictly increasing
  nat0 <- gm$transform$to_natural(gm$par)
  a0 <- as.numeric(nat0$a)
  expect_true(all(a0 > 0))
  expect_true(all(diff(a0) > 0))

  # dcatlogit discrete latent variable is auto-detected as marginalize by ir_auto_layers
  m_lca <- jaba.ir::jaba_model({
    g0 ~ normal(0, 2)
    b ~ normal(0, 2, dim = J)
    z ~ categorical(logit = k01 * g0, dim = N)
    y_bin ~ bernoulli(logit = 2 * z[person] - 3 - b[item], observed = TRUE)
  })
  dat_lca <- list(N = N, J = J, person = person, item = item, k01 = c(0, 1), y_bin = as.integer(y > 1L))
  gm_lca <- jaba.torch:::gen_model(m_lca, dat_lca, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm_lca))
  expect_identical(gm_lca$d, 0L)
  expect_identical(gm_lca$graph_plan$elim_tree$kind, "discrete_1d")
})

test_that("bifactor 1D Gauss-Hermite tree folding matches exact 3D quadrature and scales past 6 specific factors", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  # 1. Exact numerical equivalence against direct 3D Gauss-Hermite integration for B = 2 testlets
  set.seed(202)
  N <- 30L
  B <- 2L
  J <- 6L
  blk <- rep(seq_len(B), each = J / B)
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  ag_true <- seq(0.8, 1.3, length.out = J)
  as_true <- seq(0.5, 1.0, length.out = J)
  b_true <- seq(-0.8, 0.8, length.out = J)
  g_true <- rnorm(N)
  s_true <- matrix(rnorm(N * B), N, B)
  eta <- ag_true[item] * g_true[person] + as_true[item] * s_true[cbind(person, blk[item])] - b_true[item]
  y <- rbinom(N * J, 1L, plogis(eta))
  dat2 <- list(N = N, B = B, J = J, blk = blk, person = person, item = item, y = y)

  m_bf2 <- jaba.ir::jaba_model({
    ag ~ lognormal(0, 0.5, dim = J)
    as_sl ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    g ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    s ~ normal(0, 1, dim = c(N, B)) |> quadrature(points = 5)
    y ~ bernoulli(logit = ag[item] * g[person] + as_sl[item] * s[person, blk[item]] - b[item], observed = TRUE)
  })
  gm2 <- jaba.torch:::gen_model(m_bf2, dat2, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm2))
  expect_identical(gm2$d, 1L)
  expect_identical(gm2$points, 7L)
  expect_identical(gm2$graph_plan$elim_tree$kind, "bifactor")
  expect_identical(gm2$graph_plan$elim_tree$folded_spec, "s")
  expect_identical(gm2$graph_plan$elim_tree$folded_points, 5L)

  # Direct R evaluation of log-likelihood at arbitrary outer parameters on a fixed 1D g node vs 5-pt GH over s1, s2
  par_test <- list(
    ag = torch::torch_tensor(log(ag_true), dtype = torch::torch_float64()),
    as_sl = torch::torch_tensor(log(as_true), dtype = torch::torch_float64()),
    b = torch::torch_tensor(b_true, dtype = torch::torch_float64())
  )
  g_grid <- matrix(c(-1.1, 0.0, 0.85), nrow = N, ncol = 3L, byrow = TRUE)
  u_t <- torch::torch_tensor(g_grid, dtype = torch::torch_float64())$unsqueeze(3L)
  lj_got <- as.matrix(gm2$lj(par_test, u_t, gm2$data)$cpu())

  gh5 <- lumos::lumos_ghq_1d(5L)
  Y_mat <- matrix(y, nrow = N, ncol = J)
  lj_ref <- matrix(0, nrow = N, ncol = 3L)
  for (col_s in 1:3) {
    gv <- g_grid[, col_s]
    lp_g <- stats::dnorm(gv, 0, 1, log = TRUE)
    acc_b <- numeric(N)
    for (bb in seq_len(B)) {
      jj <- which(blk == bb)
      mat_m <- sapply(seq_len(5L), function(m) {
        zm <- gh5$nodes[m]
        ll <- matrix(0, N, length(jj))
        for (ii in seq_along(jj)) {
          j <- jj[ii]
          et <- ag_true[j] * gv + as_true[j] * zm - b_true[j]
          ll[, ii] <- Y_mat[, j] * plogis(et, log.p = TRUE) + (1 - Y_mat[, j]) * plogis(-et, log.p = TRUE)
        }
        rowSums(ll) + gh5$log_weights[m]
      })
      mx <- apply(mat_m, 1L, max)
      acc_b <- acc_b + mx + log(rowSums(exp(mat_m - mx)))
    }
    lj_ref[, col_s] <- lp_g + acc_b
  }
  expect_equal(lj_got, lj_ref, tolerance = 1e-12)

  # 2. High-dimensional bifactor with B = 8 testlets (1 + 8 = 9 > 6 latent dims per person) fits cleanly via d = 1 folding
  set.seed(203)
  N8 <- 60L
  B8 <- 8L
  J8 <- 16L
  blk8 <- rep(seq_len(B8), each = 2L)
  p8 <- rep(seq_len(N8), times = J8)
  i8 <- rep(seq_len(J8), each = N8)
  g8 <- rnorm(N8)
  s8 <- matrix(rnorm(N8 * B8, 0, 0.7), N8, B8)
  b8 <- seq(-1, 1, length.out = J8)
  y8 <- rbinom(N8 * J8, 1L, plogis(g8[p8] + 0.7 * s8[cbind(p8, blk8[i8])] - b8[i8]))
  dat8 <- list(N = N8, B = B8, J = J8, blk = blk8, person = p8, item = i8, y = y8)

  m_bf8 <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    g ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    s ~ normal(0, 0.7, dim = c(N, B)) |> quadrature(points = 5)
    y ~ bernoulli(logit = g[person] + s[person, blk[item]] - b[item], observed = TRUE)
  })
  fit8 <- jaba_fit(m_bf8, dat8, method = "mml", se = TRUE, checks = FALSE, threads = 1L)
  expect_s3_class(fit8, "lumos_fit")
  expect_identical(fit8$spec$module$d, 1L)
  expect_true(all(is.finite(coef(fit8, natural = TRUE))))
  expect_gt(stats::cor(coef(fit8, natural = TRUE), b8), 0.85)
})

test_that("per-variable rules unlock |> vi() and mixed vi() + quadrature() / laplace()", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(303)
  N <- 80L
  B <- 3L
  J <- 6L
  blk <- rep(seq_len(B), each = 2L)
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  b_true <- seq(-1.2, 1.2, length.out = J)
  g_true <- rnorm(N)
  s_true <- matrix(rnorm(N * B, 0, 0.6), N, B)
  y <- rbinom(N * J, 1L, plogis(g_true[person] + s_true[cbind(person, blk[item])] - b_true[item]))
  dat <- list(N = N, B = B, J = J, blk = blk, person = person, item = item, y = y)

  # 1. Pure unit-level |> vi() defaults jaba_fit() to method = "elbo" with d = 1
  m_vi <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> vi()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  fit_vi <- jaba_fit(m_vi, dat, se = FALSE, checks = FALSE, threads = 1L)
  expect_s3_class(fit_vi, "lumos_fit")
  expect_identical(fit_vi$spec$embedding, "learned")
  expect_identical(fit_vi$spec$objective, "elbo")
  expect_gt(stats::cor(coef(fit_vi, natural = TRUE), b_true), 0.9)

  # 2. Mixed g |> vi() + s |> quadrature(points = 5) folds s by 1D GH and learns g by VI
  m_mix_vi_q <- jaba.ir::jaba_model({
    b ~ normal(0, 2, dim = J)
    g ~ normal(0, 1, dim = N) |> vi()
    s ~ normal(0, 0.6, dim = c(N, B)) |> quadrature(points = 5)
    y ~ bernoulli(logit = g[person] + s[person, blk[item]] - b[item], observed = TRUE)
  })
  fit_vq <- jaba_fit(m_mix_vi_q, dat, se = FALSE, checks = FALSE, threads = 1L)
  expect_s3_class(fit_vq, "lumos_fit")
  expect_identical(fit_vq$spec$module$d, 1L)
  expect_identical(fit_vq$spec$module$vi_vars, "g")
  expect_identical(fit_vq$spec$module$graph_plan$elim_tree$folded_spec, "s")
  expect_gt(stats::cor(coef(fit_vq, natural = TRUE), b_true), 0.9)
})

test_that("d = 0 + laplace() CCREM exports compact psi_nz_pattern and skips dense H probe in lumos", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(404)
  G <- 30L
  J <- 6L
  N <- 240L
  school <- sample.int(G, N, replace = TRUE)
  item <- sample.int(J, N, replace = TRUE)
  u_t <- rnorm(G, 0, 0.7)
  b_t <- rnorm(J, 0, 0.5)
  y <- rpois(N, exp(0.3 + u_t[school] + b_t[item]))
  dat <- list(G = G, J = J, N = N, school = school, item = item, y = y)

  # Include deterministic intermediate eta[i] to verify deterministic DAG propagation in gen_psi_nz_pattern()
  m_ccrem <- jaba.ir::jaba_model({
    mu ~ normal(0, 2)
    su ~ lognormal(0, 0.5)
    sb ~ lognormal(0, 0.5)
    u ~ normal(0, su, dim = G) |> laplace()
    b ~ normal(0, sb, dim = J) |> laplace()
    eta <- mu + u[school] + b[item]
    y ~ poisson(log = eta, observed = TRUE)
  })
  gm <- jaba.torch:::gen_model(m_ccrem, dat, bayes = FALSE)
  expect_true(jaba.torch:::gen_ok(gm))
  expect_identical(gm$d, 0L)
  expect_true(is.list(gm$psi_nz_pattern))
  expect_identical(gm$psi_nz_pattern$q, G + J)
  expect_gt(length(gm$psi_nz_pattern$i), 0L)

  fit_hint <- jaba_fit(m_ccrem, dat, method = "mml", se = TRUE, checks = FALSE, threads = 1L)
  expect_s3_class(fit_hint, "lumos_fit")
  expect_true(isTRUE(fit_hint$records$psi_colour$used))
  expect_identical(fit_hint$records$psi_colour$source, "hint")
  expect_identical(fit_hint$records$psi_colour$n_dense_probe, 0L)

  # Compare against dense probe (nz_pattern disabled on module)
  gm_no_hint <- gm
  gm_no_hint$psi_nz_pattern <- NULL
  fit_dense <- lumos::lumos_setup(gm_no_hint, objective = "mml") |> lumos::lumos_fit(se = FALSE, threads = 1L)
  expect_identical(fit_dense$records$psi_colour$source, "dense")
  expect_gte(fit_dense$records$psi_colour$n_dense_probe, 1L)
  expect_equal(fit_hint$value, fit_dense$value, tolerance = 1e-8)
  expect_equal(coef(fit_hint, natural = TRUE)[1:3], coef(fit_dense, natural = TRUE)[1:3], tolerance = 1e-6)
})

test_that("2D correlated multi_normal MIRT stays on rows_hess fixed Hessian via TapeCut matmul", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(505)
  N <- 80L
  J <- 6L
  D <- 2L
  dim_of <- c(1L, 1L, 1L, 2L, 2L, 2L)
  person <- rep(seq_len(N), times = J)
  item <- rep(seq_len(J), each = N)
  R_true <- matrix(c(1, 0.5, 0.5, 1), 2, 2)
  th <- matrix(rnorm(N * D), N, D) %*% chol(R_true)
  b_true <- seq(-0.8, 0.8, length.out = J)
  eta <- th[cbind(person, dim_of[item])] - b_true[item]
  y <- rbinom(N * J, 1L, plogis(eta))
  dat <- list(N = N, J = J, D = D, person = person, item = item, dim_of = dim_of, y = y, mu0 = c(0, 0), sd0 = c(1, 1))

  m_mirt <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    R ~ lkj_corr(2, dim = D)
    theta ~ multi_normal(mu0, sd = sd0, corr = R, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item], observed = TRUE)
  })
  fit_mirt <- jaba_fit(m_mirt, dat, method = "mml", hessian = "fixed", se = TRUE, checks = FALSE, threads = 1L)
  expect_s3_class(fit_mirt, "lumos_fit")
  expect_identical(fit_mirt$records$hessian, "fixed")
  expect_null(fit_mirt$records$hessian_why)
  expect_true(all(is.finite(fit_mirt$se)))
})
