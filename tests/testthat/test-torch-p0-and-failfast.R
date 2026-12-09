test_that("P0 density fixes: batched ddirch/dwish/dinvwish, float64 scalars, cloglog/zipois/weibull/dunif edge guards", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  td <- make_t_dist(list(n_x = 0L, xcache = list()))

  # 1. Batched (N, K) ddirch returns length-N vector matching per-row Dirichlet density to < 1e-14
  X_dir <- rbind(c(0.2, 0.5, 0.3), c(0.6, 0.1, 0.3), c(0.25, 0.25, 0.5))
  al_dir <- c(1.5, 2.5, 3.0)
  lp_dir <- as.numeric(td$ddirch(tt(X_dir), tt(al_dir)))
  ref_dir <- apply(X_dir, 1L, \(x) lgamma(sum(al_dir)) - sum(lgamma(al_dir)) + sum((al_dir - 1) * log(x)))
  expect_equal(length(lp_dir), 3L)
  expect_lt(max(abs(lp_dir - ref_dir)), 1e-14)

  # 2. Batched (N, p, p) dwish and dinvwish compute exact p = 2 per slice (not sqrt(N * p^2))
  X1 <- matrix(c(1.6, 0.2, 0.2, 1.3), 2, 2)
  X2 <- matrix(c(2.1, -0.3, -0.3, 0.9), 2, 2)
  S_mat <- matrix(c(1.8, 0.1, 0.1, 1.2), 2, 2)
  X_3d <- torch::torch_stack(list(tt(X1), tt(X2)), dim = 1L)
  w_b <- as.numeric(td$dwish(X_3d, 5, tt(S_mat)))
  w_1 <- as.numeric(td$dwish(tt(X1), 5, tt(S_mat))$item())
  w_2 <- as.numeric(td$dwish(tt(X2), 5, tt(S_mat))$item())
  expect_equal(length(w_b), 2L)
  expect_lt(max(abs(w_b - c(w_1, w_2))), 1e-13)

  iw_b <- as.numeric(td$dinvwish(X_3d, 6, tt(S_mat)))
  iw_1 <- as.numeric(td$dinvwish(tt(X1), 6, tt(S_mat))$item())
  iw_2 <- as.numeric(td$dinvwish(tt(X2), 6, tt(S_mat))$item())
  expect_lt(max(abs(iw_b - c(iw_1, iw_2))), 1e-13)

  # 3. Left-scalar float64 precision on dexp, dpc_sd, dpc_prec (< 1e-14, no ~1e-7 float32 demotion)
  x_v <- tt(0.73)
  expect_lt(abs(as.numeric(td$dexp(x_v, 0.3)$item()) - stats::dexp(0.73, 0.3, log = TRUE)), 1e-15)
  lam_pc <- -log(0.01) / 1.7
  expect_lt(abs(as.numeric(td$dpc_sd(x_v, 1.7, 0.01)$item()) - (log(lam_pc) - lam_pc * 0.73)), 1e-15)
  expect_lt(abs(as.numeric(td$dpc_prec(x_v, 1.7, 0.01)$item()) -
    (log(lam_pc / 2) - 1.5 * log(0.73) - lam_pc / sqrt(0.73))), 1e-14)

  # 4. dbern_cloglog & dbin_cloglog at extreme eta = 800 with x == size (no 0 * Inf = NaN in value or 2nd grad)
  et_hi <- tt(c(-12, 0.2, 800))$requires_grad_(TRUE)
  lp_cl <- td$dbern_cloglog(c(0, 1, 1), eta = et_hi)
  g1_cl <- torch::autograd_grad(lp_cl$sum(), et_hi, create_graph = TRUE)[[1L]]
  g2_cl <- torch::autograd_grad(g1_cl$sum(), et_hi)[[1L]]
  expect_true(all(is.finite(as.numeric(lp_cl$detach()))))
  expect_true(all(is.finite(as.numeric(g1_cl$detach()))))
  expect_true(all(is.finite(as.numeric(g2_cl$detach()))))

  lp_bcl <- td$dbin_cloglog(c(0, 3, 5), size = c(5, 5, 5), eta = et_hi)
  expect_true(all(is.finite(as.numeric(lp_bcl$detach()))))

  # 5. dzipois at lambda = 0, x = 0 and dweib at x = 0, shape = 1 (no 0 * -Inf = NaN)
  lp_zi0 <- as.numeric(td$dzipois(c(0, 2), lambda = c(0, 0), zi = c(0.25, 0.25)))
  expect_lt(abs(lp_zi0[1L] - 0), 1e-15)
  expect_true(is.infinite(lp_zi0[2L]) && lp_zi0[2L] < 0)

  lp_wb0 <- as.numeric(td$dweib(0, shape = 1, scale = 2.5)$item())
  expect_lt(abs(lp_wb0 - (-log(2.5))), 1e-15)

  # 6. dunif returns -Inf outside [min, max]
  lp_un <- as.numeric(td$dunif(c(-0.5, 0.5, 1.5), min = 0, max = 1))
  expect_true(is.infinite(lp_un[1L]) && lp_un[1L] < 0)
  expect_lt(abs(lp_un[2L] - 0), 1e-15)
  expect_true(is.infinite(lp_un[3L]) && lp_un[3L] < 0)
})

test_that("P0 program fixes: general truncation, double-masked censoring, half_normal/uniform bounds, tied map Jacobian, slicing/broadcasting", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. General truncation on normal(mu != 0, sd, lower = a, upper = b) + half-t prior
  set.seed(1401)
  y_tr <- pmin(pmax(rnorm(40, 1.2, 0.8), 0.2), 2.4)
  y_tr <- y_tr[y_tr > 0.21 & y_tr < 2.39]
  dat_tr <- list(y = y_tr)
  m_tr <- jaba({
    mu ~ normal(1, 2)
    sd ~ student_t(3, 0, 2, lower = 0)
    y ~ normal(mu, sd, lower = 0.2, upper = 2.4)
  })
  obj_tr <- as_objective(m_tr, dat_tr, inits = list(mu = 1.1, sd = 0.9), bayes = TRUE)
  expect_gt(obj_tr$lower[["sd"]], 0)
  p0 <- obj_tr$par
  # Hand-computed exact negative log-posterior
  mu0 <- p0[["mu"]]; sd0 <- p0[["sd"]]
  ll_ref <- sum(dnorm(y_tr, mu0, sd0, log = TRUE) - log(pnorm(2.4, mu0, sd0) - pnorm(0.2, mu0, sd0))) +
    dnorm(mu0, 1, 2, log = TRUE) +
    (dt(sd0 / 2, df = 3, log = TRUE) - log(2) + log(2))
  expect_lt(abs(obj_tr$fn(p0) - (-ll_ref)), 1e-11)
  # Check FD gradient matches AD gradient (verifying d/dmu and d/dsd of -log(Phi(b)-Phi(a)))
  eps <- 1e-6
  g_ad <- obj_tr$gr(p0)
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj_tr$fn(p0 + dp) - obj_tr$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g_ad - g_fd)), 1e-6)

  # Fit with half_normal and uniform bounds (including ELGM on bounded identity space)
  m_bu <- jaba({
    mu ~ uniform(-2, 4)
    sd ~ half_normal(2)
    y ~ normal(mu, sd)
  })
  fit_bu_ml <- jaba_fit(m_bu, list(y = y_tr), method = "ml", inits = list(mu = 1.0, sd = 0.8))
  expect_equal(fit_bu_ml$convergence, 0L)
  expect_gt(fit_bu_ml$par[["sd"]], 0)
  expect_true(fit_bu_ml$par[["mu"]] > -2 && fit_bu_ml$par[["mu"]] < 4)

  fit_bu_elgm <- jaba_fit(m_bu, list(y = y_tr), method = "elgm", k = 5L, inits = list(mu = 1.0, sd = 0.8))
  expect_true(is.finite(fit_bu_elgm$log_ml))
  expect_gt(fit_bu_elgm$summary$q025[fit_bu_elgm$summary$par == "sd"], 0)
  # True asymmetric quantiles: median != mean for skewed posterior SD
  sd_row <- fit_bu_elgm$summary[fit_bu_elgm$summary$par == "sd", ]
  expect_gt(abs(sd_row$q500 - sd_row$mean), 1e-5)

  # 2. Double-masked censoring (left, right, interval) on normal & lognormal has finite 1st/2nd derivatives
  y_c <- c(-0.5, 0.3, 1.2, 2.5, 0.8)
  m_cens <- jaba({
    mu ~ normal(0, 3)
    sd ~ pc_sd(2, 0.01)
    y ~ normal(mu, sd) |> censor(lower = 0.0, upper = 2.0)
  })
  obj_c <- as_objective(m_cens, list(y = y_c), bayes = TRUE, he_mode = "exact")
  expect_true(is.finite(obj_c$fn(obj_c$par)))
  expect_true(all(is.finite(obj_c$gr(obj_c$par))))
  expect_true(all(is.finite(obj_c$he(obj_c$par))))

  # 3. Tied map parameter single-counts log-Jacobian
  ir_tie <- jaba.ir::ir_compile(quote({
    for (j in 1:2) s[j] ~ dlnorm(0, sdlog = 1)
    for (i in 1:4) y[i] ~ dnorm(0, sd = s[grp[i]])
  }), data = list(y = c(-0.5, 0.4, -0.2, 0.6), grp = c(1L, 1L, 2L, 2L)), inits = list(s = c(1.5, 1.5)))
  ir_tie <- jaba.ir::ir_layer(ir_tie, list(y = c(-0.5, 0.4, -0.2, 0.6)),
    fixed = "s", log_par = "s", bayes = TRUE)
  prog_tie <- torch_program(ir_tie, map = list(s = factor(c(1L, 1L))))
  expect_equal(length(prog_tie$par), 1L)
  th0 <- log(1.5)
  nll_tie <- as.numeric(prog_tie$eval_total(tt(th0))$item())
  # 2 prior terms + 4 likelihood terms + ONE log-Jacobian th0 (not 2 * th0!)
  ref_tie <- -(2 * dlnorm(1.5, 0, 1, log = TRUE) + sum(dnorm(c(-0.5, 0.4, -0.2, 0.6), 0, 1.5, log = TRUE)) + th0)
  expect_lt(abs(nll_tie - ref_tie), 1e-13)

  # 4. Direct 3D indexing arr[i, j, k] and N == Km1 slicing + t_bcast mismatch error
  arr3 <- jtp_arr(tt(as.numeric(1:24)), c(2L, 3L, 4L))
  r3 <- array(as.numeric(1:24), c(2L, 3L, 4L))
  expect_equal(as.numeric(arr3[2, 3, 4]$item()), r3[2, 3, 4])
  expect_equal(as.numeric(arr3[1:2, 2, 3:4]), as.numeric(r3[1:2, 2, 3:4]))
  expect_error(t_bcast(tt(1:5), tt(1:4)), "incompatible 1D tensor lengths")

  # N == Km1 (3 observations with 3 cutpoints, i.e. 4 categories) must not mis-slice as diagonal!
  m_n3 <- jaba({
    cut ~ normal(0, 3, dim = c(2, 3))
    y ~ ordered_logistic(0, cut[item, ])
  })
  inits_c3 <- list(cut = rbind(c(-1, 0, 1), c(-0.8, 0.1, 1.2)))
  obj_n3 <- as_objective(m_n3, list(y = c(1L, 2L, 4L), item = c(1L, 2L, 1L)), inits = inits_c3, bayes = FALSE)
  expect_true(is.finite(obj_n3$fn(obj_n3$par)))
})

test_that("2D adaptive GHQ + q_batch, explicit grid(nodes = ...), vi() routing, Laplace unit scores/CPO, and PyMC jaba_check()", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. Explicit grid(nodes = ...) honors user grid
  set.seed(1402)
  N <- 30L; J <- 4L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(rnorm(N)[g$p] - seq(-1, 1, length.out = J)[g$i]))
  dat_g <- list(y = y, p = g$p, i = g$i, N = N, J = J, coarse = c(-2, 0, 2), fine = seq(-6, 6, by = 0.25))
  m_coarse <- jaba({
    b ~ normal(0, 3, dim = J)
    th ~ normal(0, 1, dim = N) |> grid(nodes = coarse)
    y ~ bernoulli(logit = th[p] - b[i])
  })
  m_fine <- jaba({
    b ~ normal(0, 3, dim = J)
    th ~ normal(0, 1, dim = N) |> grid(nodes = fine)
    y ~ bernoulli(logit = th[p] - b[i])
  })
  o_coarse <- as_objective(m_coarse, dat_g, bayes = FALSE)
  o_fine <- as_objective(m_fine, dat_g, bayes = FALSE)
  # Coarse 3-point grid and fine 49-point grid must produce distinct objectives (proving nodes are not discarded!)
  expect_gt(abs(o_coarse$fn(o_coarse$par) - o_fine$fn(o_fine$par)), 0.1)

  # 2. |> vi() routes jaba_fit() to GVA automatically
  m_vi <- jaba({
    b ~ normal(0, 3, dim = J)
    th ~ normal(0, 1, dim = N) |> vi()
    y ~ bernoulli(logit = th[p] - b[i])
  })
  fit_vi <- jaba_fit(m_vi, dat_g)
  expect_equal(fit_vi$method, "gva")

  # 3. 2D Adaptive GHQ (points = 5 => 25 adaptive nodes) matches 15-point reference on shifted/scaled 2D latent
  set.seed(1403)
  N2 <- 25L
  u_true <- cbind(rnorm(N2, 2.5, 0.3), rnorm(N2, -2.0, 0.3))
  g2 <- expand.grid(id = seq_len(N2), rep = 1:4)
  y1 <- rnorm(nrow(g2), u_true[g2$id, 1L], 0.4)
  y2 <- rnorm(nrow(g2), u_true[g2$id, 2L], 0.4)
  dat_2d <- list(y1 = y1, y2 = y2, id = g2$id, N2 = N2)
  m_2d <- jaba({
    mu1 ~ normal(0, 5)
    mu2 ~ normal(0, 5)
    u ~ normal(0, 1, dim = c(N2, 2)) |> quadrature(points = 5)
    y1 ~ normal(mu1 + 0.3 * u[id, 1], 0.4)
    y2 ~ normal(mu2 + 0.3 * u[id, 2], 0.4)
  })
  # Shifted data (mean ~ 2.5, -2.0) starting from mu1 = 0, mu2 = 0 forces conditional posterior u far from 0!
  o_ad <- as_objective(m_2d, dat_2d, inits = list(mu1 = 0, mu2 = 0), bayes = FALSE, adaptive = TRUE)
  # Analytical Gaussian marginal log-likelihood: each unit has y1_bar ~ N(mu1, 0.3^2 + 0.4^2/4) independently
  v_obs <- 0.4^2
  v_u <- 0.3^2
  ll_exact_1d <- function(yv, idv, muv) {
    sum(vapply(seq_len(N2), \(i) {
      yi <- yv[idv == i]
      S_i <- matrix(v_u, 4, 4) + diag(v_obs, 4)
      as.numeric(-2 * log(2 * pi) - 0.5 * determinant(S_i, logarithm = TRUE)$modulus -
        0.5 * crossprod(yi - muv, solve(S_i, yi - muv)))
    }, numeric(1)))
  }
  nll_exact <- -(ll_exact_1d(y1, g2$id, 0) + ll_exact_1d(y2, g2$id, 0))
  expect_lt(abs(o_ad$fn(c(0, 0)) - nll_exact), 1e-6)

  # 4. Block-diagonal |> laplace() exposes unit_ll_t -> jaba_scores & jaba_cpo work cleanly!
  m_lap <- jaba({
    b0 ~ normal(0, 5)
    sd_u ~ pc_sd(2, 0.01)
    u ~ normal(0, sd_u, dim = N2) |> laplace()
    y1 ~ poisson(log = b0 + u[id])
  })
  dat_lp <- list(y1 = rpois(nrow(g2), exp(0.5 + 0.4 * u_true[g2$id, 1L])), id = g2$id, N2 = N2)
  fit_lp <- jaba_fit(m_lap, dat_lp, method = "ml")
  sc_lp <- jaba_scores(fit_lp)
  expect_equal(dim(sc_lp), c(N2, 2L))
  expect_lt(max(abs(colSums(sc_lp) + fit_lp$objective$gr(fit_lp$par))), 1e-5)
  cpo_lp <- jaba_cpo(fit_lp, S = 40L, seed = 1L)
  expect_true(is.finite(cpo_lp$lpml))

  # 5. PyMC fail-fast jaba_check() rejections on invalid data, bad inits, and positive mixture symmetry_inits
  m_bern <- jaba({ p ~ beta(2, 2); y ~ bernoulli(p = p) })
  expect_error(jaba_check(m_bern, list(y = c(0, 1, 2))), "must be 0 or 1")

  m_pois <- jaba({ lam ~ lognormal(0, 1); y ~ poisson(lam) })
  expect_error(jaba_check(m_pois, list(y = c(0, -1, 3))), "non-negative integers")
  expect_error(jaba_check(m_pois, list(y = c(0, 1, 3)), inits = list(lam = -0.5)), "strictly positive")
  expect_error(jaba_check(m_pois, list(y = c(0, 1, 3)), inits = list(lamm = 1.0)), "unknown variable")

  m_gmm_pos <- jaba({
    pi ~ dirichlet(c(1, 1))
    mu ~ normal(0, 3, dim = 2)
    sig ~ pc_sd(2, 0.01, dim = 2)
    cls ~ categorical(pi, dim = 10) |> enumerate()
    y ~ normal(mu[cls], sig[cls])
  })
  chk_pos <- jaba_check(m_gmm_pos, list(y = rnorm(10)))
  expect_true(all(chk_pos$symmetry_inits$sig > 0))
  obj_pos <- as_objective(m_gmm_pos, list(y = rnorm(10)))
  expect_true(all(is.finite(obj_pos$par)))
})
