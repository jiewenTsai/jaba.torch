test_that("Step 4D: generic Laplace uses the block structure for a GLMM, the Schur structure for a CCREM, and padded blocks for unequal sizes", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. Block-diagonal logistic GLMM: the generic Laplace detects one block per group (P4a; was the elgm template)
  set.seed(2401)
  G <- 25L
  n_per <- 10L
  N <- G * n_per
  grp <- rep(seq_len(G), each = n_per)
  x <- rnorm(N)
  u_true <- rnorm(G, 0, 0.8)
  y <- rbinom(N, 1L, plogis(-0.3 + 0.7 * x + u_true[grp]))
  dat_glmm <- list(y = y, x = x, grp = grp, G = G)

  m_glmm <- jaba({
    b0 ~ normal(0, 3)
    b1 ~ normal(0, 3)
    sd_u ~ pc_sd(2, 0.01)
    u ~ normal(0, sd_u, dim = G) |> laplace()
    y ~ bernoulli(logit = b0 + b1 * x + u[grp])
  })

  obj_fast <- as_objective(m_glmm, dat_glmm, bayes = TRUE)
  expect_equal(obj_fast$env$backend, "torch_laplace_block")

  # Cross-check fn and gr against the dense Hessian (reference answer)
  prog_glmm <- obj_fast$env$program
  obj_ref <- withr::with_options(list(jaba.torch.laplace_dense = TRUE, jaba.torch.fallback = "silent"),
    jaba.torch:::torch_laplace_prog_obj(prog_glmm))
  p0 <- obj_fast$par
  expect_lt(abs(obj_fast$fn(p0) - obj_ref$fn(p0)), 1e-9)
  expect_lt(max(abs(obj_fast$gr(p0) - obj_ref$gr(p0))), 1e-8)

  fit_glmm <- jaba_fit(m_glmm, dat_glmm, method = "ml")
  expect_equal(fit_glmm$report$backend, "torch_laplace_block")
  sc_glmm <- jaba_scores(fit_glmm)
  expect_equal(dim(sc_glmm), c(G, 3L))
  expect_lt(max(abs(colSums(sc_glmm) + fit_glmm$objective$gr(fit_glmm$par))), 1e-8)

  # 2. Crossed CCREM (person + item random factors): the generic Laplace uses the Schur complement (P4a; was the Schur template)
  set.seed(2402)
  N_p <- 30L
  N_i <- 10L
  grid_pi <- expand.grid(person = seq_len(N_p), item = seq_len(N_i))
  x_pi <- rnorm(nrow(grid_pi))
  u_p <- rnorm(N_p, 0, 0.7)
  u_i <- rnorm(N_i, 0, 0.6)
  y_pi <- rbinom(nrow(grid_pi), 1L, plogis(0.2 + 0.5 * x_pi + u_p[grid_pi$person] + u_i[grid_pi$item]))
  dat_ccrem <- list(y = y_pi, x = x_pi, person = grid_pi$person, item = grid_pi$item, N_p = N_p, N_i = N_i)

  m_ccrem <- jaba({
    b0 ~ normal(0, 3)
    b1 ~ normal(0, 3)
    sd_p ~ pc_sd(2, 0.01)
    sd_i ~ pc_sd(2, 0.01)
    u_person ~ normal(0, sd_p, dim = N_p) |> laplace()
    u_item ~ normal(0, sd_i, dim = N_i) |> laplace()
    y ~ bernoulli(logit = b0 + b1 * x + u_person[person] + u_item[item])
  })

  obj_cc <- as_objective(m_ccrem, dat_ccrem, bayes = TRUE)
  expect_equal(obj_cc$env$backend, "torch_laplace_schur")
  obj_cc_ref <- withr::with_options(list(jaba.torch.laplace_dense = TRUE, jaba.torch.fallback = "silent"),
    jaba.torch:::torch_laplace_prog_obj(obj_cc$env$program))
  expect_lt(abs(obj_cc$fn(obj_cc$par) - obj_cc_ref$fn(obj_cc$par)), 1e-8)
  expect_lt(max(abs(obj_cc$gr(obj_cc$par) - obj_cc_ref$gr(obj_cc$par))), 1e-7)

  fit_cc <- jaba_fit(m_ccrem, dat_ccrem, method = "map")
  expect_equal(fit_cc$convergence, 0L)
  expect_equal(fit_cc$report$backend, "torch_laplace_schur")
  expect_true(!is.null(fit_cc$report$tmc_mean$u_person))
  expect_true(!is.null(fit_cc$report$sd$u_person))
  expect_true(!is.null(fit_cc$report$sd$u_item))
  expect_true(all(fit_cc$report$sd$u_person[seq_len(N_p)] > 0))

  # Random-factor & CCREM inference tools: jaba_ranef(), jaba_icc(), jaba_boundary_lrt()
  rf <- jaba_ranef(fit_cc)
  expect_s3_class(rf, "jaba_ranef")
  expect_equal(nrow(rf), N_p + N_i)
  expect_true(all(c("u_person", "u_item") %in% rf$factor))
  expect_true(all(is.finite(rf$shrinkage)))
  # On asymmetric binary outcomes, 3rd-order TMC posterior mean differs slightly from raw Laplace mode
  expect_gt(max(abs(rf$mean - rf$mode)), 1e-5)

  icc_cc <- jaba_icc(fit_cc)
  expect_s3_class(icc_cc, "jaba_icc")
  expect_equal(nrow(icc_cc$vpc), 3L)
  expect_lt(abs(sum(icc_cc$vpc$vpc) - 1.0), 1e-12)
  expect_true(icc_cc$r2_conditional > icc_cc$r2_marginal)
  expect_equal(icc_cc$var_dist, (pi^2) / 3)

  # Boundary variance LRT: Self & Liang 50:50 chisq(0) + chisq(1)
  m_glm_null <- jaba({
    b0 ~ normal(0, 3)
    b1 ~ normal(0, 3)
    y ~ bernoulli(logit = b0 + b1 * x)
  })
  fit_glm0 <- jaba_fit(m_glm_null, dat_glmm, method = "ml")
  lrt_b <- jaba_boundary_lrt(fit_glm0, fit_glmm, boundary_df = 1L)
  expect_s3_class(lrt_b, "jaba_boundary_lrt")
  expect_gt(lrt_b$statistic, 2.0)
  expect_equal(lrt_b$p_value, 0.5 * lrt_b$p_naive, tolerance = 1e-12)

  # 3. Heterogeneous block sizes in torch_laplace_prog_obj (unit 1 has 1 free slope, units 2..8 have intercept + slope)
  set.seed(2403)
  G_h <- 8L
  grp_h <- rep(seq_len(G_h), each = 6L)
  xh <- rnorm(length(grp_h))
  yh <- rt(length(grp_h), df = 5) * 0.5 + 0.4 * xh
  u1_part <- c(0.0, rep(NA_real_, G_h - 1L))
  dat_h <- list(y = yh, x = xh, grp = grp_h, G_h = G_h, u1 = u1_part)
  m_het <- jaba({
    b0 ~ normal(0, 3)
    u0 ~ normal(0, 0.8, dim = G_h) |> laplace()
    u1 ~ normal(0, 0.8, dim = G_h) |> laplace()
    y ~ student_t(5, b0 + u0[grp] + u1[grp] * x, 0.5)
  })
  obj_het <- as_objective(m_het, dat_h, bayes = TRUE)
  p_h <- obj_het$par
  g_h <- obj_het$gr(p_h)
  eps <- 1e-5
  g_fd <- (obj_het$fn(p_h + eps) - obj_het$fn(p_h - eps)) / (2 * eps)
  expect_lt(abs(g_h - g_fd), 1e-7)
})

test_that("Step 4A-4B: Fast TE46 outer scores, GVA sandwich SE, ELGM summary_orig/SIR/pareto_k, jaba_bf, and jaba_pit", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(2404)
  N <- 120L
  x <- rnorm(N)
  y <- 1.2 + 0.8 * x + rnorm(N, 0, 0.6)
  dat <- list(y = y, x = x)

  m_true <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x, sigma)
  })
  m_null <- jaba({
    b0 ~ normal(0, 5)
    sigma ~ pc_sd(2, 0.01)
    y ~ normal(b0, sigma)
  })

  fit1 <- jaba_fit(m_true, dat, method = "elgm", k = 3L)
  fit0 <- jaba_fit(m_null, dat, method = "elgm", k = 3L)

  # 1-pass TE46 fast scores attached on outer scalar-param GLM
  expect_true(is.function(fit1$objective$scores))
  sc1 <- jaba_scores(fit1)
  expect_equal(dim(sc1), c(N, 3L))

  # Natural-scale summary_orig & elgm_diag
  expect_true(!is.null(fit1$summary_orig))
  expect_equal(fit1$summary_orig$par, "sigma")
  expect_equal(fit1$summary_orig$mean, sd(y - (1.2 + 0.8 * x)), tolerance = 0.15)
  expect_true(!is.null(fit1$elgm_diag))
  expect_true(is.finite(fit1$elgm_diag$weight_cancel))

  # Defensive 50/50 Gaussian + t_6 SIR posterior draws with ESS & Pareto-k
  dr_sir <- torch_draws(fit1, S = 300L, seed = 42L, source = "sir")
  expect_equal(dim(dr_sir), c(300L, 3L))
  expect_gt(attr(dr_sir, "ess"), 100)
  expect_lt(attr(dr_sir, "pareto_k"), 0.7)

  # Bayes Factor comparison & fail-fast on improper priors
  bf10 <- jaba_bf(fit1, fit0)
  expect_s3_class(bf10, "jaba_bf")
  expect_gt(bf10$log_bf, 15)
  expect_equal(bf10$favor, "fit1")

  m_imp <- jaba({
    b0 ~ flat()
    sigma ~ pc_sd(2, 0.01)
    y ~ normal(b0, sigma)
  })
  fit_imp <- jaba_fit(m_imp, dat, method = "elgm", k = 3L)
  expect_true(is.na(fit_imp$log_ml))
  expect_error(jaba_bf(fit1, fit_imp), "improper")

  # LOO-PIT calibration check: calibrated on m_true, fails uniformity on underdispersed fixed-sigma model
  pit_ok <- jaba_pit(fit1, S = 200L, seed = 7L)
  expect_s3_class(pit_ok, "jaba_pit")
  expect_equal(pit_ok$kind, "cdf")
  expect_gt(pit_ok$ks_p_value, 0.05)

  m_bad_sd <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    y ~ normal(b0 + b1 * x, 0.1)
  })
  fit_bad <- jaba_fit(m_bad_sd, dat, method = "map")
  pit_bad <- jaba_pit(fit_bad, S = 100L, seed = 7L)
  expect_lt(pit_bad$ks_p_value, 0.01)

  # GVA Westling-McCormick sandwich SE
  N_irt <- 60L; J_irt <- 5L
  g_irt <- expand.grid(p = seq_len(N_irt), i = seq_len(J_irt))
  y_irt <- rbinom(nrow(g_irt), 1L, plogis(rnorm(N_irt)[g_irt$p] - seq(-1, 1, length.out = J_irt)[g_irt$i]))
  dat_irt <- list(y = y_irt, p = g_irt$p, i = g_irt$i, N_irt = N_irt, J_irt = J_irt)
  m_irt <- jaba({
    b ~ normal(0, 3, dim = J_irt)
    th ~ normal(0, 1, dim = N_irt) |> vi()
    y ~ bernoulli(logit = th[p] - b[i])
  })
  fit_gva_sw <- jaba_gva(m_irt, dat_irt, se = "sandwich")
  expect_equal(fit_gva_sw$variational$se_type, "sandwich")
  expect_true(all(is.finite(fit_gva_sw$summary$sd) & fit_gva_sw$summary$sd > 0))
})

test_that("Step 4C: Deterministic ELGM Cut + zero-refit jaba_smi() path + feedback table + Mancl-DeRouen SE", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(2405)
  N <- 45L
  x <- rnorm(N)
  psi_true <- 1.0
  # Stage 1 measures psi cleanly; Stage 2 has slight misspecification pulling psi toward 2.2 if uncapped!
  z1 <- rnorm(N, psi_true, 0.35)
  y2 <- rnorm(N, 2.2 + 0.7 * x, 0.6)
  dat_cut <- list(z1 = z1, y2 = y2, x = x)

  m_cut <- jaba({
    psi ~ normal(0, 3) |> cut(from = z1, feedback = TRUE, se = "md")
    beta ~ normal(0, 3)
    z1 ~ normal(psi, 0.35)
    y2 ~ normal(psi + beta * x, 0.6)
  })

  # 1. Two-step ML with Mancl-DeRouen leverage-adjusted SE
  fit_ml_md <- jaba_fit(m_cut, dat_cut, method = "ml")
  expect_s3_class(fit_ml_md, "jaba_torch_cut")
  expect_equal(fit_ml_md$modular$se, "md")
  expect_true(!is.null(fit_ml_md$modular$feedback$table))

  m_cut_sw <- jaba({
    psi ~ normal(0, 3) |> cut(from = z1, se = "sandwich")
    beta ~ normal(0, 3)
    z1 ~ normal(psi, 0.35)
    y2 ~ normal(psi + beta * x, 0.6)
  })
  fit_ml_sw <- jaba_fit(m_cut_sw, dat_cut, method = "ml")
  expect_equal(fit_ml_sw$modular$se, "sandwich")
  # MD leverage correction inflates small-sample sandwich SE
  expect_gt(fit_ml_md$summary$sd[1L], fit_ml_sw$summary$sd[1L])

  # 2. Deterministic ELGM Cut + zero-refit Semi-Modular Inference (SMI) path eta in [0, 1]
  fit_det <- jaba_fit(m_cut, dat_cut, method = "elgm", k = 5L)
  expect_s3_class(fit_det, "jaba_torch_cut")
  expect_equal(fit_det$modular$method, "cut_elgm_deterministic")
  expect_true(all(is.finite(fit_det$modular$between_share)))
  expect_true(!is.null(fit_det$modular$feedback$table))

  # Cut shields psi (~ 1.0) from Stage-2 misspecification; SMI eta -> 1 moves psi toward full joint posterior!
  smi <- jaba_smi(fit_det, eta = c(0, 0.5, 1))
  expect_s3_class(smi, "jaba_smi")
  expect_equal(nrow(smi$path), 3L)
  psi_eta0 <- smi$psi_path$mean[smi$psi_path$eta == 0]
  psi_eta1 <- smi$psi_path$mean[smi$psi_path$eta == 1]
  expect_lt(abs(psi_eta0 - mean(z1)), 0.15)
  expect_gt(psi_eta1, psi_eta0 + 0.1)

  # 3. jaba_post() bridges pure-torch ELGM, deterministic Cut, and SMI directly to lumos posterior objects!
  p_cut <- jaba_post(fit_det)
  expect_s3_class(p_cut, "jaba_posterior")
  p_smi <- jaba_post(smi, eta = 0.5)
  expect_s3_class(p_smi, "jaba_posterior")
  expect_equal(ncol(as.matrix(p_smi, n = 20L)), 1L)
})
