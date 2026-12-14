test_that("log_mix() and stukel() math sugar work cleanly with exact FD gradients", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1301)

  N <- 40L; J <- 5L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  y <- rbinom(nrow(g), 1L, 0.5)
  logrt <- rnorm(nrow(g), 3, 0.5)

  # 1. stukel() at a1=a2=0 equals standard logistic 1PL, and has exact FD gradient at a1!=0, a2!=0
  dat_s <- list(y = y, p = g$p, i = g$i, N = N, J = J)
  m_st <- jaba({
    b ~ normal(0, 3, dim = J)
    sig ~ pc_sd(2, 0.01)
    a1 ~ uniform(-0.9, 0.9)
    a2 ~ uniform(-0.9, 0.9)
    th ~ normal(0, 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = stukel(sig * (th[p] - b[i]), a1, a2))
  })
  obj_st <- as_objective(m_st, dat_s, bayes = FALSE, adaptive = FALSE, inits = list(a1 = 0.2, a2 = -0.15))
  p0 <- obj_st$par
  g0 <- obj_st$gr(p0)
  expect_true(is.finite(obj_st$fn(p0)))
  expect_true(all(is.finite(g0)))
  # Verify FD gradient on a1 and a2
  eps <- 1e-6
  for (idx in which(names(p0) %in% c("a1", "a2"))) {
    dp <- numeric(length(p0)); dp[idx] <- eps
    g_fd <- (obj_st$fn(p0 + dp) - obj_st$fn(p0 - dp)) / (2 * eps)
    expect_lt(abs(g0[idx] - g_fd), 1e-5)
  }
  # Also check a1 = 0, a2 = 0 has finite value and gradient
  p_zero <- p0
  p_zero[names(p_zero) %in% c("a1", "a2")] <- 0
  expect_true(is.finite(obj_st$fn(p_zero)))
  expect_true(all(is.finite(obj_st$gr(p_zero))))

  # 2. Single-outcome and joint multi-outcome mixture() match manual loglik(log_mix(...)) to machine precision
  dat_m <- list(y = y, logrt = logrt, p = g$p, i = g$i, N = N, J = J)
  m_lm <- jaba({
    b ~ normal(0, 3, dim = J)
    lam ~ normal(3, 2, dim = J)
    sig ~ pc_sd(1, 0.01)
    mu_d ~ normal(2, 2)
    sig_d ~ pc_sd(1, 0.01)
    pi_eng ~ beta(2, 2)
    guess ~ beta(1, 1)
    th ~ normal(0, 1, dim = N) |> integrate(points = 9)
    eta <- th[p] - b[i]
    ll1 <- y * (-log1p(exp(-eta))) + (1 - y) * (-log1p(exp(eta))) -
      0.5 * log(2 * 3.141592653589793) - log(sig) - 0.5 * ((logrt - lam[i]) / sig)^2
    ll2 <- y * log(guess) + (1 - y) * log(1 - guess) -
      0.5 * log(2 * 3.141592653589793) - log(sig_d) - 0.5 * ((logrt - mu_d) / sig_d)^2
    loglik(log_mix(pi_eng, ll1, ll2))
  })
  m_mix <- jaba({
    b ~ normal(0, 3, dim = J)
    lam ~ normal(3, 2, dim = J)
    sig ~ pc_sd(1, 0.01)
    mu_d ~ normal(2, 2)
    sig_d ~ pc_sd(1, 0.01)
    pi_eng ~ beta(2, 2)
    guess ~ beta(1, 1)
    th ~ normal(0, 1, dim = N) |> integrate(points = 9)
    mixture(pi_eng,
      {
        y ~ bernoulli(logit = th[p] - b[i])
        logrt ~ normal(lam[i], sig)
      },
      {
        y ~ bernoulli(p = guess)
        logrt ~ normal(mu_d, sig_d)
      }
    )
  })
  obj_lm <- as_objective(m_lm, dat_m, bayes = FALSE, adaptive = FALSE)
  obj_mix <- as_objective(m_mix, dat_m, bayes = FALSE, adaptive = FALSE)
  p1 <- obj_lm$par
  expect_lt(abs(obj_lm$fn(p1) - obj_mix$fn(p1)), 1e-10)
  expect_lt(max(abs(obj_lm$gr(p1) - obj_mix$gr(p1))), 1e-10)

  m_mix1 <- jaba({
    lam ~ normal(3, 2, dim = J)
    sig ~ pc_sd(1, 0.01)
    mu_d ~ normal(2, 2)
    sig_d ~ pc_sd(1, 0.01)
    pi_eng ~ beta(2, 2)
    logrt ~ mixture(pi_eng, normal(lam[i], sig), normal(mu_d, sig_d))
  })
  obj_mix1 <- as_objective(m_mix1, dat_m, bayes = FALSE)
  expect_true(is.finite(obj_mix1$fn(obj_mix1$par)))
  expect_true(all(is.finite(obj_mix1$gr(obj_mix1$par))))

  # 3. Native shash() prior inside jaba({})
  m_sh <- jaba({
    b ~ normal(0, 3, dim = J)
    sig ~ pc_sd(2, 0.01)
    sk ~ normal(0, 1)
    tl ~ pc_sd(1, 0.01)
    th ~ shash(0, sig, skew = sk, tail = tl, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = th[p] - b[i])
  })
  obj_sh <- as_objective(m_sh, dat_s, bayes = FALSE)
  expect_true(is.finite(obj_sh$fn(obj_sh$par)))
  expect_true(all(is.finite(obj_sh$gr(obj_sh$par))))
})

test_that("torch_draws, jaba_log_lik, jaba_cpo, jaba_scores, and jaba_score_test work end-to-end", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1302)

  # Rasch model with 1D integrate()
  N <- 80L; J <- 6L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  th <- rnorm(N, 0, 1.0)
  b_true <- seq(-1.2, 1.2, length.out = J)
  y <- rbinom(nrow(g), 1L, plogis(th[g$p] - b_true[g$i]))
  dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)

  m_rasch <- jaba({
    b ~ normal(0, 3, dim = J)
    sig ~ pc_sd(2, 0.01)
    theta ~ normal(0, sig, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  fit_ml <- jaba_fit(m_rasch, dat, method = "ml")
  fit_gva <- jaba_fit(m_rasch, dat, method = "gva", points = 11L)
  # 確認 points = 11L 已正確轉發為 GVA gh_points = 11L（不再靜默遺失）
  expect_equal(fit_gva$variational$n_samples, 11L)

  # 1. vcov + torch_draws
  expect_true(is.matrix(vcov(fit_ml)))
  dr <- torch_draws(fit_ml, S = 80L, seed = 42L)
  expect_equal(dim(dr), c(80L, length(fit_ml$par)))
  expect_true(all(is.finite(dr)))
  if (requireNamespace("coda", quietly = TRUE)) {
    mc <- torch_draws(fit_ml, S = 50L, seed = 42L, format = "mcmc")
    expect_s3_class(mc, "mcmc")
  }
  if (requireNamespace("posterior", quietly = TRUE)) {
    dm <- torch_draws(fit_ml, S = 50L, seed = 42L, format = "draws_matrix")
    expect_true(inherits(dm, "draws_matrix"))
  }

  # 2. jaba_log_lik + jaba_cpo (both ML and GVA)
  ll_ml <- jaba_log_lik(fit_ml, S = 60L, seed = 42L)
  expect_equal(dim(ll_ml), c(60L, N))
  expect_true(all(is.finite(ll_ml)))
  cpo_ml <- jaba_cpo(fit_ml, log_lik = ll_ml)
  expect_s3_class(cpo_ml, "jaba_cpo")
  expect_equal(length(cpo_ml$cpo), N)
  expect_true(is.finite(cpo_ml$lpml))
  expect_true(all(cpo_ml$failure >= 0 & cpo_ml$failure <= 1))

  ll_gva <- jaba_log_lik(fit_gva, S = 40L, seed = 42L)
  expect_equal(dim(ll_gva), c(40L, N))
  expect_true(all(is.finite(ll_gva)))
  # 驗證 GVA 的逐人邊際概似（AGHQ，中心在 ψ̂_GVA 的眾數，第九輪起）與 ML 的高度一致（非僅 is.finite 煙霧測試）
  expect_gt(cor(colMeans(ll_gva), colMeans(ll_ml)), 0.995)
  # 以前這裡還比兩邊各自抽樣的平均差（< 0.12）。它只因為兩邊都用 seed 42 才通過，換種子約一半會超過，拿掉（review_r9 §1.3）。
  # 同一組抽樣時兩者都是 log p(y_i | ψ_s) 的 11 點 AGHQ（GVA 預設用模型宣告的點數），中心都在各自的估計值。
  # 實測差 1.32e-06（第十輪；第九輪 GVA 用 7 點時 3.86e-04）。以前 GVA 用固定在 ψ̂ 的變分 q 做重要性抽樣，這裡差 0.243
  ll_gva_same <- jaba_log_lik(fit_gva, draws = torch_draws(fit_ml, S = 60L, seed = 42L))
  expect_lt(max(abs(colMeans(ll_gva_same) - colMeans(ll_ml))), 1e-4)

  # 驗證 GVA 包絡定理逐單位剖面分數在最佳點總和為 0（book_va 第 12 章）
  sc_gva <- jaba_scores(fit_gva)
  expect_equal(dim(sc_gva), c(N, length(fit_gva$par)))
  expect_lt(max(abs(colSums(sc_gva))), 1e-4)

  if (requireNamespace("loo", quietly = TRUE)) {
    w_res <- suppressWarnings(loo::waic(ll_ml))
    expect_true(is.finite(w_res$estimates["elpd_waic", "Estimate"]))
  }

  # 3. jaba_scores: column sums equal -obj$gr(par) (since obj$fn = -logLik)
  sc <- jaba_scores(fit_ml)
  expect_equal(dim(sc), c(N, length(fit_ml$par)))
  gr_check <- fit_ml$objective$gr(fit_ml$par)
  expect_lt(max(abs(colSums(sc) + gr_check)), 1e-6)

  # 4. jaba_score_test (LM / MI) on an omitted true regression effect
  set.seed(1303)
  n_lm <- 120L
  x1 <- rnorm(n_lm)
  x2 <- rnorm(n_lm)
  y_lm <- 1.0 + 0.8 * x1 + 0.6 * x2 + rnorm(n_lm, 0, 0.5)
  dat_lm <- list(y = y_lm, x1 = x1, x2 = x2, N = n_lm)
  m_null <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x1, sig)
  })
  m_alt <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    b2 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x1 + b2 * x2, sig)
  })
  fit_null <- jaba_fit(m_null, dat_lm, method = "ml")
  expect_warning(st <- jaba_score_test(fit_null, m_alt, dat_lm), "OPG")
  expect_s3_class(st, "jaba_score_test")
  expect_equal(st$df, 1L)
  expect_lt(st$p_value, 1e-4)
  expect_true("b2" %in% names(st$mi))
  expect_gt(st$mi[["b2"]], 15)

  # 5. 多相關預測變項同時釋放時，1-df Schur MI 必須等於單獨釋放該參數之 1-df LM 統計量（對齊 lavaan::modindices）
  x3 <- 0.7 * x2 + rnorm(n_lm, 0, 0.5)
  y_lm2 <- 1.0 + 0.8 * x1 + 0.08 * x2 + 0.06 * x3 + rnorm(n_lm, 0, 0.8)
  dat_lm2 <- list(y = y_lm2, x1 = x1, x2 = x2, x3 = x3, N = n_lm)
  m_alt_both <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    b2 ~ normal(0, 5)
    b3 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x1 + b2 * x2 + b3 * x3, sig)
  })
  m_alt_b2 <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    b2 ~ normal(0, 5)
    sig ~ pc_sd(2, 0.01)
    y ~ normal(b0 + b1 * x1 + b2 * x2, sig)
  })
  fn2 <- jaba_fit(m_null, dat_lm2, method = "ml")
  st_both <- jaba_score_test(fn2, m_alt_both, dat_lm2)
  st_b2 <- jaba_score_test(fn2, m_alt_b2, dat_lm2)
  expect_equal(st_both$info_type, "hessian")
  expect_equal(st_b2$info_type, "hessian")
  expect_lt(abs(st_both$mi[["b2"]] - st_b2$statistic), 1e-6)
})

test_that("jaba_log_lik on a GVA fit with laplace() says it uses importance sampling", {
  skip_if_no_torch()
  # review_r9 §1.3：GVA 有 laplace() 或 enumerate() 時仍用固定在 ψ̂ 的變分 q、n_mc 個抽樣，要說清楚
  set.seed(2401)
  G <- 25L
  grp <- rep(seq_len(G), each = 10L)
  x <- rnorm(length(grp))
  y <- rbinom(length(grp), 1L, plogis(-0.3 + 0.7 * x + rnorm(G, 0, 0.8)[grp]))
  m <- jaba({
    b0 ~ normal(0, 3)
    b1 ~ normal(0, 3)
    sd_u ~ pc_sd(2, 0.01)
    u ~ normal(0, sd_u, dim = G) |> laplace()
    y ~ bernoulli(logit = b0 + b1 * x + u[grp])
  })
  f <- suppressWarnings(jaba_fit(m, list(y = y, x = x, grp = grp, G = G), method = "gva"))
  expect_message(ll <- jaba_log_lik(f, S = 10L, seed = 1L), "importance sampling from the variational distribution")
  expect_equal(dim(ll), c(10L, G))
  expect_true(all(is.finite(ll)))
})
