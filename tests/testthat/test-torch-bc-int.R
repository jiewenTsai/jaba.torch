# Phase 5 (招牌菜 B+C 正式整合): TMC 三引擎、確定性 cut(mode = "deterministic") 與 jaba_smi()

test_that("Phase 5: env$tmc_shift(p) agrees across torch_laplace, torch_elgm, and torch_schur", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(111L)
  n_u <- 16L
  n_j <- 4L
  a_true <- c(1.6, 1.9, 2.1, 1.8)
  b_true <- c(-0.9, -0.2, 0.3, 1.0)
  p_idx <- rep(seq_len(n_u), times = n_j)
  i_idx <- rep(seq_len(n_j), each = n_u)
  th <- rnorm(n_u, 0.1, 1.0)
  y_2pl <- rbinom(n_u * n_j, 1L, plogis(a_true[i_idx] * th[p_idx] - b_true[i_idx]))

  m_2pl <- jaba_model({
    mu ~ normal(0, 5)
    s_th ~ half_normal(2)
    theta ~ laplace(normal(mu, s_th, dim = n_u))
    y ~ bernoulli(ilogit(a[item] * theta[person] - b[item]))
  })
  built <- jaba(m_2pl, list(y = y_2pl, person = p_idx, item = i_idx, a = a_true, b = b_true, n_u = n_u), bayes = TRUE)
  p_test <- built$obj$par + c(0.08, -0.1)

  sh_d1 <- torch_laplace_obj(built)$env$tmc_shift(p_test)
  sh_el <- torch_elgm_obj(built, quad_points = 1L)$env$tmc_shift(p_test)
  expect_lte(max(abs(sh_el$shift - sh_d1$shift)), 1e-8)
  expect_lte(max(abs(sh_el$sd - sh_d1$sd)), 1e-8)

  # Crossed model: torch_schur vs torch_laplace
  set.seed(112L)
  np <- 10L; ni <- 4L
  pc <- rep(seq_len(np), each = ni)
  ic <- rep(seq_len(ni), times = np)
  yc <- rbinom(length(pc), 1L, plogis(-0.1 + rnorm(np, 0, 0.6)[pc] + rnorm(ni, 0, 0.5)[ic]))
  m_cr <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = np))
    b ~ laplace(normal(0, si, dim = ni))
    y ~ bernoulli(ilogit(mu + theta[p] + b[i]))
  })
  built_cr <- jaba(m_cr, list(y = yc, p = pc, i = ic, n_p = np, n_i = ni), bayes = TRUE)
  p_cr <- built_cr$obj$par + c(0.05, -0.1, 0.08)
  sh_cr_d1 <- torch_laplace_obj(built_cr)$env$tmc_shift(p_cr)
  sh_cr_sc <- torch_schur_obj(built_cr)$env$tmc_shift(p_cr)
  expect_lte(max(abs(sh_cr_sc$shift - sh_cr_d1$shift)), 1e-8)
})

test_that("Phase 5: jaba_post(..., include_latent = TRUE, tmc = TRUE) improves latent mean and rejects TMB", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(2026L)
  n_u <- 40L
  n_j <- 4L
  a_true <- c(1.8, 2.0, 2.2, 1.9)
  b_true <- c(-1.0, -0.3, 0.4, 1.1)
  p_idx <- rep(seq_len(n_u), times = n_j)
  i_idx <- rep(seq_len(n_j), each = n_u)
  th <- rnorm(n_u, 0.2, 1.0)
  y <- rbinom(n_u * n_j, 1L, plogis(a_true[i_idx] * th[p_idx] - b_true[i_idx]))

  m <- jaba_model({
    mu ~ normal(0, 5)
    theta ~ laplace(normal(mu, 1, dim = n_u))
    y ~ bernoulli(ilogit(a[item] * theta[person] - b[item]))
  })
  dat <- list(y = y, person = p_idx, item = i_idx, a = a_true, b = b_true, n_u = n_u)
  fit_tc <- suppressMessages(jaba_elgm(m, dat, k = 3L, control = list(laplace_engine = "torch")))
  fit_tmb <- suppressMessages(jaba_elgm(m, dat, k = 3L, control = list(laplace_engine = "tmb")))

  expect_error(jaba_post(fit_tc, include_latent = FALSE, tmc = TRUE), "include_latent")
  expect_error(jaba_post(fit_tmb, include_latent = TRUE, tmc = TRUE), "torch")

  post_raw <- jaba_post(fit_tc, include_latent = TRUE, tmc = FALSE)
  post_tmc <- jaba_post(fit_tc, include_latent = TRUE, tmc = TRUE)
  expect_s3_class(post_tmc, "jaba_posterior")

  nw_tc <- elgm_nodes_and_weights(fit_tc)
  y_mat <- matrix(y, n_u, n_j)
  exact_m <- numeric(n_u)
  for (i in seq_len(n_u)) {
    yi <- y_mat[i, ]
    mg <- vapply(seq_along(nw_tc$w), function(g) {
      mu_g <- nw_tc$phi_nodes[g, 1L]
      unnorm <- function(t) {
        vapply(t, function(ti) {
          exp(sum(dbinom(yi, 1L, plogis(a_true * ti - b_true), log = TRUE)) + dnorm(ti, mu_g, 1, log = TRUE))
        }, numeric(1))
      }
      zn <- integrate(unnorm, -Inf, Inf, rel.tol = 1e-9)$value
      integrate(function(t) t * unnorm(t), -Inf, Inf, rel.tol = 1e-9)$value / zn
    }, numeric(1))
    exact_m[i] <- sum(nw_tc$w * mg)
  }
  mae_raw <- mean(abs(as.numeric(torch::as_array(post_raw$marginal("theta")$mean)) - exact_m))
  mae_tmc <- mean(abs(as.numeric(torch::as_array(post_tmc$marginal("theta")$mean)) - exact_m))
  expect_lt(mae_tmc, 0.5 * mae_raw)
})

test_that("Phase 5: cut(mode = 'deterministic'), jaba_post(), and jaba_smi() work end-to-end", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(11L)
  n <- 35L
  J <- 2L
  x <- as.vector(scale(rnorm(n)))
  th <- 0.6 * x + rnorm(n)
  b0 <- c(-0.5, 0.5)
  p <- rep(seq_len(n), times = J)
  it <- rep(seq_len(J), each = n)
  y <- th[p] + b0[it] + rnorm(n * J)

  m_cut <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(mode = "deterministic")
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
  })
  dat <- list(y = y, x = x, person = p, item = it, n = n, J = J)
  # P4b：原本走 jaba(method = "bayes", laplace_engine = "torch")（RTMB 的 jaba_cut_bayes），改成 torch 的 jaba_fit
  fc1 <- suppressWarnings(suppressMessages(jaba_fit(m_cut, dat, method = "elgm")))
  fc2 <- suppressWarnings(suppressMessages(jaba_fit(m_cut, dat, method = "elgm")))

  expect_s3_class(fc1, "jaba_torch_cut")
  expect_identical(fc1$modular$method, "cut_elgm_deterministic")
  expect_lte(max(abs(fc1$summary$mean - fc2$summary$mean)), 1e-12)
  expect_lte(max(abs(fc1$summary$sd - fc2$summary$sd)), 1e-12)
  expect_output(print(fc1), "deterministic")

  row_b <- fc1$summary[fc1$summary$par == "beta", ]
  expect_true(is.finite(row_b$mean) && is.finite(row_b$sd) && row_b$sd > 0)

  post_cut <- jaba_post(fc1)
  expect_s3_class(post_cut, "jaba_posterior")
  expect_lte(max(abs(as.numeric(torch::as_array(post_cut$mean)) - fc1$summary$mean)), 1e-10)

  # 模組 2 含 laplace() 潛在變數 theta：η 只能調溫積分後的概似，jaba_smi() 會警告
  expect_warning(smi <- jaba_smi(fc1, eta = c(0, 0.25, 0.5, 0.75, 1)), "latent")
  expect_s3_class(smi, "jaba_smi")
  expect_output(print(smi), "jaba SMI path")
  p0 <- smi$path[smi$path$eta == 0, ]
  expect_lte(max(abs(p0$mean - fc1$summary$mean)), 1e-12)
  expect_lte(max(abs(p0$sd - fc1$summary$sd)), 1e-12)
  expect_true(all(is.finite(smi$ess_ratio)))

  post_s05 <- jaba_post(smi, eta = 0.5)
  p05 <- smi$path[smi$path$eta == 0.5, ]
  expect_lte(max(abs(as.numeric(torch::as_array(post_s05$mean)) - p05$mean)), 1e-12)

  # Rejection guards
  expect_error(jaba_smi(fc1, eta = 1.5), "eta")
  expect_error(jaba_smi(fc1, eta = -0.1), "eta")
  m_mc <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(draws = 4)
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
  })
  # 這裡只測非 deterministic 的 cut 會被 jaba_smi()／jaba_post() 拒絕；draws = 4 的 SIR 只有 20 個提議點，
  # 有效樣本數警告是否出現取決於全套測試的亂數狀態（leads B3），只壓這一則，其他警告照常
  fc_mc <- withCallingHandlers(
    suppressMessages(jaba_fit(m_mc, dat, method = "elgm")),
    warning = function(w) if (grepl("SIR effective sample size", conditionMessage(w))) invokeRestart("muffleWarning"))
  expect_error(jaba_smi(fc_mc), "deterministic")
  expect_error(jaba_post(fc_mc), "deterministic")
})
