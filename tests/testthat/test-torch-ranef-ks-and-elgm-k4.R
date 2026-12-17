test_that("jaba_ranef() Kass-Steffey correction widens CCREM u_i intervals and improves coverage", {
  skip_if_not_installed("torch")
  set.seed(2026)

  m_ccrem <- jaba({
    mu ~ normal(0, 5)
    sigma_p ~ pc_sd(1, 0.01)
    sigma_i ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    u_i ~ normal(0, sigma_i, dim = I) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
  })

  # 1. Single-dataset structural check (P = 120, I = 15)
  P <- 120L
  I <- 15L
  g <- expand.grid(person = seq_len(P), item = seq_len(I))
  up_t <- rnorm(P, 0, 1.0)
  ui_t <- rnorm(I, 0, 0.6)
  y <- rbinom(nrow(g), 1L, plogis(0.25 + up_t[g$person] + ui_t[g$item]))
  dat <- list(P = P, I = I, person = g$person, item = g$item, y = y)

  fit <- jaba_fit(m_ccrem, dat, method = "map")
  re_ks <- jaba_ranef(fit, outer_uncertainty = TRUE)
  re_cond <- jaba_ranef(fit, outer_uncertainty = FALSE)

  expect_true(all(c("sd", "sd_cond") %in% names(re_ks)))
  expect_equal(re_cond$sd, re_cond$sd_cond, tolerance = 1e-12)
  expect_equal(re_ks$sd_cond, re_cond$sd_cond, tolerance = 1e-12)
  expect_true(all(re_ks$sd >= re_ks$sd_cond))
  # For crossed items u_i, outer intercept uncertainty Var(mu_hat) strictly inflates SD
  ui_ks <- re_ks[re_ks$factor == "u_i", ]
  expect_true(all(ui_ks$sd > ui_ks$sd_cond * 1.05))
  # Shrinkage uses conditional SD so it stays in [0, 1]
  expect_true(all(re_ks$shrinkage >= 0 & re_ks$shrinkage <= 1))

  # 2. Mini 8-rep coverage improvement check on P = 200, I = 15
  cov_cond <- 0
  cov_ks <- 0
  n_rep <- 8L
  for (r in seq_len(n_rep)) {
    g2 <- expand.grid(person = seq_len(200L), item = seq_len(15L))
    up2 <- rnorm(200L, 0, 1.0)
    ui2 <- rnorm(15L, 0, 0.6)
    y2 <- rbinom(nrow(g2), 1L, plogis(0.25 + up2[g2$person] + ui2[g2$item]))
    d2 <- list(P = 200L, I = 15L, person = g2$person, item = g2$item, y = y2)
    f2 <- suppressWarnings(jaba_fit(m_ccrem, d2, method = "map"))
    rk <- jaba_ranef(f2, outer_uncertainty = TRUE)
    rc <- jaba_ranef(f2, outer_uncertainty = FALSE)
    rk_i <- rk[rk$factor == "u_i", ]
    rc_i <- rc[rc$factor == "u_i", ]
    cov_ks <- cov_ks + mean(rk_i$q025 <= ui2 & ui2 <= rk_i$q975)
    cov_cond <- cov_cond + mean(rc_i$q025 <= ui2 & ui2 <= rc_i$q975)
  }
  expect_gt(cov_ks / n_rep, cov_cond / n_rep)
  expect_gt(cov_ks / n_rep, 0.85)
})

test_that("jaba_fit(method = 'elgm') defaults to k = 3 (19 nodes) for a d = 3 sparse grid and respects overrides", {
  skip_if_not_installed("torch")
  skip_if_not_installed("aghq")
  skip_if_not_installed("mvQuad")
  set.seed(404)
  # 這條測格點預設（外層 d 維 → 格點種類與點數），外層要保持原本的 d，所以關掉 auto-psi（mu 會被移進 ψ，
  # d 從 3 變 2、2 變 1）。auto-psi 本身在 test-torch-auto-psi.R
  withr::local_options(jaba.torch.auto_psi = FALSE)

  # d = 3 CCREM -> default sparse k = 3 (19 nodes), explicit k = 4 (39 nodes)
  P <- 40L
  I <- 10L
  g <- expand.grid(person = seq_len(P), item = seq_len(I))
  y <- rbinom(nrow(g), 1L, plogis(0.2 + rnorm(P)[g$person] + rnorm(I, 0, 0.6)[g$item]))
  dat3 <- list(P = P, I = I, person = g$person, item = g$item, y = y)
  m3 <- jaba({
    mu ~ normal(0, 5)
    sigma_p ~ pc_sd(1, 0.01)
    sigma_i ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    u_i ~ normal(0, sigma_i, dim = I) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
  })

  # 第十輪使用者決定：預設 k = 3，不分維度（以前 d = 3 稀疏格點預設 k = 4、39 點）；k = 4 仍可手動給
  f_def <- suppressWarnings(jaba_fit(m3, dat3, method = "elgm"))
  expect_identical(f_def$elgm_diag$grid, "sparse")
  expect_identical(f_def$elgm_diag$k, 3L)
  expect_identical(f_def$elgm_diag$n_nodes, 19L)

  f_k4 <- suppressWarnings(jaba_fit(m3, dat3, method = "elgm", k = 4L))
  expect_identical(f_k4$elgm_diag$k, 4L)
  expect_identical(f_k4$elgm_diag$n_nodes, 39L)

  # d = 2 simple random-intercept GLMM -> product grid with default k = 3 (9 nodes)
  dat2 <- list(P = P, person = g$person, y = y)
  m2 <- jaba({
    mu ~ normal(0, 5)
    sigma_p ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person])
  })
  f2 <- suppressWarnings(jaba_fit(m2, dat2, method = "elgm"))
  expect_identical(f2$elgm_diag$grid, "product")
  expect_identical(f2$elgm_diag$k, 3L)
  expect_identical(f2$elgm_diag$n_nodes, 9L)
})

test_that("jaba_ranef() sigma-point Kass-Steffey matches the law of total variance over outer draws", {
  skip_if_not_installed("torch")
  set.seed(2027)
  m <- jaba({
    mu ~ normal(0, 5)
    sigma_p ~ pc_sd(1, 0.01)
    sigma_i ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    u_i ~ normal(0, sigma_i, dim = I) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
  })
  P <- 100L
  I <- 6L
  g <- expand.grid(person = seq_len(P), item = seq_len(I))
  y <- rbinom(nrow(g), 1L, plogis(0.25 + rnorm(P)[g$person] + rnorm(I, 0, 0.6)[g$item]))
  fit <- suppressWarnings(jaba_fit(m, list(P = P, I = I, person = g$person, item = g$item, y = y), method = "map"))
  rk <- jaba_ranef(fit)
  ui <- rk[rk$factor == "u_i", ]

  # 參照：外層從 N(psi_hat, vcov) 抽 400 點，Var = 平均條件變異 + 條件中心的變異
  V <- 0.5 * (fit$vcov + t(fit$vcov))
  Z <- matrix(rnorm(200L * length(fit$par)), 200L)
  Z <- rbind(Z, -Z)
  X <- sweep(Z %*% chol(V), 2L, fit$par, "+")
  mom <- t(apply(X, 1L, function(x) {
    r <- fit$objective$report(x)
    ctr <- if (!is.null(r$tmc_mean$u_i)) r$tmc_mean$u_i else r$mode$u_i
    c(ctr, ctr^2 + r$sd$u_i^2)
  }))
  invisible(fit$objective$report(fit$par))
  Em <- colMeans(mom[, seq_len(I)])
  sd_ref <- sqrt(colMeans(mom[, I + seq_len(I)]) - Em^2)
  expect_equal(ui$sd, sd_ref, tolerance = 0.03)
  # 只有 6 個題目時 sigma_i 很不確定，條件變異本身會隨它改變：修正要明顯大於 0
  expect_true(all(ui$sd > ui$sd_cond * 1.02))
})
