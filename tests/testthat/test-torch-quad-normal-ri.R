# 第六輪：常態隨機截距（G = 20，SD 25，殘差 5，截距約 100）和 lme4 比。以前非中心化 b 195.76、中心化 b 76.33

test_that("normal random intercept via integrate() matches lme4 ML (centred and non-centred)", {
  skip_if_no_torch()
  skip_if_not_installed("lme4")
  torch::torch_set_num_threads(1L)
  set.seed(1)
  G <- 20
  gi <- rep(1:G, each = 15)
  z0 <- rnorm(G)
  dat <- list(G = G, g = gi, y = 100 + 25 * z0[gi] + rnorm(length(gi), 0, 5))
  fm <- lme4::lmer(y ~ 1 + (1 | g), data = data.frame(y = dat$y, g = gi), REML = FALSE)
  b_ref <- unname(lme4::fixef(fm))
  sd_ref <- as.data.frame(lme4::VarCorr(fm))$sdcor
  nll_ref <- -as.numeric(stats::logLik(fm))
  m_c <- jaba_model({
    b ~ normal(0, 1000)
    sig ~ exponential(0.01)
    s ~ exponential(0.1)
    u ~ normal(0, sig, dim = G) |> integrate()
    y ~ normal(b + u[g], s)
  })
  m_nc <- jaba_model({
    b ~ normal(0, 1000)
    sig ~ exponential(0.01)
    s ~ exponential(0.1)
    z ~ normal(0, 1, dim = G) |> integrate()
    u <- sig * z
    y ~ normal(b + u[g], s)
  })
  for (m in list(m_c, m_nc)) {
    f <- jaba_fit(m, dat, method = "ml")
    expect_lt(abs(f$par[["b"]] - b_ref) / b_ref, 1e-3)
    expect_lt(abs(exp(f$par[["sig"]]) - sd_ref[1]) / sd_ref[1], 1e-3)
    expect_lt(abs(exp(f$par[["s"]]) - sd_ref[2]) / sd_ref[2], 1e-3)
    expect_lt(abs(f$nll - nll_ref), 1e-4)
    expect_true(isTRUE(f$quad_check$ok))
    expect_false(isTRUE(f$boundary_flag))
    # 常態對常態：每組後驗是高斯，任何點數在新中心上都精確
    ob <- suppressMessages(as_objective(m, dat, inits = list(b = b_ref, sig = sd_ref[1], s = sd_ref[2]), bayes = FALSE, points = 3))
    ob$refresh_centers(ob$par)
    expect_lt(abs(ob$fn(ob$par) - nll_ref), 1e-6)
  }
})
