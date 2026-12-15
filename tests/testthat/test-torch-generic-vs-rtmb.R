# P4b（2026-12-15）：通用 Laplace 引擎（as_objective）對凍結的 RTMB（TMB Laplace）值。
# 取代封存的 test-torch-t2a2.R 與 test-torch-ir-layer1.R：那兩檔拿舊的 torch 樣板（torch_laplace_obj、torch_elgm_obj、
# torch_schur_obj）在 jaba_elgm() 裡和 TMB 比。這裡留下同一組模式，改比通用引擎的 fn、gr：
#   SEM（兩個 laplace() 潛在變數，bayes = TRUE）、隨機截距（log 轉換，bayes = FALSE 與 TRUE 的 .jac）、
#   dunif 與 dlnorm 先驗、交叉的 Bernoulli（交叉結構，Schur）。
# RTMB 的值凍結在 fixtures/rtmb_ref.rds（helper-rtmb-ref.R）

generic_vs_rtmb <- function(key, model, dat, bayes, step, tol_f = 1e-6, tol_g = 1e-5) {
  m_rtmb <- rtmb_proxy(key, jaba_rtmb_build(model, data = dat, bayes = bayes))
  # 交叉 Bernoulli 每單位 5 筆，jaba_check 會提醒改用 integrate()；這裡只比數值
  obj <- suppressWarnings(suppressMessages(as_objective(model, data = dat, bayes = bayes)))
  p0 <- m_rtmb$obj$par
  if (is.null(step)) step <- seq(-0.05, 0.05, length.out = length(p0))
  expect_equal(length(obj$par), length(p0))
  for (p in list(p0, p0 + step)) {
    expect_lt(abs(obj$fn(p) - m_rtmb$obj$fn(p)), tol_f)
    expect_lt(max(abs(obj$gr(p) - m_rtmb$obj$gr(p))), tol_g)
  }
  invisible(obj)
}

test_that("generic Laplace matches TMB on the two-factor SEM (two laplace() layers, bayes = TRUE)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- sem_data(40)
  generic_vs_rtmb("gvr_sem", sem_model(), dat, bayes = TRUE, step = NULL)
})

test_that("generic Laplace matches TMB on a random intercept with log transforms, with and without .jac", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(202L)
  n_g <- 16L
  g_idx <- rep(seq_len(n_g), each = 5L)
  y_n <- 1.2 + rnorm(n_g, 0, 0.7)[g_idx] + rnorm(length(g_idx), 0, 0.5)
  dat <- list(y = y_n, g = g_idx, n_g = n_g)
  m_ri <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(2)
    sigma ~ half_normal(2)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(mu + u[g], sigma)
  })
  for (b in c(FALSE, TRUE)) {
    generic_vs_rtmb(paste0("gvr_ri_b", b), m_ri, dat, bayes = b, step = c(0.15, -0.2, 0.1))
  }
})

test_that("generic Laplace matches TMB with uniform() and lognormal() priors under bayes = TRUE", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(101L)
  n_g <- 18L
  g_idx <- rep(seq_len(n_g), each = 5L)
  y_n <- 0.5 + rnorm(n_g, 0, 0.6)[g_idx] + rnorm(length(g_idx), 0, 0.4)
  dat <- list(y = y_n, g = g_idx, n_g = n_g)
  m_unif <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ uniform(0.05, 5)
    sigma ~ lognormal(0, 1)
    u ~ laplace(normal(0, tau, dim = n_g))
    y ~ normal(mu + u[g], sigma)
  })
  generic_vs_rtmb("gvr_unif", m_unif, dat, bayes = TRUE, step = c(0.1, -0.1, 0.1))
})

test_that("generic Laplace matches TMB on crossed Bernoulli effects and uses the crossed (Schur) structure", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(22L)
  n_p <- 14L
  n_i <- 5L
  p_idx <- rep(seq_len(n_p), each = n_i)
  i_idx <- rep(seq_len(n_i), times = n_p)
  y_c <- rbinom(length(p_idx), 1L, plogis(-0.1 + rnorm(n_p, 0, 0.7)[p_idx] + rnorm(n_i, 0, 0.5)[i_idx]))
  m_cr <- jaba_model({
    mu ~ normal(0, 5)
    sp ~ half_normal(2)
    si ~ half_normal(2)
    theta ~ laplace(normal(0, sp, dim = n_p))
    b ~ laplace(normal(0, si, dim = n_i))
    y ~ bernoulli(logit = mu + theta[person] + b[item])
  })
  dat_cr <- list(y = y_c, person = p_idx, item = i_idx, n_p = n_p, n_i = n_i)
  obj <- generic_vs_rtmb("gvr_crossed", m_cr, dat_cr, bayes = TRUE, step = c(0.1, -0.15, 0.2))
  expect_true(isTRUE(obj$laplace_inner$is_schur))
})
