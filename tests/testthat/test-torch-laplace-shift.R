# jaba_laplace_check(shift = TRUE)：IS 修正讓估計值移多少（V ∇Δ，SE 單位），對照實際改用 20 點求積重估的位移。
# Bernoulli 隨機截距、每組 4 筆：Laplace 的 tau 低約 0.24 SE（2026-12-15）
test_that("the Laplace IS shift predicts the move to a quadrature refit", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(8)
  G <- 30
  g <- rep(seq_len(G), each = 4)
  y <- rbinom(length(g), 1, plogis(-1 + rnorm(G, 0, 1.5)[g]))
  dat <- list(y = y, g = g, G = G)
  m_lap <- jaba_model({
    mu ~ normal(0, 3)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ bernoulli(logit = mu + u[g])
  })
  m_q <- jaba_model({
    mu ~ normal(0, 3)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = G) |> integrate(points = 20)
    y ~ bernoulli(logit = mu + u[g])
  })
  fl <- suppressWarnings(jaba_fit(m_lap, dat, method = "map"))
  fq <- suppressWarnings(jaba_fit(m_q, dat, method = "map"))
  ck <- jaba_laplace_check(fl, S = 400, shift = TRUE)
  true_sd <- (fq$par - fl$par) / sqrt(diag(fl$vcov))
  expect_lt(max(abs(ck$shift_sd - true_sd)), 0.03)
  expect_gt(ck$shift_sd[["tau"]], 0.15)
  expect_true(ck$advise)
  expect_output(print(ck), "would move the estimates by up to")
})
