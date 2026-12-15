# jaba_fit(method = "elgm", control = list(outer_is = M))：外層 IS 對 ELGM 的獨立檢查（2026-12-15）。
# 後驗接近常態的模型：判定為一致，IS 的平均和 SD 與 ELGM 相近
test_that("outer_is agrees with ELGM on a well-identified random intercept", {
  skip_on_cran()
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(31)
  G <- 30
  g <- rep(seq_len(G), each = 10)
  y <- 1 + rnorm(G, 0, 0.8)[g] + rnorm(length(g), 0, 1)
  m <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(2)
    sigma ~ half_normal(2)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], sigma)
  })
  set.seed(5)
  f <- jaba_fit(m, list(y = y, g = g, G = G), method = "elgm", control = list(outer_is = 1000))
  oi <- f$elgm_diag$outer_is
  expect_identical(oi$verdict, "agrees")
  expect_lt(oi$pareto_k, oi$k_threshold)
  expect_lt(max(abs(oi$z_diff)), 0.1)
  expect_lt(max(abs(oi$sd_ratio - 1)), 0.1)
  expect_lt(abs(oi$log_ml_diff), 0.1)
  expect_output(print(f), "Outer IS check")
})
