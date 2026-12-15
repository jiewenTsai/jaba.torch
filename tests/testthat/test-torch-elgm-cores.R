# jaba_fit(method = "elgm", cores = 2)：格點分給 PSOCK 工作行程，中心凍結在主行程同一點，結果和單核相同（2026-12-15）
test_that("ELGM with cores = 2 gives the same grid values as one core", {
  skip_on_cran()
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(8)
  G <- 20
  g <- rep(seq_len(G), each = 4)
  y <- rbinom(length(g), 1, plogis(-1 + rnorm(G, 0, 1.5)[g]))
  dat <- list(y = y, g = g, G = G)
  m <- jaba_model({
    mu ~ normal(0, 3)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = G) |> integrate(points = 10)
    y ~ bernoulli(logit = mu + u[g])
  })
  f1 <- suppressWarnings(jaba_fit(m, dat, method = "elgm", cores = 1))
  f2 <- suppressWarnings(jaba_fit(m, dat, method = "elgm", cores = 2))
  expect_equal(f2$summary$mean, f1$summary$mean, tolerance = 1e-9)
  expect_equal(f2$summary$sd, f1$summary$sd, tolerance = 1e-9)
  expect_equal(f2$log_ml, f1$log_ml, tolerance = 1e-9)
})
