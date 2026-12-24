# print() 在目標函數有一個幾乎平的方向時提醒（lumos 的 um_flat_direction()）。
# 斜率與能力的 SD 都自由的 2PL 尺度不可識別：收斂碼 0、SE 有限，以前 print() 沒有任何提示

test_that("print() notes a flat direction for a 2PL with free slopes and a free latent SD", {
  skip_if_not(torch::torch_is_installed())
  set.seed(2)
  N <- 300
  J <- 5
  th <- stats::rnorm(N)
  person <- rep(seq_len(N), J)
  item <- rep(seq_len(J), each = N)
  y <- stats::rbinom(N * J, 1, stats::plogis(th[person] - c(-1, -0.5, 0, 0.5, 1)[item]))
  d <- list(y = y, person = person, item = item, N = N, J = J)
  free_scale <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 5, dim = J)
    s ~ half_normal(5)
    theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  fixed_scale <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 5, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
  })
  fit_bad <- suppressWarnings(jaba_fit(free_scale, d, method = "mml", se = TRUE))
  out_bad <- capture.output(print(fit_bad))
  expect_true(any(grepl("nearly flat in one direction", out_bad, fixed = TRUE)))
  expect_true(any(grepl("It involves .*\\bs\\b", out_bad)))
  fit_ok <- suppressWarnings(jaba_fit(fixed_scale, d, method = "mml", se = TRUE))
  expect_false(any(grepl("nearly flat", capture.output(print(fit_ok)), fixed = TRUE)))
})
