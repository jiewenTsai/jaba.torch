# TD198 A1：θ 層一步帶圖 Newton（options(jaba.torch.theta_onestep = TRUE)）。中心與尺度隨 φ 可微，
# gr 是自適應 AGHQ 目標（每次在目前 φ 重解中心）的精確梯度；估計值與凍結中心版相差求積誤差同階
test_that("theta one-step: gradient of the adaptive objective is exact and the fit matches the frozen-centre fit", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  old <- options(jaba.torch.linpred = FALSE, jaba.torch.louis = FALSE, jaba.torch.jit = FALSE, jaba.torch.theta_onestep = FALSE)
  on.exit(options(old), add = TRUE)
  Y <- mirt::expand.table(mirt::LSAT7)
  d <- expand.grid(person = seq_len(nrow(Y)), item = seq_len(ncol(Y)))
  dat <- list(N = nrow(Y), J = ncol(Y), person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f0 <- jaba_fit(m, dat, method = "ml")
  options(jaba.torch.theta_onestep = TRUE)
  f1 <- jaba_fit(m, dat, method = "ml")
  se0 <- sqrt(diag(f0$vcov))
  expect_lt(max(abs(f1$par - f0$par) / se0), 0.01)
  expect_lt(max(abs(sqrt(diag(f1$vcov)) / se0 - 1)), 0.01)
  o <- f1$objective
  p <- unname(as.numeric(f1$par)) + 0.1
  g <- o$gr(p)
  h <- 1e-5
  gfd <- vapply(seq_along(p), function(k) {
    e <- replace(numeric(length(p)), k, h)
    (o$fn(p + e) - o$fn(p - e)) / (2 * h)
  }, numeric(1))
  expect_lt(max(abs(g - gfd)), 1e-5)
})
