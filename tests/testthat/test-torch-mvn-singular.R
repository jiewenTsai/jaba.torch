# multi_normal 的共變異不正定時，目標函數回傳 Inf（對數密度 -Inf），不丟例外；正定時不受影響（2026-12-15）。
# 以前 linalg_cholesky 直接報錯；最佳化器兩種情況都會退回，這裡鎖住「回 Inf、梯度有限」的行為
test_that("a singular multi_normal covariance gives Inf, not an error, and finite gradients", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  N <- 40
  g <- expand.grid(person = 1:N, item = 1:6)
  dimj <- rep(1:2, each = 3)
  y <- rbinom(nrow(g), 1, 0.5)
  dat <- list(y = y, person = g$person, item = g$item, dimj = dimj, N = N, K = 2, J = 6, zero = c(0, 0))
  m <- jaba_model({
    b ~ normal(0, 3, dim = J)
    S ~ lkj_corr(eta = 2, dim = K)
    eta ~ multi_normal(zero, cov = S, dim = N) |> laplace()
    y ~ bernoulli(logit = eta[person, dimj[item]] - b[item])
  })
  o <- suppressWarnings(suppressMessages(as_objective(m, data = dat, bayes = TRUE)))
  i <- grep("^S", names(o$par))
  p <- o$par
  expect_true(is.finite(o$fn(p)))
  for (v in c(41, -41)) {
    p[i] <- v
    expect_identical(o$fn(p), Inf)
    expect_true(all(is.finite(o$gr(p))))
  }
})
