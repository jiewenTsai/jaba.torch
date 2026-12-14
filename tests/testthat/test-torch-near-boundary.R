# 接近邊界的旗標（F4，12-15 科學組）：logit 尺度 |x| > 7、log 尺度 x < −7，還沒到 ±15 也要標出來

test_that("a probability estimated at logit 7.6 is flagged near the boundary", {
  skip_if_no_torch()
  m <- jaba({
    p ~ beta(1, 1)
    y ~ bernoulli(p)
  })
  f <- NULL
  expect_warning(f <- jaba_fit(m, list(y = c(0, rep(1, 1999))), method = "ml"), "near the boundary")
  expect_gt(abs(f$par[["p"]]), 7)
  expect_true(f$boundary_flag)
  expect_match(f$boundary_reason, "near parameter-space boundary: p")
})

test_that("an ordinary probability estimate is not flagged", {
  skip_if_no_torch()
  m <- jaba({
    p ~ beta(1, 1)
    y ~ bernoulli(p)
  })
  set.seed(1)
  f <- jaba_fit(m, list(y = rbinom(200, 1, 0.3)), method = "ml")
  expect_false(isTRUE(f$boundary_flag))
})
