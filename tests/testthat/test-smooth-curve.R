# 平滑曲線：眾數與帶子。參考值和 jaba 的 cond_ecm() 相同（兩個套件都把權重用 Laplace 積掉）

test_that("smooth_curve() works on a jaba_fit() result", {
  skip_if_no_torch()
  d <- smooth_data1()
  f <- jaba_fit(smooth_m1, smooth_only_data(d), slope_prior = "model")
  r <- jaba_report(f)
  expect_equal(r$estimate[match(c("curve_sd", "slope", "sigma"), r$par)], c(0.26331, -0.46573, 0.51035), tolerance = 1e-3)
  cv <- smooth_curve(f, d$basis, at = c(7, 10, 13))
  expect_equal(cv$x, c(7, 10, 13))
  # 真正的曲線減去資料裡的平均
  truth <- smooth_wave(cv$x) - mean(smooth_wave(d$basis$centre + d$basis$scale * d$line))
  expect_true(all(abs(cv$curve - truth) < 3 * cv$se))
  expect_true(all(cv$se > 0.03 & cv$se < 0.12))
  no_se <- jaba_fit(smooth_m1, smooth_only_data(d), slope_prior = "model", se = FALSE)
  expect_error(smooth_curve(no_se, d$basis), "se = TRUE")
})

test_that("a curve on the ability", {
  skip_if_no_torch()
  d <- smooth_data2()
  f <- jaba_fit(smooth_m2, smooth_only_data(d), slope_prior = "model")
  r <- jaba_report(f)
  expect_equal(r$estimate[match(c("curve_sd", "slope"), r$par)], c(0.3777, -0.4773), tolerance = 0.01)
  expect_equal(nrow(smooth_curve(f, d$basis)), 101)
})
