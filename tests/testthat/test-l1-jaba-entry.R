# jaba() 只寫模式（P4b，2026-12-15）：{ ... } 回傳 jaba_dsl；給資料、估計設定或 BUGS 碼時報錯並指路
test_that("jaba() writes a model block and points elsewhere for data, estimation and BUGS code", {
  m <- jaba({
    mu ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(mu, s, observed = TRUE)
  })
  expect_s3_class(m, "jaba_dsl")
  dat <- list(y = c(0.1, -0.4, 1.2, 0.3))
  expect_error(jaba({
    mu ~ normal(0, 10)
    y ~ normal(mu, 1)
  }, data = dat), "jaba_fit\\(model, data\\)")
  expect_error(jaba(m, data = dat), "jaba_fit\\(model, data\\)")
  expect_error(jaba(m, data = dat, method = "ml"), "jaba_fit\\(model, data\\)")
  code_bugs <- quote({
    for (i in 1:n) {
      y[i] ~ dnorm(mu, sd = 1)
    }
    mu ~ dnorm(0, sd = 10)
  })
  expect_error(jaba(code_bugs, data = list(y = dat$y, n = 4)), "jabaBugs")
  expect_error(jaba("model { y ~ dnorm(0, 1) }"), "jabaBugs")
  # 寫好的模式照常估計
  f <- suppressWarnings(m |> fit(dat, method = "mml"))
  expect_s3_class(f, "lumos_fit")
  expect_equal(unname(coef(f)[["mu"]]), mean(dat$y), tolerance = 1e-4)
})
