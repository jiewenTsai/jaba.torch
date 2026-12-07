# jaba() 的使用者入口只收 jaba_model()（跟進 jaba 07d6907；jaba 的版本在 test-l1-dsl.R，用到分叉版沒有的
# helper，這裡改成自足的寫法）。BUGS 碼只在 options(jaba.internal_bugs = TRUE) 時走內部的 jaba_build_code()
test_that("jaba() takes only jaba_model() models from users; BUGS code points to jabaBugs", {
  withr::local_options(jaba.internal_bugs = FALSE)
  code_bugs <- quote({
    for (i in 1:n) {
      y[i] ~ dnorm(mu, sd = 1)
    }
    mu ~ dnorm(0, sd = 10)
  })
  dat_b <- list(y = c(0.1, -0.4, 1.2, 0.3), n = 4)
  expect_error(jaba(code_bugs, data = dat_b), "jabaBugs")
  expect_error(jaba("model { y ~ dnorm(0, 1) }"), "jabaBugs")
  expect_error(jaba_ml(code_bugs, dat_b), "jabaBugs")
  m <- jaba_model({
    mu ~ normal(0, 10)
    s ~ half_normal(5)
    y ~ normal(mu, s)
  })
  dat <- list(y = c(0.1, -0.4, 1.2, 0.3))
  expect_error(jaba(m, data = dat, latent = list(laplace = "mu")), "`latent` is not an argument of jaba")
  expect_error(jaba(m, data = dat, fixed = "mu", sr_grid = 1:3), "`fixed`, `sr_grid` are not")
  mod <- jaba(m, data = dat)
  expect_s3_class(mod, "jaba_model")
  expect_error(jaba(mod), "already a built model")
  fit <- jaba(m, data = dat, method = "ml")
  expect_equal(unname(coef(fit)[["mu"]]), mean(dat$y), tolerance = 1e-5)
})

test_that("the internal BUGS path still builds (tests and golden)", {
  withr::local_options(jaba.internal_bugs = TRUE)
  code_bugs <- quote({
    for (i in 1:n) {
      y[i] ~ dnorm(mu, sd = 1)
    }
    mu ~ dnorm(0, sd = 10)
  })
  fit <- jaba(code_bugs, data = list(y = c(0.1, -0.4, 1.2, 0.3), n = 4), method = "ml")
  expect_equal(unname(coef(fit)[["mu"]]), mean(c(0.1, -0.4, 1.2, 0.3)), tolerance = 1e-3)
})

# 跟進 jaba cc9dffa（jaba 的版本在 test-l4-cut.R）：cut 的參數沒有自己的分配時，以前是 R 內部錯誤
# 「missing value where TRUE/FALSE needed」（研究組 TE09 回報）。內嵌語法不會遇到：|> cut() 接在敘述上
test_that("a cut parameter without a distribution is a clear error (internal BUGS path)", {
  withr::local_options(jaba.internal_bugs = TRUE)
  code_noprior <- quote({
    for (i in 1:n_x) {
      x[i] ~ dnorm(cut(mx), sd = cut(sx))
      y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
    }
  })
  set.seed(3)
  x <- rnorm(40)
  dat_np <- list(x = x, y = 0.5 * x + rnorm(40), n_x = 40)
  expect_error(jaba(code_noprior, data = dat_np, method = "ml"), "`mx` is wrapped in cut\\(\\) but has no distribution")
})
