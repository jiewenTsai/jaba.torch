# jaba() 的使用者入口只收 jaba_model()
test_that("jaba() takes only jaba_model() models from users and rejects BUGS syntax", {
  code_bugs <- quote({
    for (i in 1:n) {
      y[i] ~ dnorm(mu, sd = 1)
    }
    mu ~ dnorm(0, sd = 10)
  })
  dat_b <- list(y = c(0.1, -0.4, 1.2, 0.3), n = 4)
  expect_error(jaba(code_bugs, data = dat_b), "jaba_model\\(\\)")
  expect_error(jaba("model { y ~ dnorm(0, 1) }"), "jaba_model\\(\\)")
  expect_error(jaba_ml(code_bugs, dat_b), "jaba_model\\(\\)")
  expect_error(jaba_elgm(code_bugs, dat_b), "jaba_model\\(\\)")
  withr::with_options(list(jaba.internal_bugs = TRUE), {
    expect_error(jaba(code_bugs, data = dat_b), "jaba_model\\(\\)")
  })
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

# 內部 IR 守衛：cut 的參數沒有自己的分配時應給明確錯誤（使用內部 jaba_build_code）
test_that("a cut parameter without a distribution is a clear error (internal IR guard)", {
  code_noprior <- quote({
    for (i in 1:n_x) {
      x[i] ~ dnorm(cut(mx), sd = cut(sx))
      y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
    }
  })
  set.seed(3)
  x <- rnorm(40)
  dat_np <- list(x = x, y = 0.5 * x + rnorm(40), n_x = 40)
  expect_error(jaba_build_code(code_noprior, data = dat_np, method = "ml"),
    "`mx` is wrapped in cut\\(\\) but has no distribution")
})
