# 潛在變數的斜率與 student_t() 自由度的提醒（R/latent_slope.R）

warned <- function(...) {
  w <- character()
  f <- withCallingHandlers(suppressMessages(jaba_fit(..., method = "mml", threads = 1L)), warning = function(x) {
    w <<- c(w, conditionMessage(x))
    invokeRestart("muffleWarning")
  })
  list(fit = f, w = w)
}

test_that("a normal outcome on a large scale gives no warning about a steep effect", {
  skip_if_not_installed("lumos")
  set.seed(3)
  N <- 150
  p <- rep(1:N, 4)
  y <- 50 + 1000 * rnorm(N)[p] + 300 * rnorm(4 * N)
  linear <- jaba_model({
    m ~ normal(0, 5000); s ~ half_normal(5000); e ~ half_normal(5000)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ normal(m + s * theta[p], e, observed = TRUE)
  })
  r <- warned(linear, list(N = N, p = p, y = y))
  expect_false(any(grepl("steep effect", r$w)))
  expect_equal(r$fit$convergence, 0L, ignore_attr = TRUE)
  # 平均數是潛在變數的曲線時照舊檢查
  curve <- jaba_model({
    s ~ half_normal(5); e ~ half_normal(5)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ normal(plogis(s * theta[p]), e, observed = TRUE)
  })
  expect_identical(jaba_latent_slopes(curve, list(s = 8, e = 1))$slope, 8)
  expect_null(jaba_latent_slopes(linear, list(m = 0, s = 1000, e = 300)))
})

test_that("degrees of freedom of student_t() that go to infinity give a warning", {
  skip_if_not_installed("lumos")
  set.seed(3)
  N <- 150
  p <- rep(1:N, 4)
  d <- list(N = N, p = p, y = 1 + rnorm(N)[p] + 0.7 * rt(4 * N, 3))
  m <- jaba_model({
    m ~ normal(0, 50); s ~ half_normal(5); e ~ half_normal(5); nu ~ gamma(2, 0.1)
    theta ~ normal(0, s, dim = N) |> quadrature(points = 9)
    y ~ student_t(nu, m + theta[p], e, observed = TRUE)
  })
  good <- warned(m, d)
  expect_false(any(grepl("degrees of freedom", good$w)))
  bad <- warned(m, d, inits = list(nu = 1e7))
  expect_gt(bad$fit$value, good$fit$value + 5)
  expect_true(any(grepl("the degrees of freedom `nu` of student_t() went to", bad$w, fixed = TRUE)))
})

test_that("zero-inflated Poisson models get standard errors", {
  skip_if_not_installed("lumos")
  set.seed(9)
  N <- 250
  J <- 3
  p <- rep(1:N, J)
  i <- rep(1:J, each = N)
  a <- c(0.9, 1.1, 1)
  y <- ifelse(runif(N * J) < 0.2, 0, rpois(N * J, exp(a[i] * rnorm(N)[p] + c(-0.3, 0.3, 0.8)[i])))
  m <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 3, dim = J); zi ~ beta(1, 1)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 31)
    y ~ zero_inflated_poisson(mu = exp(b[i] + a[i] * theta[p]), zi = zi, observed = TRUE)
  })
  r <- warned(m, list(N = N, J = J, p = p, i = i, y = y))
  expect_length(r$fit$se, 7L)
  expect_true(all(is.finite(r$fit$se) & r$fit$se > 0 & r$fit$se < 1))
  expect_false(any(grepl("no standard errors", r$w)))
})
