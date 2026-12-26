# Predictors in their own units: a calendar year, an income. The answers are those of the centred predictor divided by its SD
raw_x_data <- function() {
  set.seed(4)
  N <- 250L
  J <- 5L
  yr <- sample(2000:2020, N, TRUE)
  z <- (yr - 2010) / 6
  inc <- 40000 + 15000 * rnorm(N)
  id <- rep(1:N, J)
  it <- rep(1:J, each = N)
  v <- (inc - 40000) / 15000
  th <- 0.3 * z + 0.4 * v + rnorm(N)
  list(raw = list(yr = yr, inc = inc), std = list(yr = z, inc = v),
    d = list(N = N, J = J, id = id, it = it, y = rbinom(N * J, 1, plogis(th[id] - seq(-1, 1, length.out = J)[it])), w = th + rnorm(N, 0, 0.5)))
}

test_that("jaba_fit(): estimates, log-likelihood and standard errors with a year and an income", {
  skip_if_not_installed("lumos")
  x <- raw_x_data()
  m <- jaba_model({
    b ~ normal(0, 5, dim = J); g ~ normal(0, 5); h ~ normal(0, 5); s ~ half_normal(2)
    theta ~ normal(g * yr + h * inc, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[id] - b[it], observed = TRUE)
  })
  for (method in c("mml", "laplace")) {
    # with laplace both fits say that 5 binary answers per person are few
    w0 <- capture_warnings(f0 <- jaba_fit(m, c(x$d, x$std), method = method, threads = 1L))
    w <- capture_warnings(f <- jaba_fit(m, c(x$d, x$raw), method = method, threads = 1L))
    expect_identical(w, w0)
    expect_identical(as.integer(f$convergence), 0L)
    expect_equal(f$value, f0$value, tolerance = 1e-8)
    expect_lt(max(abs(coef(f)[c("g", "h")] * c(6, 15000) - coef(f0)[c("g", "h")]) / f0$se[c("g", "h")]), 0.005)
    expect_equal(unname(f$se[c("g", "h", "s")]) * c(6, 15000, 1), unname(f0$se[c("g", "h", "s")]), tolerance = 2e-3)
  }
  expect_output(print(f), "the predictors of g, h have large numbers.*subtract the mean")
  # MAP: the prior of the intercepts is about the value at year 0, and this is said
  expect_warning(jaba_fit(m, c(x$d, x$raw), method = "map", threads = 1L), "slope of a predictor whose mean is large for its SD.*Subtract the mean")
  expect_silent(jaba_fit(m, c(x$d, x$std), method = "map", threads = 1L))
})

test_that("jaba_cut(): both kinds of standard errors with a year and an income", {
  skip_if_not_installed("lumos")
  x <- raw_x_data()
  m <- jaba_model({
    b ~ normal(0, 5, dim = J) |> cut(); g ~ normal(0, 5); h ~ normal(0, 5); s ~ half_normal(2)
    theta ~ normal(g * yr + h * inc, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[id] - b[it], observed = TRUE)
  })
  for (se in c("corrected", "sandwich")) {
    f0 <- jaba_cut(m, c(x$d, x$std), se = se, threads = 1L)
    f <- jaba_cut(m, c(x$d, x$raw), se = se, threads = 1L)
    expect_equal(f$value, f0$value, tolerance = 1e-8)
    a <- summary(f)
    b <- summary(f0)
    k <- match(c("g", "h", "s"), b$par)
    expect_lt(max(abs(a$estimate[k] * c(6, 15000, 1) - b$estimate[k]) / b$se[k]), 0.005)
    expect_equal(a$se[k] * c(6, 15000, 1), b$se[k], tolerance = 2e-3)
  }
})

test_that("generalized inverses do not take the small variance of a slope on an income for 0", {
  V <- crossprod(matrix(c(1, 0.3, 0.2, 0, 1, 0.4, 0, 0, 1), 3)) * outer(c(1, 1e-7, 1), c(1, 1e-7, 1))
  expect_equal(cut_pinv(V) %*% V, diag(3), tolerance = 1e-6)
  V0 <- rbind(cbind(V, 0), 0)
  expect_equal(cut_pinv(V0) %*% V0, diag(c(1, 1, 1, 0)), tolerance = 1e-6)
  expect_equal(pd_inverse(V) %*% V, diag(3), tolerance = 1e-6)
  expect_null(pd_inverse(matrix(1, 2, 2)))
})

test_that("method = \"map\": a warning about a raw year with usual priors, and none when the mean is not large for the SD", {
  skip_if_not_installed("lumos")
  x <- raw_x_data()
  d <- c(x$d, list(yr = x$raw$yr, inc = x$raw$inc))
  for (p in c(1, 3)) {
    m <- eval(bquote(jaba_model({
      b ~ normal(0, .(p), dim = J); g ~ normal(0, 3); s ~ half_normal(3)
      theta ~ normal(g * yr, s, dim = N) |> quadrature()
      y ~ bernoulli(logit = theta[id] - b[it], observed = TRUE)
    })))
    expect_warning(jaba_fit(m, d, threads = 1L), "`g` looks like the slope of a predictor whose mean is large for its SD")
    # an income with a mean of 2.7 SDs
    d2 <- d
    d2$yr <- d$inc
    expect_no_warning(jaba_fit(m, d2, threads = 1L), message = "mean is large for its SD")
  }
})

test_that("jaba_fit(): school effects, counts and a time in seconds", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    m0 ~ normal(0, 1000); g ~ normal(0, 1000); su ~ half_normal(9)
    u ~ normal(0, su, dim = G) |> laplace()
    y ~ poisson(log = m0 + g * x + u[sc], observed = TRUE)
  })
  # the slope per SD was 0.02 and 0.03 for 0.31 and 0.36, with convergence 0
  for (seed in 1:2) {
    set.seed(seed)
    N <- 240
    G <- 16
    sc <- rep(1:G, length.out = N)
    z <- rnorm(N)
    d <- list(G = G, sc = sc, y = rpois(N, exp(.4 + .3 * z + rnorm(G, 0, .4)[sc])))
    f0 <- jaba_fit(m, c(d, list(x = z)), method = "mml", threads = 1L)
    expect_silent(f <- jaba_fit(m, c(d, list(x = 1.7e9 + 5e7 * z)), method = "mml", threads = 1L))
    expect_equal(f$value, f0$value, tolerance = 1e-7)
    expect_equal(coef(f)[["g"]] * 5e7, coef(f0)[["g"]], tolerance = 1e-3)
    expect_equal(f$se[["g"]] * 5e7, f0$se[["g"]], tolerance = 2e-3)
  }
})
