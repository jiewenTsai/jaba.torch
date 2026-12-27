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

test_that("method = \"map\": no warning about a raw predictor when it is not the slope that has the large numbers", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 240
  G <- 12
  sc <- rep(1:G, length.out = N)
  z <- rnorm(N)
  u <- rnorm(G, 0, .4)[sc]
  n <- round(rnorm(N, 1000, 100))
  d <- list(G = G, sc = sc, z = z, n = n, y = rpois(N, n * exp(-.5 + .1 * z + u)), yr = sample(2000:2020, N, TRUE))
  # exposures
  m <- jaba_model({
    m0 ~ normal(0, 5); g ~ normal(0, 5); su ~ half_normal(3); u ~ normal(0, su, dim = G) |> laplace()
    y ~ poisson(n * exp(m0 + g * z + u[sc]), observed = TRUE)
  })
  expect_silent(f <- jaba_fit(m, d, threads = 1L))
  expect_identical(f$records$raw_units, "g")
  # known standard errors
  d$n <- round(rnorm(N, 400, 40))
  d$y <- .2 + .1 * z + u + rnorm(N) / sqrt(d$n)
  m <- jaba_model({
    m0 ~ normal(0, 5); g ~ normal(0, 5); su ~ half_normal(3); u ~ normal(0, su, dim = G) |> laplace()
    y ~ normal(m0 + g * z + u[sc], 1 / sqrt(n), observed = TRUE)
  })
  expect_silent(jaba_fit(m, d, threads = 1L))
  # a year with priors so wide that they do not matter, and a year that is centred in the model
  d$y <- .05 * (d$yr - 2010) + rnorm(N)
  m <- jaba_model({ m0 ~ normal(0, 10000); g ~ normal(0, 5); e ~ half_normal(5); y ~ normal(m0 + g * yr, e, observed = TRUE) })
  expect_silent(jaba_fit(m, d, threads = 1L))
  m <- jaba_model({ m0 ~ normal(0, 5); g ~ normal(0, 5); e ~ half_normal(5); y ~ normal(m0 + g * (yr - 2010), e, observed = TRUE) })
  expect_silent(jaba_fit(m, d, threads = 1L))
})

test_that("method = \"map\": a warning whenever the priors of the intercepts change the slope, also with small numbers or a large outcome", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 300
  G <- 15
  sc <- rep(1:G, length.out = N)
  yr <- sample(2000:2020, N, TRUE)
  far <- "looks like the slope of a predictor whose mean is large for its SD"
  # test scores with a mean of 500 and an SD of 100
  m <- jaba_model({
    m0 ~ normal(500, 200); g ~ normal(0, 50); e ~ half_normal(200); su ~ half_normal(50); u ~ normal(0, su, dim = G) |> laplace()
    y ~ normal(m0 + g * x + u[sc], e, observed = TRUE)
  })
  d <- list(G = G, sc = sc, x = yr, y = 500 + 3 * (yr - 2010) + rnorm(G, 0, 25)[sc] + rnorm(N, 0, 95))
  expect_warning(f <- jaba_fit(m, d, threads = 1L), paste0("`g` ", far))
  d$x <- yr - 2010
  expect_silent(f0 <- jaba_fit(m, d, threads = 1L))
  expect_gt(coef(f0)[["g"]], 20 * coef(f)[["g"]])
  # an age, in a design matrix: only its own column is named
  age <- rnorm(N, 15.8, .3)
  m <- jaba_model({ b ~ normal(0, 5, dim = 3); e ~ half_normal(5); y ~ normal(X %*% b, e, observed = TRUE) })
  z <- rnorm(N)
  expect_warning(jaba_fit(m, list(X = cbind(1, age, z), y = 1.5 * (age - 15.8) + .2 * z + rnorm(N)), threads = 1L), paste0("jaba_fit: `b\\[2\\]` ", far))
  # thresholds in a matrix (graded response model)
  J <- 4
  d <- list(P = N, J = J, id = rep(1:N, J), it = rep(1:J, each = N), yr = yr)
  l <- (.4 * (yr - 2010) / 6 + rnorm(N))[d$id] + rlogis(N * J)
  d$y <- 1L + (l > -1) + (l > 1)
  m <- jaba_model({
    k ~ normal(0, 3, dim = c(J, 2)) |> ordered(); g ~ normal(0, 5); th ~ normal(g * yr, 1, dim = P) |> quadrature()
    y ~ ordered_logistic(th[id], k[it, ], observed = TRUE)
  })
  expect_warning(jaba_fit(m, d, threads = 1L), paste0("`g` ", far))
  # difficulties that are integrated out
  x <- raw_x_data()
  m <- jaba_model({
    b ~ normal(0, 3, dim = J) |> laplace(); g ~ normal(0, 5); s ~ half_normal(3); theta ~ normal(g * yr, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[id] - b[it], observed = TRUE)
  })
  expect_warning(jaba_fit(m, c(x$d, x$raw), threads = 1L), paste0("`g` ", far))
})

test_that("method = \"map\": the warning about raw predictors goes by the effect of the priors, not by how the model is written", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 300
  G <- 12
  sc <- rep(1:G, length.out = N)
  yr <- sample(2000:2020, N, TRUE)
  z <- rnorm(N)
  w <- rnorm(N, 10, 1)
  d <- list(G = G, sc = sc, yr = yr, cy = yr - 2010, dd = sc %% 2, z = z, w = w)
  d$y <- .05 * d$cy + rnorm(G, 0, .4)[sc] + rnorm(N)
  d$y100 <- 100 + .5 * d$cy + rnorm(N, 0, 5)
  d$yn <- rpois(N, 3 * exp(-.04 * d$cy))
  d$yw <- 100 + 2 * z + 1.5 * w * rnorm(N)
  # names of the parameters in the warning
  warned <- function(m) {
    w <- grep("mean is large for its SD", capture_warnings(jaba_fit(m, d[intersect(names(d), all.vars(m$expr))], threads = 1L)), value = TRUE)
    if (length(w)) sub("^jaba_fit: (.*) looks like.*$", "\\1", w) else ""
  }
  slopes <- function(x, sd) {
    eval(bquote(jaba_model({
      m0 ~ normal(0, .(sd)); g ~ normal(0, 5); su ~ half_normal(3); sb ~ half_normal(1); e ~ half_normal(5)
      u ~ normal(m0, su, dim = G) |> laplace(); b ~ normal(g, sb, dim = G) |> laplace()
      y ~ normal(u[sc] + b[sc] * .(x), e, observed = TRUE)
    })))
  }
  # the mean of random slopes
  expect_identical(warned(slopes(quote(yr), 5)), "`g`")
  expect_identical(warned(slopes(quote(yr), 5000)), "")
  expect_identical(warned(slopes(quote(cy), 5)), "")
  # intercepts with a positive or bounded prior, next to a dummy
  expect_identical(warned(jaba_model({
    m0 ~ half_normal(50); k ~ normal(0, 5); g ~ normal(0, 5); e ~ half_normal(5)
    y100 ~ normal(m0 + k * dd + g * yr, e, observed = TRUE)
  })), "`g`")
  expect_identical(warned(jaba_model({
    m0 ~ half_normal(50); k ~ normal(0, 5); g ~ normal(0, 5); e ~ half_normal(5)
    y100 ~ normal(m0 + k * dd + g * cy, e, observed = TRUE)
  })), "")
  expect_identical(warned(jaba_model({
    m0 ~ uniform(-5, 5); k ~ normal(0, 5); g ~ normal(0, 5); e ~ half_normal(5)
    y ~ normal(m0 + k * dd + g * yr, e, observed = TRUE)
  })), "`g`")
  expect_identical(warned(jaba_model({
    A ~ gamma(1, 1); k ~ normal(0, 5); g ~ normal(0, 5)
    yn ~ poisson(A * exp(g * yr + k * dd), observed = TRUE)
  })), "`g`")
  # an SD that multiplies known weights is not a slope
  for (v in expression(e * w, e / sqrt(1 / w))) {
    expect_identical(warned(eval(bquote(jaba_model({
      m0 ~ normal(0, 5); g ~ normal(0, 5); e ~ half_normal(500)
      yw ~ normal(m0 + g * z, .(v), observed = TRUE)
    })))), "")
  }
  # the prior of the slope of a year pulls the coefficient of its square
  expect_identical(warned(jaba_model({
    m0 ~ normal(0, 1e8); g ~ normal(0, 5); h ~ normal(0, 5); e ~ half_normal(5)
    y ~ normal(m0 + g * yr + h * yr^2, e, observed = TRUE)
  })), "`h`")
})

test_that("method = \"map\": the warning about raw predictors comes when the year is multiplied by other data, for rates with an exposure, and with a positive intercept at 0", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 300
  J <- 5
  yr <- sample(2000:2020, N, TRUE)
  cy <- yr - 2010
  d <- list(P = N, J = J, id = rep(1:N, J), it = rep(1:J, each = N), g3 = rep(1:3, length.out = N), ex = runif(N, .5, 3), w = runif(N, .6, 1.8),
    dd = rep(0:1, length.out = N), lam = c(.5, .8, 1.2, 1.6, 2))
  e <- rnorm(N)
  d$yn <- rpois(N, 2 * d$ex * exp(-.04 * cy))
  d$yb <- rbinom(N * J, 1, plogis(d$lam[d$it] * (.07 * cy + rnorm(N))[d$id] - seq(-1, 1, length.out = J)[d$it]))
  d$yg <- 60 + c(0, 3, -2)[d$g3] + .4 * cy + 4 * e
  d$yw <- d$w * (3 + .08 * cy) + e
  d$yd <- d$dd * (1 + .08 * cy) + e
  # the year and the centred year: names of the parameters in the warning
  warned <- function(m) {
    vapply(list(yr, cy), \(x) {
      w <- capture_warnings(f <- jaba_fit(m, c(d, list(x = x))[intersect(c(names(d), "x"), all.vars(m$expr))], method = "map", threads = 1L))
      w <- grep("mean is large for its SD", w, value = TRUE)
      if (length(w)) sub("^jaba_fit: (.*) looks like.*$", "\\1", w) else ""
    }, "")
  }
  # rates with an exposure
  expect_identical(warned(jaba_model({ r ~ gamma(2, 1); g ~ normal(0, 1); yn ~ poisson(ex * r * exp(g * x), observed = TRUE) })), c("`g`", ""))
  expect_identical(warned(jaba_model({
    r ~ gamma(2, 1, dim = 3); g ~ normal(0, 1); yn ~ poisson(ex * r[g3] * exp(g * x), observed = TRUE)
  })), c("`g`", ""))
  # known discriminations
  irt <- function(sd) eval(bquote(jaba_model({
    b ~ normal(0, .(sd), dim = J); g ~ normal(0, 5); s ~ half_normal(3); th ~ normal(g * x, s, dim = P) |> quadrature()
    yb ~ bernoulli(logit = lam[it] * th[id] - b[it], observed = TRUE)
  })))
  expect_identical(warned(irt(3)), c("`g`", ""))
  expect_identical(warned(irt(5000)), c("", ""))
  # positive intercepts, one of them estimated at 0
  expect_identical(warned(jaba_model({
    a ~ half_normal(50, dim = 3); g ~ normal(0, 5); e ~ half_normal(5); yg ~ normal(a[g3] + g * x, e, observed = TRUE)
  })), c("`g`", ""))
  # weights
  wls <- function(sd) eval(bquote(jaba_model({
    m0 ~ normal(0, .(sd)); g ~ normal(0, 5); e ~ half_normal(5); yw ~ normal((m0 + g * x) * w, e, observed = TRUE)
  })))
  expect_identical(warned(wls(5)), c("`g`", ""))
  expect_identical(warned(wls(5000)), c("", ""))
  # a slope of the year in one group only
  one <- function(sd) eval(bquote(jaba_model({
    m0 ~ normal(0, 5); k ~ normal(0, .(sd)); g ~ normal(0, 5); e ~ half_normal(5); yd ~ normal(m0 + k * dd + g * x * dd, e, observed = TRUE)
  })))
  expect_identical(warned(one(5)), c("`g`", ""))
  expect_identical(warned(one(5000)), c("", ""))
})
