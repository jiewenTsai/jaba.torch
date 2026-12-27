# 求積的獨立檢查，以及有折角、有跳躍的函數。邊際概似用很細的固定格點手算
dc <- function() {
  set.seed(1)
  N <- 30L
  J <- 6L
  d <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(rnorm(N)[d$person] - seq(-1, 1, length.out = J)[d$item]))
  d
}
dc_ll <- function(d, eta) {
  g <- seq(-9, 9, length.out = 3001)
  function(b) sum(log(sapply(seq_len(d$N), \(p) {
    l <- dnorm(g, log = TRUE)
    for (r in which(d$person == p)) l <- l + plogis((2 * d$y[r] - 1) * eta(g, b, r), log.p = TRUE)
    sum(exp(l)) * diff(g)[1]
  })))
}
dc_model <- function(eta, points) {
  eval(bquote(jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = .(points))
    y ~ bernoulli(logit = .(eta), observed = TRUE)
  })))
}

test_that("a posterior with two peaks is found, whatever the number of points", {
  d <- dc()
  for (z in list(list(quote(2 * theta[person]^2 - b[item]), 15, \(g, b, r) 2 * g^2 - b[d$item[r]]),
    list(quote(1 - (theta[person] - b[item])^2), 61, \(g, b, r) 1 - (g - b[d$item[r]])^2))) {
    w <- capture_warnings(f <- jaba_fit(dc_model(z[[1]], z[[2]]), d, slope_prior = "model", threads = 1L))
    expect_match(w, "the integral over `theta` is wrong at the estimates.*two peaks for [0-9]+ of 30 units", all = FALSE)
    r <- f$records$dense_check
    hand <- dc_ll(d, z[[3]])(coef(f))
    expect_equal(r$dense, hand, tolerance = 1e-6)
    expect_equal(r$value, as.numeric(logLik(f)), tolerance = 1e-8)
    expect_gt(abs(r$difference), 0.1)
  }
})

test_that("the check is quiet when the integral is right, for one and two latent variables", {
  d <- dc()
  expect_no_warning(f <- jaba_fit(dc_model(quote(theta[person] - b[item]), 15), d, slope_prior = "model", threads = 1L))
  expect_lt(abs(f$records$dense_check$difference), 1e-3)
  expect_equal(f$records$dense_check$dense, dc_ll(d, \(g, b, r) g - b[d$item[r]])(coef(f)), tolerance = 1e-8)
  d$q1 <- as.numeric(d$item <= 3)
  d$q2 <- 1 - d$q1
  m <- jaba_model({
    b ~ normal(0, 2, dim = J)
    t1 ~ normal(0, 1, dim = N) |> quadrature(points = 11)
    t2 ~ normal(0, 1, dim = N) |> quadrature(points = 11)
    y ~ bernoulli(logit = q1[item] * t1[person] + q2[item] * t2[person] - b[item], observed = TRUE)
  })
  d$q1 <- c(1, 1, 1, 0, 0, 0)
  d$q2 <- 1 - d$q1
  expect_no_warning(f <- jaba_fit(m, d, slope_prior = "model", threads = 1L))
  expect_lt(abs(f$records$dense_check$difference), 1e-2)
  expect_null(suppressWarnings(jaba_fit(m, d, slope_prior = "model", threads = 1L, checks = FALSE))$records$dense_check)
})

test_that("max(), min(), pmax(), pmin() take any number of arguments and reduce as in R", {
  d <- dc()
  z <- list(
    list(quote(min(theta[person] - b[item], 1.5, 2 - b[item])), \(g, b, r) pmin(g - b[d$item[r]], 1.5, 2 - b[d$item[r]])),
    list(quote(theta[person] - b[item] + 0.1 * max(b)), \(g, b, r) g - b[d$item[r]] + 0.1 * max(b)),
    list(quote(theta[person] - pmin(b[item], 5, 9)), \(g, b, r) g - b[d$item[r]]))
  for (k in z) {
    f <- suppressWarnings(jaba_fit(dc_model(k[[1]], 41), d, slope_prior = "model", threads = 1L))
    # 積分在折角上，41 點差 0.01 到 0.02
    expect_equal(as.numeric(logLik(f)), dc_ll(d, k[[2]])(coef(f)), tolerance = 3e-4, info = deparse1(k[[1]]))
  }
})

test_that("a bend gives a right integral, a warning or a stop with the names", {
  d <- dc()
  expect_warning(jaba_fit(dc_model(quote(abs(theta[person]) - b[item]), 21), d, slope_prior = "model", threads = 1L), "`abs\\(theta\\[person\\]\\)` has a bend")
  r <- tryCatch(suppressWarnings(jaba_fit(dc_model(quote(max(theta[person], 0) - b[item]), 61), d, slope_prior = "model", threads = 1L)), error = conditionMessage)
  if (is.character(r)) expect_match(r, "`y` depends on it through `max\\(theta\\[person\\], 0\\)`, which has a bend.*jaba::cond_") else
    expect_true(r$records$dense_check$done)
  m <- jaba_model({ b ~ normal(0, 1, dim = J); theta ~ normal(0, 1, dim = N) |> laplace(); y ~ bernoulli(logit = abs(theta[person]) - b[item], observed = TRUE) })
  expect_error(jaba_fit(m, d, threads = 1L), "function with a bend.*needs a smooth function")
  # 外層參數停在折角上
  expect_warning(jaba_fit(dc_model(quote(theta[person] - pmax(b[item], -0.5)), 15), d, slope_prior = "model", threads = 1L), "stopped at a bend of `pmax")
  # abs(b) 的梯度在 0 是 0：不能停在起點
  f <- suppressWarnings(jaba_fit(dc_model(quote(theta[person] - abs(b[item])), 15), d, slope_prior = "model", threads = 1L))
  o <- optim(rep(0.5, 6), \(b) -dc_ll(d, \(g, b, r) g - abs(b[d$item[r]]))(b) - sum(dnorm(b, 0, 2, log = TRUE)), method = "L-BFGS-B", lower = 0)
  expect_equal(abs(unname(coef(f))), o$par, tolerance = 1e-2)
})

test_that("a jump in an unknown number stops, a condition on data does not", {
  d <- dc()
  for (e in list(quote(step(theta[person] - b[item]) - 0.4), quote((theta[person] > 0) * b[item]), quote(ifelse(theta[person] > 0, 1, 0) - b[item]),
    quote(abs(theta[person] - 0.6) / (theta[person] - 0.6) - b[item]), quote(ifelse(theta[person] > 100, theta[person], 0) - b[item]),
    quote(ifelse(item == 1, step(theta[person]), theta[person]) - b[item]), quote((theta[person] == 0) + theta[person] - b[item]))) {
    expect_error(jaba_fit(dc_model(e, 15), d, threads = 1L), "`y` depends on .* through a jump.*steep curve.*jaba::cond_gibbs", info = deparse1(e))
  }
  expect_error(jaba_fit(dc_model(quote(theta[person] - round(b[item])), 15), d, threads = 1L), "^jaba_fit: jaba_model: .*`round\\(\\)`.*unknown `b`")
  m <- jaba_model({ b ~ normal(0, 1, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature(); hi <- theta[person] > 0; y ~ bernoulli(logit = hi - b[item], observed = TRUE) })
  expect_error(jaba_fit(m, d, threads = 1L), "`y` depends on `theta` through a jump")
  d$x <- as.numeric(d$person > 15)
  f <- jaba_fit(dc_model(quote(theta[person] - step(x - 0.5) * b[item]), 15), d, slope_prior = "model", threads = 1L)
  expect_equal(as.numeric(logLik(f)), dc_ll(d, \(g, b, r) g - (d$x[r] >= 0.5) * b[d$item[r]])(coef(f)), tolerance = 1e-5)
})

test_that("ifelse() works on data and on classes, and the branch not taken cannot spoil the gradient", {
  d <- dc()
  d$k0 <- rep(0:2, 60)
  # k0 = 0 的列在另一個分支是 1 / 0 和 log(0)
  m <- dc_model(quote(ifelse(k0 == 0, theta[person], theta[person] / k0 + log(k0)) - b[item]), 21)
  eta <- \(g, b, r) (if (d$k0[r] == 0) g else g / d$k0[r] + log(d$k0[r])) - b[d$item[r]]
  f <- jaba_fit(m, d, slope_prior = "model", threads = 1L)
  ll <- dc_ll(d, eta)
  expect_equal(as.numeric(logLik(f)), ll(coef(f)), tolerance = 1e-6)
  o <- optim(coef(f) * 0, \(b) -ll(b) - sum(dnorm(b, 0, 2, log = TRUE)), method = "BFGS", control = list(reltol = 1e-11))
  expect_equal(unname(coef(f)), unname(o$par), tolerance = 1e-3)
  expect_true(all(is.finite(f$se) & f$se > 0))
  # 類別決定平均數和 SD
  set.seed(8)
  z <- rbinom(300, 1, 0.4) + 1
  D <- list(n = 300L, y = rnorm(300, c(-1, 1.5)[z], c(0.5, 1)[z]))
  m <- jaba_model({
    m ~ normal(0, 5, dim = 2) |> ordered()
    s ~ lognormal(0, 1, dim = 2)
    w ~ beta(2, 2)
    g ~ bernoulli(w, dim = n) |> enumerate()
    y ~ normal(ifelse(g == 1, m[2], m[1]), ifelse(g == 1, s[2], s[1]), observed = TRUE)
  })
  f <- jaba_fit(m, D, slope_prior = "model", threads = 1L)
  p <- unname(coef(f)[c("m[1]", "m[2]", "s[1]", "s[2]", "w")])
  expect_equal(as.numeric(logLik(f)), sum(log((1 - p[5]) * dnorm(D$y, p[1], p[3]) + p[5] * dnorm(D$y, p[2], p[4]))), tolerance = 1e-8)
})

test_that("a condition whose two sides meet is not called a jump", {
  d <- dc()
  z <- list(list(quote((theta[person] > 0) * theta[person] - b[item]), \(g, b, r) pmax(g, 0) - b[d$item[r]]),
    list(quote(sign(theta[person]) * theta[person]^2 - b[item]), \(g, b, r) sign(g) * g^2 - b[d$item[r]]),
    list(quote(ifelse(theta[person] > b[item], theta[person] - b[item], 0) + 0.3 * theta[person]), \(g, b, r) pmax(g - b[d$item[r]], 0) + 0.3 * g),
    list(quote(ifelse(theta[person] > -1 & item < 9, sqrt(theta[person] + 1), 0) - b[item]), \(g, b, r) sqrt(pmax(g + 1, 0)) - b[d$item[r]]))
  for (k in z) {
    r <- tryCatch(suppressWarnings(jaba_fit(dc_model(k[[1]], 61), d, slope_prior = "model", threads = 1L)), error = conditionMessage)
    if (is.character(r)) {
      expect_match(r, "has a bend", info = deparse1(k[[1]]))
    } else {
      expect_equal(as.numeric(logLik(r)), dc_ll(d, k[[2]])(coef(r)), tolerance = 2e-3, info = deparse1(k[[1]]))
    }
  }
  # 決定性敘述裡的門檻，在另一個敘述裡接得起來
  m <- jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 61)
    up <- theta > 0
    part <- up[person] * theta[person]
    y ~ bernoulli(logit = part - b[item], observed = TRUE)
  })
  r <- tryCatch(suppressWarnings(jaba_fit(m, d, slope_prior = "model", threads = 1L)), error = conditionMessage)
  if (is.character(r)) expect_match(r, "has a bend") else expect_s3_class(r, "lumos_fit")
})

test_that("functions of the user work, with ifelse() too, or stop with their name", {
  d <- dc()
  k0 <- 0.5
  old <- options(jaba.ir.custom_funs = list(
    bent = function(x, at = 0) { z <- x - at; ifelse(z > 0, z, k0 * z) }, soft = function(a) log1p(exp(a)),
    link = function(x) plogis(x, lower.tail = FALSE), hop = function(x) ifelse(x > 0, 1, 0), loop = function(x) if (x > 0) x else 0))
  on.exit(options(old))
  ll <- function(e, eta, points = 61) {
    f <- suppressWarnings(jaba_fit(dc_model(e, points), d, slope_prior = "model", threads = 1L))
    expect_equal(as.numeric(logLik(f)), dc_ll(d, eta)(coef(f)), tolerance = 1e-3, info = deparse1(e))
  }
  # without the C++ engine this one stops with its reason
  if (lumos::lumos_ad_available()) ll(quote(bent(theta[person], at = b[item])), \(g, b, r) { z <- g - b[d$item[r]]; ifelse(z > 0, z, z / 2) })
  ll(quote(soft(theta[person]) - b[item]), \(g, b, r) log1p(exp(g)) - b[d$item[r]], 21)
  ll(quote(2 * link(theta[person]) - b[item]), \(g, b, r) 2 * plogis(-g) - b[d$item[r]], 21)
  expect_error(jaba_fit(dc_model(quote(hop(theta[person]) - b[item]), 15), d, threads = 1L), "`y` depends on `theta` through a jump")
  expect_error(jaba_fit(dc_model(quote(loop(theta[person]) - b[item]), 15), d, threads = 1L), "your function `loop\\(\\)` does not work in this engine")
  here <- function(x) x
  expect_error(jaba_fit(jaba_model({ b ~ normal(0, 1, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = here(theta[person]) - b[item], observed = TRUE) }), d, threads = 1L),
    "`here\\(\\)` is not available in this engine.*jaba.ir.custom_funs = list\\(here = here\\)")
})

test_that("the default number of points is raised once when the integral is wrong; a number in the model stays", {
  d <- dc()
  m <- eval(bquote(jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = .(quote(theta[person]^2 - b[item])), observed = TRUE)
  })))
  expect_message(w <- capture_warnings(f <- jaba_fit(m, d, slope_prior = "model", threads = 1L)), "default of 10 points is not enough.*Refitting with 61 points")
  expect_identical(f$records$refit$to, 61L)
  expect_equal(as.integer(f$spec$points), 61L)
  hand <- dc_ll(d, \(g, b, r) g^2 - b[d$item[r]])(coef(f))
  # 重配以後要嘛是對的，要嘛有警告
  if (abs(as.numeric(logLik(f)) - hand) > 0.15) expect_match(w, "the integral over `theta` is wrong", all = FALSE)
  expect_false(any(grepl("10 adaptive points", w)))
  f <- suppressWarnings(jaba_fit(m, d, slope_prior = "model", threads = 1L, points = 10L))
  expect_null(f$records$refit)
  expect_equal(as.integer(f$spec$points), 10L)
  expect_silent(f <- jaba_fit(dc_model(quote(theta[person] - b[item]), 15), d, slope_prior = "model", threads = 1L))
  expect_null(f$records$refit)
})

test_that("an integral that cannot be computed names the variable, the cause and the way out", {
  d <- dc()
  m <- jaba_model({ b ~ normal(0, 1, dim = J); theta ~ normal(0, 1, dim = N) |> laplace(); y ~ bernoulli(logit = theta[person]^2 - b[item], observed = TRUE) })
  expect_error(suppressWarnings(jaba_fit(m, d, threads = 1L)), "the integral over `theta` cannot be computed.*Laplace approximation.*two peaks.*quadrature\\(points = 61\\)")
})

test_that("a fit that stops at a bend before the maximum reports that it did not converge", {
  set.seed(604)
  N <- 40; J <- 6
  p <- rep(1:N, J); i <- rep(1:J, each = N)
  b0 <- seq(-1, 1, length.out = J)
  d <- list(y = pmax(rnorm(N)[p], b0[i]) + rnorm(N * J, 0, .5), person = p, item = i, N = N, J = J)
  m <- jaba_model({
    b ~ normal(0, 1, dim = J)
    s ~ lognormal(-1, 0.5)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(max(theta[person], b[item]), s, observed = TRUE)
  })
  w <- character()
  r <- tryCatch(withCallingHandlers(jaba_fit(m, d, threads = 1L), warning = \(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }),
    error = conditionMessage)
  if (is.character(r)) expect_match(r, "bend") else if (r$convergence == 0L) expect_lt(max(abs(coef(r)[1:J] - b0)), 0.6) else
    expect_match(w, "not at the maximum: the objective still gets better", all = FALSE)
})
