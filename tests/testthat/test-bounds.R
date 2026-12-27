# 先驗的界限（lower =、upper =、uniform()）：估計值、SE 與抽樣的目標，都和手寫的密度比
bd <- function() {
  set.seed(1)
  N <- 25L
  J <- 4L
  d <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N), lo = c(0.1, 0.2, 0.3, 0.4), up = c(0.5, 0.55, 0.6, 0.65),
    tl = c(-0.3, -0.1, 0.1, 0.2), tu = c(0.2, 0.4, 0.6, 0.7))
  d$y <- rbinom(N * J, 1, plogis(rnorm(N)[d$person] - c(-1, -0.3, 0.4, 1)[d$item]))
  d
}
bd_nll <- function(d) {
  g <- seq(-8, 8, length.out = 321)
  function(b, lp) {
    L <- sapply(g, \(t) {
      e <- t - b[d$item]
      tapply(ifelse(d$y == 1, plogis(e, log.p = TRUE), plogis(-e, log.p = TRUE)), d$person, sum) + dnorm(t, log = TRUE)
    })
    m <- apply(L, 1, max)
    -sum(m + log(rowSums(exp(L - m)))) - d$N * log(diff(g)[1]) - lp(b)
  }
}
bd_model <- function(prior) {
  eval(bquote(jaba_model({
    b ~ .(prior)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })))
}

test_that("bounds hold for every prior that takes them, with one bound for all or one per element", {
  d <- bd()
  nll <- bd_nll(d)
  e <- 1e-6
  cases <- list(
    list(quote(normal(0, 2, lower = tl, upper = tu, dim = J)), \(b) sum(dnorm(b, 0, 2, log = TRUE)), d$tl, d$tu),
    list(quote(lognormal(0, 0.7, lower = 0.5, dim = J)), \(b) sum(dlnorm(b, 0, 0.7, log = TRUE)), 0.5, 9),
    list(quote(lognormal(0, 0.7, lower = lo, upper = up, dim = J)), \(b) sum(dlnorm(b, 0, 0.7, log = TRUE)), d$lo, d$up),
    list(quote(gamma(2, 2, lower = 0.5, dim = J)), \(b) sum(dgamma(b, 2, 2, log = TRUE)), 0.5, 9),
    list(quote(gamma(2, 2, lower = lo, upper = up, dim = J)), \(b) sum(dgamma(b, 2, 2, log = TRUE)), d$lo, d$up),
    list(quote(exponential(1, lower = 0.5, upper = 1, dim = J)), \(b) -sum(b), 0.5, 1),
    list(quote(exponential(1, upper = up, dim = J)), \(b) -sum(b), e, d$up),
    list(quote(beta(2, 3, lower = 0.3, upper = 0.5, dim = J)), \(b) sum(dbeta(b, 2, 3, log = TRUE)), 0.3, 0.5),
    list(quote(beta(2, 3, lower = lo, dim = J)), \(b) sum(dbeta(b, 2, 3, log = TRUE)), d$lo, 1 - e),
    list(quote(student_t(4, 0, 1, lower = -0.2, dim = J)), \(b) sum(dt(b, 4, log = TRUE)), -0.2, 9),
    list(quote(student_t(4, 0, 1, lower = tl, upper = tu, dim = J)), \(b) sum(dt(b, 4, log = TRUE)), d$tl, d$tu),
    list(quote(uniform(tl, tu, dim = J)), \(b) 0, d$tl, d$tu))
  for (z in cases) {
    lo <- rep_len(z[[3]], 4L)
    up <- rep_len(z[[4]], 4L)
    f <- suppressWarnings(jaba_fit(bd_model(z[[1]]), d, slope_prior = "model", boundary = FALSE, threads = 1L))
    o <- optim(pmin(pmax(rep(0.3, 4), lo + 1e-4), up - 1e-4), \(b) nll(b, z[[2]]), method = "L-BFGS-B", lower = lo, upper = up, control = list(factr = 10))
    expect_equal(unname(coef(f)), o$par, tolerance = 1e-4, info = deparse1(z[[1]]))
  }
})

test_that("an estimate on its bound has no standard error, and the others are conditional on it", {
  d <- bd()
  nll <- bd_nll(d)
  m <- bd_model(quote(normal(0, 2, lower = -0.2, dim = J)))
  expect_warning(f <- jaba_fit(m, d, slope_prior = "model", threads = 1L), "`b\\[1\\]`.*lies on a bound of its prior.*jaba_draws")
  b <- unname(coef(f))
  at <- which(b < -0.2 + 1e-6)
  expect_true(length(at) >= 1L && length(at) < 4L)
  expect_equal(unname(f$se[at]), rep(0, length(at)))
  free <- setdiff(1:4, at)
  H <- optimHess(b[free], \(x) nll(replace(b, free, x), \(b) sum(dnorm(b, 0, 2, log = TRUE))))
  expect_equal(unname(f$se[free]), sqrt(diag(solve(H))), tolerance = 1e-3)
  expect_output(print(summary(f)), "at a bound of the prior")
})

test_that("method = \"laplace\": standard errors with an estimate on its bound are the sandwich of the model without this parameter", {
  # effects that are not normal, so that the sandwich is not the inverse Hessian
  set.seed(3)
  N <- 150L
  J <- 4L
  Y <- 0.5 + rexp(N) - 1 + matrix(rnorm(N * J, 0, 0.8) * c(0.5, 1.5)[1 + seq_len(N) %% 2], N)
  m <- jaba_model({
    mu ~ normal(0, 50); s ~ uniform(0, 0.5); e ~ half_normal(50)
    theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(mu + theta[id], e, observed = TRUE)
  })
  expect_warning(f <- jaba_fit(m, list(N = N, id = rep(1:N, J), y = as.vector(Y)), method = "laplace", threads = 1L), "`s` lies on a bound of its prior")
  per <- function(q) {
    R <- chol(0.25 + diag(exp(2 * q[2]), J))
    -sum(log(diag(R))) - 0.5 * colSums(backsolve(R, t(Y - q[1]), transpose = TRUE)^2)
  }
  q <- c(coef(f)[["mu"]], log(coef(f)[["e"]]))
  H <- solve(optimHess(q, \(q) -sum(per(q)), control = list(ndeps = c(1e-4, 1e-4))))
  G <- vapply(1:2, \(k) { e <- replace(c(0, 0), k, 1e-5); (per(q + e) - per(q - e)) / 2e-5 }, numeric(N))
  hand <- sqrt(diag(H %*% crossprod(G) %*% H))
  expect_equal(unname(f$se), c(hand[1], 0, hand[2]), tolerance = 1e-3)
  # with the bound the estimate of mu is the mean of the person means
  expect_equal(f$se[["mu"]], sd(rowMeans(Y)) / sqrt(N), tolerance = 5e-3)
})

test_that("the sampler works on an unbounded scale, and its density is the truncated one with the Jacobian", {
  set.seed(5)
  x <- rnorm(20, -0.3)
  d <- list(x = x, g = rep(1:2, 10), lo = c(-0.4, -0.1), up = c(0.3, 0.6))
  one <- function(prior) eval(bquote(jaba_model({ mu ~ .(prior); x ~ normal(mu[g], 1, observed = TRUE) })))
  cases <- list(
    list(quote(normal(0, 2, lower = lo, dim = 2)), \(m) dnorm(m, 0, 2, log = TRUE), \(z) d$lo + exp(z), \(z) z),
    list(quote(student_t(4, 0, 1, upper = up, dim = 2)), \(m) dt(m, 4, log = TRUE), \(z) d$up - exp(z), \(z) z),
    list(quote(uniform(lo, up, dim = 2)), \(m) 0 * m, \(z) d$lo + (d$up - d$lo) * plogis(z), \(z) dlogis(z, log = TRUE)),
    list(quote(gamma(2, 2, lower = 0.1, dim = 2)), \(m) dgamma(m, 2, 2, log = TRUE), \(z) 0.1 * exp(exp(z)), \(z) log(0.1) + exp(z) + z),
    list(quote(beta(2, 3, upper = 0.5, dim = 2)), \(m) dbeta(m, 2, 3, log = TRUE), \(z) plogis(-exp(z)), \(z) dlogis(-exp(z), log = TRUE) + z))
  zz <- rbind(c(-2, 0.3), c(0.1, -1), c(0.5, 0.2), c(-4, -3))
  for (z in cases) {
    f <- jaba_fit(one(z[[1]]), d, jacobian = TRUE, slope_prior = "model", boundary = FALSE, threads = 1L, se = FALSE)
    md <- f$spec$module
    expect_false(any(is.finite(c(md$lower, md$upper))))
    got <- apply(zz, 1, \(q) -as.numeric(md$prior(list(mu = torch::torch_tensor(q, dtype = torch::torch_float64())))))
    want <- apply(zz, 1, \(q) {
      m <- z[[3]](q)
      sum(dnorm(d$x, m[d$g], 1, log = TRUE)) + sum(z[[2]](m)) + sum(z[[4]](q))
    })
    expect_equal(got - got[1], want - want[1], tolerance = 1e-6, info = deparse1(z[[1]]))
    expect_equal(md$transform$to_natural(list(mu = torch::torch_tensor(zz[1, ], dtype = torch::torch_float64())))[[1L]] |> as.numeric(),
      z[[3]](zz[1, ]), tolerance = 1e-6, info = deparse1(z[[1]]))
  }
})

test_that("bounds that cannot be honoured stop", {
  d <- bd()
  for (u in list(quote(normal(0, 1, lower = 0, dim = N) |> laplace()), quote(normal(0, 1, lower = 0, dim = N) |> quadrature()))) {
    m <- eval(bquote(jaba_model({ b ~ normal(0, 1, dim = J); u ~ .(u); y ~ bernoulli(logit = u[person] - b[item], observed = TRUE) })))
    expect_error(jaba_fit(m, d, threads = 1L), "latent variable `u` has a bound")
  }
  d$y3 <- rep(1:3, length.out = length(d$y))
  m <- jaba_model({ k ~ normal(0, 1, lower = 0.4, dim = 2) |> ordered(); theta ~ normal(0, 1, dim = N) |> quadrature(); y3 ~ ordered_logistic(theta[person], k, observed = TRUE) })
  expect_error(jaba_fit(m, d, threads = 1L), "`k` is ordered\\(\\) and its prior has a bound")
})

test_that("a range far in the tail of a prior keeps its probability", {
  set.seed(5)
  d <- list(y = rnorm(5, 0.5))
  z <- list(list(quote(beta(2, 30, lower = .8)), \(x) dbeta(x, 2, 30, log = TRUE), c(.8, 1), integrate(\(x) dbeta(x, 2, 30), .8, 1, rel.tol = 1e-10)$value),
    list(quote(gamma(2, 2, lower = 30)), \(x) dgamma(x, 2, 2, log = TRUE), c(30, 60), pgamma(30, 2, 2, lower.tail = FALSE)))
  for (k in z) {
    f <- suppressWarnings(jaba_fit(eval(bquote(jaba_model({ b ~ .(k[[1]]); y ~ normal(b, 3, observed = TRUE) }))), d, threads = 1L))
    ll <- \(b) sum(dnorm(d$y, b, 3, log = TRUE))
    o <- optimize(\(b) ll(b) + k[[2]](b), k[[3]], maximum = TRUE, tol = 1e-10)
    expect_equal(unname(coef(f)), o$maximum, tolerance = 1e-5, info = deparse1(k[[1]]))
    expect_equal(-f$value, ll(coef(f)) + k[[2]](unname(coef(f))) - log(k[[4]]), tolerance = 1e-6, info = deparse1(k[[1]]))
  }
})

test_that("a slope with narrow bounds is on a bound only when it is there", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    m0 ~ normal(0, 50); g ~ uniform(-1e-7, 1e-7); s ~ half_normal(5); e ~ half_normal(5)
    th ~ normal(m0 + g * x, s, dim = N) |> quadrature()
    y ~ normal(th[id], e, observed = TRUE)
  })
  set.seed(1)
  N <- 200
  z <- rnorm(N)
  id <- rep(1:N, 4)
  d <- list(N = N, id = id, x = 1.7e9 + 5e7 * z, y = (.5 * z + rnorm(N))[id] + rnorm(4 * N, 0, .7))
  # a time in seconds; the person means follow lm()
  ref <- summary(lm(rowMeans(matrix(d$y, N)) ~ z))$coefficients["z", ]
  expect_silent(f <- jaba_fit(m, d, method = "mml", threads = 1L))
  expect_equal(coef(f)[["g"]] * 5e7, ref[[1]], tolerance = 1e-4)
  expect_equal(f$se[["g"]] * 5e7, ref[[2]] * sqrt((N - 2) / N), tolerance = 1e-3)
  f <- suppressWarnings(jaba_fit(m, d, method = "laplace", threads = 1L))
  expect_gt(f$se[["g"]] * 5e7, 0.05)
  # and on it
  m$expr[[3]] <- quote(g ~ uniform(-1e-9, 1e-9))
  expect_warning(f <- jaba_fit(m, d, method = "mml", threads = 1L), "`g` lies on a bound of its prior")
  expect_identical(f$se[["g"]], 0)
})

test_that("jaba_cut() gives one message about an estimate on a bound of its prior", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    b ~ normal(0, 50, dim = J) |> cut(); g ~ normal(0, 50); s ~ uniform(0, .3); e ~ half_normal(50)
    theta ~ normal(g * x, s, dim = N) |> quadrature()
    y ~ normal(theta[id] + b[it], e, observed = TRUE)
  })
  set.seed(21)
  N <- 200
  J <- 4
  id <- rep(1:N, J)
  x <- rnorm(N)
  d <- list(N = N, J = J, id = id, it = rep(1:J, each = N), x = x, y = (.3 * x + rnorm(N))[id] + rnorm(N * J, 0, .8))
  w <- capture_warnings(f <- jaba_cut(m, d, threads = 1L))
  expect_match(w, "`s` lies on a bound of its prior", all = FALSE)
  expect_length(grep("not positive definite", w), 0L)
  s <- summary(f)
  expect_identical(s$se[s$par == "s"], 0)
  expect_gt(s$se[s$par == "g"], 0.03)
})
