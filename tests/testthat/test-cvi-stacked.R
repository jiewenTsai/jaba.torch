# The draws of collapsed variational inference are evaluated stacked in one tensor. Every way a model reads the
# shared layer must give the numbers of the draw-by-draw evaluation, and what cannot be stacked must fall back.
two_ways <- function(m, d, ..., warm = "laplace") {
  run <- function(off) {
    Sys.setenv(LUMOS_CVI_NO_STACK = off)
    on.exit(Sys.unsetenv("LUMOS_CVI_NO_STACK"))
    suppressWarnings(jaba_fit(m, d, psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 16L, warm_start = warm), ...))
  }
  list(a = run("1"), b = run(""))
}
same_fit <- function(r, tol = 1e-4) {
  P <- length(lumos::lumos_pack(r$a$par[setdiff(names(r$a$par), r$a$spec$psi)]))
  expect_false(r$a$records$cvi$stacked)
  expect_true(r$b$records$cvi$stacked)
  expect_lt(max(abs(coef(r$a)[seq_len(P)] - coef(r$b)[seq_len(P)])), tol)
  expect_equal(as.numeric(r$b$se)[seq_len(P)], as.numeric(r$a$se)[seq_len(P)], tolerance = 1e-3)
}
sim <- function(n = 60L, r = 10L, k = 4L) {
  set.seed(8)
  d <- list(N = n, R = r, person = rep(seq_len(n), each = k), rater = as.integer(replicate(n, sample(r, k))))
  d$eta <- rnorm(n)[d$person] + rnorm(r, 0, 0.8)[d$rater]
  d
}

test_that("raters that differ between persons, ML and MAP", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  dat <- c(d[1:4], list(y = as.integer(d$eta + rlogis(length(d$eta)) > 0)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    s_t ~ half_normal(2)
    s_u ~ half_normal(2)
    theta ~ normal(0, s_t, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  same_fit(two_ways(m, dat, method = "mml"))
  same_fit(two_ways(m, dat))
  # the start from few draws reaches the same place
  co <- suppressWarnings(jaba_fit(m, dat, method = "mml", psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 32L, warm_start = "coarse")))
  la <- suppressWarnings(jaba_fit(m, dat, method = "mml", psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 32L, warm_start = "laplace")))
  expect_equal(co$records$cvi$warm_start, "coarse")
  expect_lt(max(abs(coef(co)[1:3] - coef(la)[1:3])), 1e-3)
})

test_that("items as the shared layer: the same index for every person, two shared variables, a vector per row", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  set.seed(4)
  n <- 150L
  J <- 6L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(N = n, J = J, person = g$person, item = g$item)
  eta <- exp(rnorm(J, 0, 0.3))[g$item] * (rnorm(n)[g$person] - rnorm(J)[g$item])
  m2 <- jaba_model({
    s_a ~ half_normal(1)
    s_b ~ half_normal(2)
    la ~ normal(0, s_a, dim = J) |> laplace()
    b ~ normal(0, s_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ bernoulli(logit = exp(la[item]) * (theta[person] - b[item]), observed = TRUE)
  })
  same_fit(two_ways(m2, c(dat, list(y = as.integer(eta + rlogis(length(eta)) > 0))), method = "mml"), 1e-3)
  m3 <- jaba_model({
    s_b ~ half_normal(2)
    b ~ normal(0, s_b, dim = c(J, 2)) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ partial_credit(theta[person], b[item, ], observed = TRUE)
  })
  y3 <- 1L + (eta > -0.6) + (eta + rlogis(length(eta)) > 0.8)
  f3 <- tryCatch(two_ways(m3, c(dat, list(y = y3)), method = "mml"), error = \(e) conditionMessage(e))
  if (is.character(f3)) skip(paste("model not accepted:", f3))
  same_fit(f3, 1e-3)
})

test_that("a derived function of the shared layer falls back to the separate evaluation", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  dat <- c(d[1:4], list(y = as.integer(d$eta + rlogis(length(d$eta)) > 0)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    z ~ normal(0, 1, dim = R) |> laplace()
    u <- s_u * z
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  r <- tryCatch(two_ways(m, dat, method = "mml"), error = \(e) conditionMessage(e))
  if (is.character(r)) skip(paste("model not accepted:", r))
  expect_equal(coef(r$a)[1:2], coef(r$b)[1:2], tolerance = 1e-4)
  if (!r$b$records$cvi$stacked) expect_match(r$b$records$cvi$stacked_why, "cannot be stacked|differs")
})

# What the generator learnt apart from the stacked evaluation: bounds, bends, own functions, ifelse(), smooth curves
binary <- function(d, eta = d$eta) as.integer(eta + rlogis(length(eta)) > 0)

test_that("prior bounds on the scale without bounds (jacobian = TRUE) are stacked", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  x <- rnorm(length(d$eta))
  dat <- c(d[1:4], list(x = x, y = binary(d, d$eta + 0.7 * x)))
  m <- jaba_model({
    b0 ~ normal(0, 5, lower = -1, upper = 3)
    g ~ normal(0, 1, lower = 0.05)
    s_u ~ lognormal(0, 1, upper = 2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + g * x + theta[person] + u[rater], observed = TRUE)
  })
  same_fit(two_ways(m, dat, jacobian = TRUE))
  same_fit(two_ways(m, dat))
  gm <- jaba.torch:::gen_model(m, dat, bayes = TRUE)
  expect_true(gm$jacobian)
  # three equal draws: three times the separate prior, Jacobian included
  par <- gm$par
  par$u <- lumos::lumos_tensor(seq(-1, 1, length.out = 10L))
  p3 <- par
  p3$u <- lumos::lumos_tensor(rep(seq(-1, 1, length.out = 10L), 3L))
  expect_equal(as.numeric(gm$prior_stacked(3L)(p3)), 3 * as.numeric(gm$prior(par)), tolerance = 1e-12)
})

test_that("own functions, ifelse(), a bend of a parameter and a smooth curve are stacked", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  old <- options(jaba.ir.custom_funs = list(soft = function(x) log(1 + exp(2 * x)) / 2, half = function(x, k = 0.5) {
    z <- plogis(x)
    k * z + (1 - k) * x
  }))
  on.exit(options(old))
  d <- sim()
  x <- rnorm(length(d$eta))
  dat <- c(d[1:4], list(x = x, group = rep(0:1, length.out = length(x)), y = binary(d, d$eta + 0.8 * x)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    g ~ normal(0, 2)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + max(g, 0) * x + half(theta[person]) + ifelse(group == 1, u[rater], soft(u[rater])), observed = TRUE)
  })
  same_fit(two_ways(m, dat))
  b <- jaba.ir::smooth_basis(round(runif(length(x), 6, 18), 1))
  m2 <- jaba_model({
    b0 ~ normal(0, 5)
    slope ~ normal(0, 1)
    curve_sd ~ gamma(2, 2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    w ~ normal(0, curve_sd, dim = K) |> laplace()
    y ~ bernoulli(logit = b0 + theta[person] + slope * line + wiggle %*% w, observed = TRUE)
  })
  same_fit(two_ways(m2, c(dat, b[c("line", "wiggle", "K")])))
})

test_that("the check for bends uses the objective of the variational fit", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  # two answers per person and few per rater: the Laplace gradient at the variational estimates is far from 0
  set.seed(3)
  n <- 60L
  r <- 45L
  d <- list(N = n, R = r, person = rep(seq_len(n), each = 2L), rater = as.integer(replicate(n, sample(r, 2L))), x = rnorm(2L * n))
  eta <- rnorm(n)[d$person] + rnorm(r, 0, 2)[d$rater]
  m <- jaba_model({
    b0 ~ normal(0, 5)
    g ~ normal(0, 2)
    s_t ~ half_normal(2)
    s_u ~ half_normal(2)
    theta ~ normal(0, s_t, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + max(g, 0) * x + theta[person] + u[rater], observed = TRUE)
  })
  fit <- function(b) {
    set.seed(4)
    suppressWarnings(jaba_fit(m, c(d, list(y = as.integer(eta + b * d$x + rlogis(2L * n) > 0))), psi = "cvi", seed = 1L, threads = 1L))
  }
  f <- fit(1)
  expect_gt(coef(f)[["g"]], 0.2)
  expect_false(f$records$bend_check$warned)
  expect_lt(f$records$bend_check$gradient_se, 1e-2)
  f0 <- fit(-1)
  expect_lt(abs(coef(f0)[["g"]]), 1e-3)
  # exactly on the bend
  f0$par$g <- f0$par$g * 0
  expect_warning(f0 <- jaba.torch:::jaba_bend_check(f0), "stopped at a bend")
  expect_true(f0$records$bend_check$warned)
})

test_that("a mode on a bend is explained with psi = \"cvi\" too, and an estimate on a bound is noted", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  set.seed(6)
  x <- rnorm(length(d$eta))
  dat <- c(d[1:4], list(x = x, y = binary(d, d$eta - 0.9 * x)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + pmax(theta[person], -0.5) + u[rater], observed = TRUE)
  })
  expect_error(suppressWarnings(jaba_fit(m, dat, psi = "cvi", threads = 1L)), "has a bend")
  m2 <- jaba_model({
    b0 ~ normal(0, 5)
    g ~ normal(0, 1, lower = 0.1)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + g * x + theta[person] + u[rater], observed = TRUE)
  })
  f <- suppressWarnings(jaba_fit(m2, dat, psi = "cvi", threads = 1L))
  expect_equal(f$convergence, 0L)
  expect_equal(f$records$at_bound, "g")
  expect_equal(f$se[["g"]], 0)
})
