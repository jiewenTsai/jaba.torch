# 溢位的 exp() 裡的折角、和 lumos 連結函數同名的自己的函數、grid(nodes = )、固定在 0 的參數、便宜的求積檢查
# 邊際概似用細的固定格點手算
r25_data <- function() {
  set.seed(1)
  N <- 30L
  J <- 6L
  d <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(rnorm(N)[d$person] - seq(-1, 1, length.out = J)[d$item]))
  d
}
# row(theta)：每一列的對數密度
r25_ll <- function(d, row, g = seq(-9, 9, length.out = 3001)) {
  l <- vapply(g, \(t) rowsum(row(t), d$person)[, 1L] + dnorm(t, log = TRUE), numeric(d$N))
  m <- apply(l, 1L, max)
  sum(m + log(rowSums(exp(l - m)))) + d$N * log(g[2L] - g[1L])
}
r25_model <- function(eta, points = 21) {
  eval(bquote(jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = .(points))
    y ~ bernoulli(logit = .(eta), observed = TRUE)
  })))
}
r25_fit <- function(...) suppressWarnings(jaba_fit(..., slope_prior = "model", threads = 1L))

test_that("a bend inside exp() is a bend, also where exp() overflows", {
  jump <- asNamespace("jaba.torch")$gen_has_jump
  env <- jaba.ir::ir_fun_env()
  u <- c("a", "b", "t", "w", "s", "k")
  bends <- expression(exp(b + w * max(t, 0)), exp(b + w * max(x - k, 0) + s * t), exp(b + w * abs(t)), exp(exp(max(t, 0))), exp(50 * max(t - b, 0)),
    exp(1000 * max(t, 0)), exp(-1000 * max(t, 0)), exp(max(t, 0)^2), exp(abs(t)) / (1 + exp(abs(t))), log(1 + exp(5 * t)) / 5 + max(t, 0), log(max(t, 0)),
    max(t, 0)^0.3, cosh(t) + abs(t), exp(t) * (t > 0) - (t > 0), ifelse(t > b, exp(t - b), 1 + t - b), ifelse(t > 30, t, log1p(exp(t))), sign(t) * t^2,
    gamma(max(t, 1)), (exp(a * t) - 1) / a + abs(b), (1 - cos(t)) / t^2 + max(t, 0), stukel(t, a, b) + max(t, 0), 1 / max(abs(t), 0.1))
  for (e in bends) expect_false(jump(e, u, env), info = deparse1(e))
  jumps <- expression(exp(b + w * (t > 0)), exp(5 * (t > 100)), ifelse(t > 0, exp(t), 0), ifelse(t > 5, t, log1p(exp(t))), ifelse(t > 1000, 1, 0),
    exp(max(t, 0) + (t > 3)), exp(100 * max(t, 0)) * (1 + (t > 1)), abs(t) / t, exp(abs(t) / t), ceiling(exp(t)), round(t * 10) / 10,
    ifelse(x > k, exp(w * (x - k)), 0), ifelse(t > b, 1, 0.99), sqrt(step(t) + 1))
  for (e in jumps) expect_true(jump(e, u, env), info = deparse1(e))

  set.seed(3)
  N <- 60L
  J <- 8L
  person <- rep(1:N, J)
  th <- rnorm(N)
  d <- list(person = person, N = N, x = runif(N * J, 0, 4))
  d$n <- rpois(N * J, exp(0.2 + 0.6 * pmax(d$x - 2, 0) + 0.3 * th[person]))
  d$z <- rnorm(N * J, 0.4 * th[person], exp(-0.5 + 0.3 * pmax(d$x - 2, 0)))
  d$m <- rpois(N * J, exp(0.1 + 0.5 * abs(th[person])))
  f <- r25_fit(jaba_model({
    b ~ normal(0, 2)
    w ~ normal(0, 1)
    k ~ normal(2, 0.5)
    s ~ lognormal(-1, 0.5)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    n ~ poisson(log = b + w * max(x - k, 0) + s * theta[person], observed = TRUE)
  }), d)
  v <- as.list(coef(f))
  expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) dpois(d$n, exp(v$b + v$w * pmax(d$x - v$k, 0) + v$s * t), log = TRUE)), tolerance = 1e-6)
  f <- r25_fit(jaba_model({
    l0 ~ normal(0, 1)
    l1 ~ normal(0, 1)
    k ~ normal(2, 0.5)
    s ~ lognormal(-1, 0.5)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    z ~ normal(s * theta[person], exp(l0 + l1 * max(x - k, 0)), observed = TRUE)
  }), d)
  v <- as.list(coef(f))
  expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) dnorm(d$z, v$s * t, exp(v$l0 + v$l1 * pmax(d$x - v$k, 0)), log = TRUE)), tolerance = 1e-6)
  f <- r25_fit(jaba_model({
    b ~ normal(0, 2)
    w ~ lognormal(0, 1)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 61)
    m ~ poisson(log = b + w * abs(theta[person]), observed = TRUE)
  }), d)
  v <- as.list(coef(f))
  expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) dpois(d$m, exp(v$b + v$w * abs(t)), log = TRUE)), tolerance = 1e-3)
})

test_that("a function of the user wins over the function of lumos with the same name", {
  d <- r25_data()
  mine <- list(tanh = \(x) x / 3, cloglog = \(x) x / 2 + 1, abs = \(x) x / 2, gamma = \(x) x / 2, step = \(x) x / 2,
    # 換不成式子；另一個函數裡的 tanh() 是 R 的
    cos = \(x) if (TRUE) x / 2 else 3, sin = \(x) tanh(x))
  old <- options(jaba.ir.custom_funs = mine)
  on.exit(options(old))
  for (n in names(mine)) {
    f <- r25_fit(r25_model(bquote(.(as.name(n))(theta[person]) - b[item])), d)
    b <- coef(f)[d$item]
    expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) plogis((2 * d$y - 1) * (mine[[n]](t) - b), log.p = TRUE)), tolerance = 1e-6, info = n)
  }
  # 沒有登記、寫在工作環境裡的也一樣
  options(jaba.ir.custom_funs = NULL)
  assign("tanh", \(x) x / 3, envir = globalenv())
  on.exit(rm("tanh", envir = globalenv()), add = TRUE)
  f <- r25_fit(r25_model(quote(tanh(theta[person]) - b[item])), d)
  b <- coef(f)[d$item]
  expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) plogis((2 * d$y - 1) * (t / 3 - b), log.p = TRUE)), tolerance = 1e-6)
  # 語言自己也會寫 exp()：分不出來，停下來
  options(jaba.ir.custom_funs = list(exp = \(x) x / 2))
  expect_error(jaba_fit(r25_model(quote(exp(theta[person]) - b[item])), d), "your function `exp\\(\\)` has the name of a function of the model language.*my_exp")
  expect_s3_class(r25_fit(r25_model(quote(theta[person] - b[item])), d), "lumos_fit")
})

test_that("grid(nodes = ) and wrong numbers of points stop with what to write", {
  d <- r25_data()
  g <- function(prior) {
    eval(bquote(jaba_fit(jaba_model({
      b ~ normal(0, 2, dim = J)
      theta ~ .(prior)
      y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
    }), d)))
  }
  expect_error(g(quote(normal(0, 1, dim = N) |> grid(nodes = 15))), "`theta \\|> grid\\(nodes = \\)`.*Write `\\|> quadrature\\(points = 15\\)`")
  expect_error(g(quote(normal(0, 1, dim = N) |> grid(nodes = 0))), "Write `\\|> quadrature\\(points = 21\\)`")
  expect_error(g(quote(normal(0, 1, dim = N) |> grid(nodes = seq(-4, 4, 0.5)))), "Write `\\|> quadrature\\(points = 17\\)`")
  for (p in list(0, -3, 2.5, NA, c(5, 7), "a")) {
    expect_error(g(bquote(quadrature(normal(0, 1, dim = N), points = .(p)))), "`theta \\|> quadrature.*must be one whole number of 1 or more", info = deparse1(p))
    expect_error(jaba_fit(r25_model(quote(theta[person] - b[item])), d, points = p), "`points` must be one whole number of 1 or more", info = deparse1(p))
  }
})

test_that("a guessing parameter or a slope fixed at 0 stops with what to write, and that works", {
  d <- r25_data()
  d$g0 <- c(0, NA, NA, 0, NA, NA)
  d$a0 <- c(0, NA, NA, NA, NA, NA)
  d$use <- as.numeric(is.na(d$g0))
  three <- function(prior, g = quote(g[item])) {
    eval(bquote(jaba_model({
      g ~ .(prior)
      b ~ normal(0, 2, dim = J)
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
      y ~ bernoulli(.(g) + (1 - .(g)) * plogis(theta[person] - b[item]), observed = TRUE)
    })))
  }
  p3 <- "fix\\(\\) sets `g\\[1\\]`, `g\\[4\\]` to 0.*uniform\\(0, 1\\).*`use\\[item\\] \\* g\\[item\\]`"
  expect_error(jaba_fit(three(quote(beta(5, 17, dim = J) |> fix(g0))), d), p3)
  expect_error(jaba_fit(three(quote(beta(5, 17, dim = J) |> fix(g0))), d, method = "mml"), p3)
  expect_error(jaba_fit(three(quote(beta(5, 17) |> fix(0)), quote(g)), d), "fix\\(\\) sets `g` to 0.*leave `g` out of the model")
  hand <- function(f, on) {
    p <- coef(f)
    g <- on * p[paste0("g[", 1:6, "]")][d$item]
    r25_ll(d, \(t) dbinom(d$y, 1, g + (1 - g) * plogis(t - p[paste0("b[", 1:6, "]")][d$item]), log = TRUE))
  }
  f <- r25_fit(three(quote(uniform(0, 1, dim = J) |> fix(g0))), d)
  expect_identical(unname(coef(f)[c("g[1]", "g[4]")]), c(0, 0))
  expect_equal(as.numeric(logLik(f)), hand(f, 1), tolerance = 1e-5)
  f <- r25_fit(three(quote(beta(5, 17, dim = J)), quote((use[item] * g[item]))), d)
  expect_equal(as.numeric(logLik(f)), hand(f, d$use[d$item]), tolerance = 1e-5)

  two <- function(prior) {
    eval(bquote(jaba_model({
      a ~ .(prior)
      d ~ normal(0, 2, dim = J)
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
      y ~ bernoulli(logit = a[item] * theta[person] + d[item], observed = TRUE)
    })))
  }
  expect_error(jaba_fit(two(quote(gamma(2, 2, dim = J) |> fix(a0))), d, slope_prior = "model"),
    "fix\\(\\) sets `a\\[1\\]` to 0.*log density of the prior.*normal\\(1, 0.5, lower = 0\\).*`use\\[item\\] \\* a\\[item\\]`")
  expect_error(jaba_fit(two(quote(half_normal(1, dim = J) |> fix(a0))), d), "fix\\(\\) sets `a\\[1\\]` to 0.*slope_prior = \"model\"")
  f <- r25_fit(two(quote(normal(1, 0.5, lower = 0, dim = J) |> fix(a0))), d)
  p <- coef(f)
  expect_identical(unname(p["a[1]"]), 0)
  expect_equal(as.numeric(logLik(f)), r25_ll(d, \(t) plogis((2 * d$y - 1) * (p[paste0("a[", 1:6, "]")][d$item] * t + p[paste0("d[", 1:6, "]")][d$item]), log.p = TRUE)),
    tolerance = 1e-5)
})

test_that("an ordinary fit is checked on the small grid, and a doubtful unit goes to the fine grid", {
  ns <- asNamespace("jaba.torch")
  d <- r25_data()
  full <- ns$dense_unit_1d
  calls <- 0L
  local_mocked_bindings(dense_unit_1d = function(...) {
    calls <<- calls + 1L
    full(...)
  }, .package = "jaba.torch")
  f <- jaba_fit(r25_model(quote(theta[person] - b[item])), d, slope_prior = "model", threads = 1L)
  expect_identical(calls, 0L)
  expect_true(f$records$dense_check$done)
  par <- lapply(f$par, \(t) t$detach())
  at <- function(f) {
    par <- lapply(f$par, \(t) t$detach())
    list(quick = ns$dense_quick(list(f$spec$module$lj), par, f$data, 30L, 1L), fine = full(list(f$spec$module$lj), par, f$data, 30L, want_grad = FALSE))
  }
  z <- at(f)
  expect_true(all(z$quick$ok))
  expect_equal(z$quick$value, z$fine$value, tolerance = 1e-10)
  # 兩個峰、很窄的兩個峰、折角、很陡的曲線：小格點不放行
  for (e in list(quote(2 * theta[person]^2 - b[item]), quote(9 * theta[person]^2 - 9 - b[item]), quote(abs(theta[person]) - b[item]), quote(3 * plogis(40 * (theta[person] - 0.6)) - b[item]))) {
    calls <- 0L
    f <- r25_fit(r25_model(e), d)
    expect_gt(calls, 0L)
    z <- at(f)
    ok <- z$quick$ok
    expect_false(all(ok), info = deparse1(e))
    expect_equal(z$quick$value[ok], z$fine$value[ok], tolerance = 1e-5, info = deparse1(e))
    expect_true(all(z$fine$peaks[ok] == 1L), info = deparse1(e))
  }
})
