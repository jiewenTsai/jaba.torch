# MAP 的邊界項與尺度的識別不隨模式的寫法改變（圖上的 SD，不是文字）
rasch_data <- function(N = 120L, J = 5L, sd = 0.6, seed = 11) {
  set.seed(seed)
  th <- rnorm(N, 0, sd)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  list(N = N, J = J, person = d$person, item = d$item,
    y = rbinom(nrow(d), 1, plogis(th[d$person] - seq(-1, 1, length.out = J)[d$item])))
}

test_that("centred, non-centred, variance, precision and log forms give the MAP of a hand-written objective", {
  skip_if_not_installed("lumos")
  d <- rasch_data()
  fit <- function(m) jaba_fit(m, d, threads = 1L, se = FALSE, checks = FALSE)
  one <- function(f) { v <- coef(f); v[!grepl("^b", names(v))][[1L]] }
  # 平坦先驗在三種尺度上是同一個函數值
  f1 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); s ~ half_flat(); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  f2 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); s ~ half_flat(); z ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = s * z[person] - b[item], observed = TRUE) }))
  f3 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); v ~ half_flat(); theta ~ normal(0, sqrt(v), dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  f4 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); tau ~ half_flat(); theta ~ normal(0, 1 / sqrt(tau), dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  f5 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); ls ~ flat(); sg <- exp(ls); theta ~ normal(0, sg, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  # 手寫的目標：細格點積分、b 的先驗、log(sigma)
  g <- seq(-8, 8, length.out = 401L)
  Y <- matrix(d$y, d$N)
  obj <- function(p) {
    s <- exp(p[1])
    eta <- outer(s * g, p[-1], `-`)
    l <- Y %*% t(plogis(eta, log.p = TRUE)) + (1 - Y) %*% t(plogis(-eta, log.p = TRUE))
    mx <- apply(l, 1, max)
    -sum(mx + log(exp(l - mx) %*% (dnorm(g) * (g[2] - g[1])))) + sum(p[-1]^2) / 8 - log(s)
  }
  o <- optim(rep(0, 1 + d$J), obj, method = "BFGS", control = list(reltol = 1e-13))
  s <- exp(o$par[1])
  expect_equal(one(f1), s, tolerance = 1e-3)
  expect_equal(one(f2), one(f1), tolerance = 1e-4)
  expect_equal(sqrt(one(f3)), one(f1), tolerance = 1e-4)
  expect_equal(1 / sqrt(one(f4)), one(f1), tolerance = 1e-4)
  expect_equal(exp(one(f5)), one(f1), tolerance = 1e-4)
  # 指數裡加常數只是平移
  f6 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); ls ~ flat(); theta ~ normal(0, exp(1 + ls), dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  expect_equal(exp(1 + one(f6)), one(f1), tolerance = 1e-4)
  # 同一個參數出現兩次
  f7 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); r ~ half_flat(); theta ~ normal(0, r * r, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  f8 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); ls ~ flat(); theta ~ normal(0, exp(ls / 2 + ls), dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  f9 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); r ~ half_flat(); theta ~ normal(0, r, dim = N) |> quadrature()
    y ~ bernoulli(logit = r * theta[person] - b[item], observed = TRUE) }))
  expect_equal(one(f7)^2, one(f1), tolerance = 1e-4)
  expect_equal(exp(1.5 * one(f8)), one(f1), tolerance = 1e-4)
  expect_equal(one(f9)^2, one(f1), tolerance = 1e-4)
  expect_identical(lapply(list(f1, f2, f3, f4, f5, f6), \(f) f$records$map$boundary_avoiding), list("s", "s", "v", "tau", "ls", "ls"))
  # half_normal(1) 的 sigma 和 exponential(0.5) 的變異數是同一個函數
  h1 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); s ~ half_normal(1); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  h3 <- fit(jaba_model({ b ~ normal(0, 2, dim = J); v ~ exponential(0.5); theta ~ normal(0, sqrt(v), dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) }))
  expect_equal(sqrt(one(h3)), one(h1), tolerance = 1e-4)
})

test_that("the boundary term is found on the graph: groups, columns, shapes given in the data, reasons for none", {
  terms <- function(m, kinds, data = NULL) jaba.torch:::jaba_boundary_terms(m, kinds, data)
  k <- c(s = "log", v = "log", v2 = "log", a = "log", b = "identity")
  vars <- function(x) vapply(x$add, \(t) t$var, "")
  power <- function(sd) terms(eval(bquote(jaba_model({ s ~ half_flat(); z ~ normal(0, .(sd), dim = N) |> quadrature(); y ~ normal(z, 1, observed = TRUE) }))), k)$add
  expect_equal(vapply(list(quote(s * s), quote(s * sqrt(s)), quote(s * s / s), quote(1 / (s * s))), \(e) power(e)[[1]]$power, 0), c(2, 1.5, 1, -2))
  expect_length(power(quote(s / s)), 0L)
  # 組別 SD 沿著 z 的下標；a[item] 是斜率，不是 SD
  x <- terms(jaba_model({ s ~ half_normal(1, dim = G); z ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(s[g[person]] * z[person], 1, observed = TRUE) }), k)
  expect_identical(vars(x), "s")
  x <- terms(jaba_model({ a ~ half_normal(1, dim = J); z ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(a[item] * z[person], 1, observed = TRUE) }), k)
  expect_length(x$add, 0L)
  # 不是每一次出現都乘 s：s 不是 z 的 SD
  x <- terms(jaba_model({ s ~ half_normal(1); z ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(s * z[person], 1, observed = TRUE); w ~ normal(z[person], 1, observed = TRUE) }), k)
  expect_length(x$add, 0L)
  x <- terms(jaba_model({ s ~ half_normal(1, dim = 2); z ~ normal(0, 1, dim = c(N, 2)) |> quadrature()
    y ~ normal(s[1] * z[person, 1] + s[2] * z[person, 2] * x, 1, observed = TRUE) }), k)
  expect_identical(lapply(x$add, `[[`, "el"), list(1, 2))
  m <- jaba_model({ s ~ gamma(al, 1); u ~ normal(0, s, dim = N) |> quadrature(); y ~ normal(u[person], 1, observed = TRUE) })
  expect_identical(vars(terms(m, k, list(al = 1))), "s")
  expect_match(terms(m, k, list(al = 2))$why, "already has density 0")
  x <- terms(jaba_model({ v ~ exponential(1); v2 ~ exponential(1); u ~ normal(0, sqrt(v + v2), dim = N) |> quadrature()
    y ~ normal(u[person], 1, observed = TRUE) }), k)
  expect_match(x$why, "sqrt(v + v2)", fixed = TRUE)
  # 指數裡的和：每個參數各有自己的項，常數與資料不算；乘上共變項的不是單一的 SD
  sd_terms <- function(e) jaba.torch:::jaba_monomial(e, c(l1 = "identity", l2 = "identity", s = "log"))
  x <- sd_terms(quote(s * exp(c0 - (l1 / 2 + 1) + 3 * l2)))
  expect_true(x$ok)
  expect_identical(vars(list(add = x$terms)), c("s", "l1", "l2"))
  expect_equal(vapply(x$terms, \(t) t$power, 0), c(1, -0.5, 3))
  expect_false(sd_terms(quote(exp(1 + x * l1)))$ok)
  expect_false(sd_terms(quote(exp(1 + s)))$ok)
  # 精確度的 gamma 先驗在無限大已經是 0
  x <- terms(jaba_model({ v ~ gamma(1, 1); u ~ normal(0, 1 / sqrt(v), dim = N) |> quadrature(); y ~ normal(u[person], 1, observed = TRUE) }), k)
  expect_length(x$add, 0L)
})

test_that("a free latent SD with free floating slopes stops, however it is written; identified models do not", {
  skip_if_not_installed("lumos")
  d <- rasch_data(N = 60L, J = 4L)
  d$x <- d$item - 2.5
  d$fx <- c(1, NA, NA, NA)
  fit <- function(m, ...) jaba_fit(m, d, threads = 1L, se = FALSE, checks = FALSE, maxit = 30L, ...)
  bad <- list(
    centred = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      theta ~ normal(0, s, dim = N) |> quadrature(); y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) }),
    difficulty = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      theta ~ normal(0, s, dim = N) |> quadrature(); y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE) }),
    noncentred = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      z ~ normal(0, 1, dim = N) |> quadrature(); y ~ bernoulli(logit = a[item] * (s * z[person]) - b[item], observed = TRUE) }),
    outside = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      z ~ normal(0, 1, dim = N) |> quadrature(); y ~ bernoulli(logit = s * (a[item] * z[person]) - b[item], observed = TRUE) }),
    named = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      z ~ normal(0, 1, dim = N) |> quadrature(); th <- s * z; y ~ bernoulli(logit = a[item] * th[person] - b[item], observed = TRUE) }),
    variance = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); v ~ exponential(1)
      theta ~ normal(0, sqrt(v), dim = N) |> quadrature(); y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) }),
    precision = jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); tau ~ gamma(2, 1)
      theta ~ normal(0, 1 / sqrt(tau), dim = N) |> quadrature(); y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) }),
    logslope = jaba_model({ la ~ normal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J); s ~ half_normal(1)
      theta ~ normal(0, s, dim = N) |> quadrature(); y ~ bernoulli(logit = exp(la[item]) * theta[person] - b[item], observed = TRUE) }))
  for (nm in names(bad)) {
    expect_error(fit(bad[[nm]]), "is not identified.*Fix the SD at 1.*slope_prior = \"model\"", info = nm)
    expect_s3_class(fit(bad[[nm]], slope_prior = "model"), "lumos_fit")
  }
  # fixed = 固定 SD 或一個斜率，尺度就定了
  expect_s3_class(fit(bad$centred, fixed = list(s = 1)), "lumos_fit")
  expect_s3_class(fit(bad$centred, fixed = list(a = c(1, NA, NA, NA))), "lumos_fit")
  # 測試上直接看判斷：固定的斜率、沒有斜率的觀察敘述、固定的 SD
  chk <- function(m) jaba.torch:::jaba_refuse_free_scale(m, c(a = "log", b = "identity", s = "log", s2 = "log", w = "log", g = "identity"), "a")
  expect_null(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J) |> fix(fx); s ~ half_normal(1); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(a[item] * theta[person], 1, observed = TRUE) })))
  expect_null(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J); s ~ half_normal(1); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(a[item] * theta[person], 1, observed = TRUE); y2 ~ normal(theta, 1, observed = TRUE) })))
  expect_null(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(a[item] * theta[person], 1, observed = TRUE) })))
  # 上層的潛在變項與有預測變項的平均數：一起縮放時仍不能識別；下層 SD 固定就能
  expect_error(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J); s ~ half_normal(1); s2 ~ half_normal(1); u ~ normal(0, s2, dim = G) |> laplace()
    theta ~ normal(u[g1], s, dim = N) |> quadrature(); y ~ normal(a[item] * theta[person], 1, observed = TRUE) })), "not identified")
  expect_error(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J); s ~ half_normal(1); g ~ normal(0, 1)
    theta ~ normal(g * x1, s, dim = N) |> quadrature(); y ~ normal(a[item] * theta[person], 1, observed = TRUE) })), "not identified")
  expect_null(chk(jaba_model({ a ~ lognormal(0, 0.5, dim = J); s2 ~ half_normal(1); u ~ normal(0, s2, dim = G) |> laplace()
    theta ~ normal(u[g1], 1, dim = N) |> quadrature(); y ~ normal(a[item] * theta[person], 1, observed = TRUE) })))
})
