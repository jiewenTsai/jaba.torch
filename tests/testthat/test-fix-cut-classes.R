# fix() 的變數被自動積掉（規則的手算在 test-fixed-elements.R）、cut() 進了聯合擬合、各類起始值相同、markov() 的訊息。數值和手算的積分比

fx_data <- function() {
  set.seed(2)
  J <- 12L
  N <- 40L
  item <- rep(seq_len(J), each = N)
  lam <- c(rnorm(4, 0, 1.5), rep(0, 8))
  list(J = J, N = N, item = item, y = rnorm(J * N, lam[item], 1), fx = c(rep(NA, 4), rep(3, 8)), all3 = rep(3, J), tm = rep(NA_character_, J))
}
fx_model <- function(prior) eval(bquote(jaba_model({
  sg ~ gamma(20, 10)
  lam ~ .(prior)
  y ~ normal(lam[item], 1, observed = TRUE)
})))

test_that("fix() on a variable that is integrated out equals the model with the values written in", {
  skip_if_no_torch()
  d <- fx_data()
  d$known <- ifelse(is.na(d$fx), 0, d$fx)
  d$free <- as.numeric(is.na(d$fx))
  est <- function(m, d, ...) coef(suppressWarnings(suppressMessages(jaba_fit(m, d, boundary = FALSE, ...))))
  # 算資料：固定值放進 data，observed = TRUE。不算：觀測式寫 known + free * lam
  counted <- est(fx_model(quote(normal(0, sg, observed = TRUE))), c(d, list(lam = d$fx)))[["sg"]]
  not <- est(jaba_model({
    sg ~ gamma(20, 10)
    lam ~ normal(0, sg, dim = J)
    y ~ normal(known[item] + free[item] * lam[item], 1, observed = TRUE)
  }), d)[["sg"]]
  yb <- tapply(d$y, d$item, mean)
  mode_of <- function(n8) {
    optimize(\(s) dgamma(s, 20, 10, log = TRUE) + sum(dnorm(yb[1:4], 0, sqrt(s^2 + 1 / d$N), log = TRUE)) + n8 * dnorm(3, 0, s, log = TRUE),
      c(0.05, 6), maximum = TRUE, tol = 1e-9)$maximum
  }
  expect_equal(c(counted, not), c(mode_of(8), mode_of(0)), tolerance = 1e-5)
  expect_equal(est(fx_model(quote(normal(0, sg, dim = J) |> fix(fx))), d)[["sg"]], not, tolerance = 1e-5)
  expect_equal(est(fx_model(quote(normal(0, sg, dim = J) |> fix(fx, as_data = TRUE))), d)[["sg"]], counted, tolerance = 1e-5)
  for (e in expression(normal(0, sg, dim = J) |> fix(fx) |> tie(tm), normal(0, sg, dim = J) |> tie(tm) |> fix(fx))) {
    expect_equal(est(fx_model(e), d)[["sg"]], not, tolerance = 1e-5)
  }
  # fixed = 不能用在積掉的變數
  expect_error(jaba_fit(fx_model(quote(normal(0, sg, dim = J))), d, fixed = list(lam = d$fx)), "not outer parameters")
  # 另一個變數有標記；未知數在決定性變數裡；超參數自己也全部固定
  f <- est(jaba_model({
    s ~ half_normal(1); sg ~ half_normal(1); lam ~ normal(0, sg, dim = J) |> fix(fx); u ~ normal(0, 1, dim = J) |> laplace()
    y ~ normal(lam[item] + u[item], s, observed = TRUE)
  }), d)
  g <- est(jaba_model({
    s ~ half_normal(1); sg ~ half_normal(1); lam ~ normal(0, sg, dim = J) |> quadrature(); u ~ normal(0, 1, dim = J) |> laplace()
    y ~ normal(known[item] + free[item] * lam[item] + u[item], s, observed = TRUE)
  }), d)
  expect_equal(f[c("s", "sg")], g[c("s", "sg")], tolerance = 1e-4)
  for (as in c(FALSE, TRUE)) {
    f <- est(eval(bquote(jaba_model({
      a ~ normal(0, 1); m <- 2 * a; lam ~ normal(m, 1, dim = J) |> fix(fx, as_data = .(as)); y ~ normal(lam[item], 1, observed = TRUE)
    }))), d)
    o <- optimize(\(a) dnorm(a, 0, 1, log = TRUE) + sum(dnorm(yb[1:4], 2 * a, sqrt(1 + 1 / d$N), log = TRUE)) + as * 8 * dnorm(3, 2 * a, 1, log = TRUE), c(-5, 5), maximum = TRUE, tol = 1e-9)
    expect_equal(f[["a"]], o$maximum, tolerance = 1e-5)
  }
  f <- est(jaba_model({
    s ~ half_normal(1); sg ~ gamma(20, 10) |> fix(1); lam ~ normal(0, sg, dim = J) |> fix(fx); y ~ normal(lam[item], s, observed = TRUE)
  }), d)
  g <- est(jaba_model({
    s ~ half_normal(1); lam ~ normal(0, 1, dim = J) |> quadrature(); y ~ normal(known[item] + free[item] * lam[item], s, observed = TRUE)
  }), d)
  expect_equal(f, c(g["s"], sg = 1), tolerance = 1e-5)
})

test_that("fix() on a class, or on a positive variable that is integrated out, stops with a form that runs", {
  skip_if_no_torch()
  z <- list(n = 6L, y = c(-1, 0, 1, 2, 3, 4), zc = c(1, 1, NA, 2, 2, 2), za = c(1, 1, 1, 2, 2, 2), id = 1:6)
  m <- function(p, m = quote(normal(0, 2, dim = 2))) eval(bquote(jaba_model({
    m ~ .(m); w ~ dirichlet(c(2, 2)); z ~ .(p); y ~ normal(m[z[id]], 1, observed = TRUE)
  })))
  for (e in expression(fix(categorical(w, dim = n), zc), fix(categorical(w, dim = n), zc, as_data = TRUE))) {
    expect_error(jaba_fit(m(e), z), "`z` is a class.*NA for the unknown ones.*enumerate\\(\\)")
  }
  expect_error(jaba_fit(m(quote(categorical(w, dim = n) |> fix(za))), z), "All of its values are known.*without enumerate")
  f <- jaba_fit(m(quote(categorical(w, observed = TRUE))), c(z, list(z = z$za)))
  expect_equal(unname(coef(f)[1:2]), c(0, 9) / 3.25, tolerance = 1e-6)
  # 已知的類別放進 data
  set.seed(4)
  n <- 120L
  cl <- sample(1:2, n, TRUE)
  y <- rnorm(n, c(0, 1)[cl])
  f <- jaba_fit(m(quote(categorical(w, observed = TRUE) |> enumerate())), list(n = n, y = y, z = replace(cl, 41:n, NA), id = 1:n))
  cf <- unname(coef(f))
  expect_equal(as.numeric(logLik(f)), sum(log(cf[3:4][cl[1:40]]) + dnorm(y[1:40], cf[cl[1:40]], 1, log = TRUE)) +
    sum(log(cf[3] * dnorm(y[41:n], cf[1]) + cf[4] * dnorm(y[41:n], cf[2]))), tolerance = 1e-8)
  # 不算資料：已知類別的觀測自成一個變數，類別機率只由其他人估計
  f <- jaba_fit(jaba_model({
    m ~ normal(0, 2, dim = 2); w ~ dirichlet(c(2, 2)); z ~ categorical(w, dim = n2) |> enumerate()
    yk ~ normal(m[ck], 1, observed = TRUE); y ~ normal(m[z[id]], 1, observed = TRUE)
  }), list(n2 = n - 40L, yk = y[1:40], ck = cl[1:40], y = y[41:n], id = 1:(n - 40L)))
  cf <- unname(coef(f))
  o <- optim(numeric(3), \(q) {
    w <- plogis(q[3])
    -sum(dnorm(y[1:40], q[cl[1:40]], 1, log = TRUE)) - sum(log(w * dnorm(y[41:n], q[1]) + (1 - w) * dnorm(y[41:n], q[2]))) -
      sum(dnorm(q[1:2], 0, 2, log = TRUE)) - log(w * (1 - w))
  }, method = "BFGS", control = list(reltol = 1e-13))
  expect_equal(cf, c(o$par[1:2], plogis(o$par[3]), 1 - plogis(o$par[3])), tolerance = 1e-3)
  # 正值的變數：換成 exp(z)，z 固定在 log 值
  J <- 12L
  n <- 40L
  set.seed(2)
  d <- list(J = J, item = rep(1:J, each = n), fx = c(rep(NA, 4), rep(3, 8)))
  d$y <- rnorm(J * n, c(1, 2, 1.5, 0.6, rep(3, 8))[d$item], 1)
  expect_error(suppressMessages(jaba_fit(jaba_model({ sg ~ gamma(20, 10); lam ~ lognormal(0, sg, dim = J) |> fix(fx); y ~ normal(lam[item], 1, observed = TRUE) }), d)),
    "`lam` is positive or a probability.*exp\\(z\\)")
  yb <- tapply(d$y, d$item, mean)
  for (as in c(FALSE, TRUE)) {
    top <- optimize(\(s) dgamma(s, 20, 10, log = TRUE) + as * 8 * dnorm(log(3), 0, s, log = TRUE) +
      sum(vapply(1:4, \(j) log(integrate(\(z) dnorm(yb[j], exp(z), 1 / sqrt(n)) * dnorm(z, 0, s), -8, 3, subdivisions = 2000L, rel.tol = 1e-10)$value), 1)),
      c(0.05, 6), maximum = TRUE, tol = 1e-9)$maximum
    f <- suppressMessages(jaba_fit(eval(bquote(jaba_model({
      sg ~ gamma(20, 10); z ~ normal(0, sg, dim = J) |> fix(log(fx), as_data = .(as)); y ~ normal(exp(z[item]), 1, observed = TRUE)
    }))), d, boundary = FALSE))
    expect_equal(coef(f)[["sg"]], top, tolerance = 1e-3)
  }
})

test_that("fix() and tie() under a prior with known numbers still equal the calculation by hand", {
  skip_if_no_torch()
  d <- fx_data()
  yb <- tapply(d$y, d$item, mean)
  hand <- replace(yb * d$N / (d$N + 1 / 4), 5:12, 3)
  two <- function(p) eval(bquote(jaba_model({ lam ~ .(p); y ~ normal(lam[item], 1, observed = TRUE) })))
  f <- jaba_fit(two(quote(normal(0, 2, dim = J) |> fix(fx))), d)
  expect_equal(unname(coef(f)), unname(as.vector(hand)), tolerance = 1e-6)
  d$tm <- c("a", "a", rep(NA, 10))
  f <- jaba_fit(two(quote(normal(0, 2, dim = J) |> fix(fx) |> tie(tm))), d)
  lam <- as.numeric(f$spec$module$transform$to_natural(f$par)$lam %||% coef(f)[grep("^lam\\[", names(coef(f)))])
  expect_equal(lam, unname(as.vector(replace(hand, 1:2, mean(yb[1:2]) * 80 / (80 + 1 / 4)))), tolerance = 1e-6)
})

cut_data <- function() {
  set.seed(5)
  N <- 150L
  J <- 5L
  x <- rnorm(N)
  th <- 0.5 * x + rnorm(N)
  list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = x, y = rbinom(N * J, 1, plogis(th - rep(seq(-1, 1, length.out = J), each = N))),
    fb = c(-1, rep(NA, J - 1L)), fa = rep(0, J))
}
cut_model <- function(prior) eval(bquote(jaba_model({
  b ~ .(prior)
  g ~ normal(0, 2)
  th ~ normal(g * x, 1, dim = N) |> quadrature(points = 31)
  y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
})))

test_that("a joint fit of a model with cut() stops and names jaba_cut()", {
  skip_if_no_torch()
  d <- cut_data()
  m <- cut_model(quote(normal(0, 2, dim = J) |> cut()))
  p <- "jaba_fit: the model has cut\\(\\) on `b`.*jaba_cut\\(model, data\\)"
  for (me in c("map", "mml", "laplace", "elbo", "iwvi")) expect_error(jaba_fit(m, d, method = me), p, info = me)
  expect_error(fit(m, d), p)
  expect_error(jaba_draws(m, d), p)
  expect_error(jaba_fit(cut_model(quote(normal(0, 2, dim = J) |> cut() |> fix(fb))), d), p)
  ck <- jaba_check(m, d)
  expect_output(print(ck), "jaba_cut\\(model, data\\)")
  expect_error(fit(ck), p)
  expect_error(jaba_draws(ck), p)
  # R 自己的 cut() 在 data 或別的式子裡不算
  expect_length(jaba_cut_vars(jaba_model({ b ~ normal(0, cut); y ~ normal(b, 1) })), 0L)
  expect_error(jaba_cut(cut_model(quote(normal(0, 2, dim = J) |> fix(fa) |> cut())), d), "all values of `b` are fixed.*nothing to estimate")
})

test_that("jaba_cut() with fix() equals two stages by hand", {
  skip_if_no_torch()
  d <- cut_data()
  f <- jaba_cut(cut_model(quote(normal(0, 2, dim = J) |> fix(fb) |> cut())), d)
  Y <- matrix(d$y, d$N)
  g <- seq(-9, 9, length.out = 401)
  ll <- function(b, mu, s) {
    L <- vapply(g, \(t) colSums(dbinom(t(Y), 1, plogis(t - b), log = TRUE)), numeric(d$N))
    sum(log(rowSums(exp(L) * vapply(g, \(t) dnorm(t, mu, s) + numeric(d$N), numeric(d$N))) * (g[2] - g[1])))
  }
  # 固定的難度定住原點：第一步的平均數也自由
  o <- optim(numeric(d$J + 1L), \(u) -ll(c(-1, u[-(1:2)]), u[2], exp(u[1])), method = "BFGS", control = list(reltol = 1e-12))
  b <- c(-1, o$par[-(1:2)])
  expect_equal(as.vector(f$cut_values$b), b, tolerance = 1e-3)
  expect_equal(unname(coef(f$stage2)[["g"]]), optimize(\(k) -ll(b, k * d$x, 1), c(-2, 3), tol = 1e-8)$minimum, tolerance = 2e-3)
})

test_that("jaba_cut() with an unknown parameter in the prior of the cut parameter equals two stages by hand", {
  skip_if_no_torch()
  d <- cut_data()
  m <- function(p) eval(bquote(jaba_model({
    sb ~ half_normal(1); b ~ .(p); g ~ normal(0, 2); th ~ normal(g * x, 1, dim = N) |> quadrature(points = 31)
    y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  })))
  f <- jaba_cut(m(quote(normal(0, sb, dim = J) |> laplace() |> cut())), d)
  Y <- matrix(d$y, d$N)
  g <- seq(-9, 9, length.out = 61)
  lik <- function(b) exp(vapply(g, \(t) colSums(dbinom(t(Y), 1, plogis(t - b), log = TRUE)), numeric(d$N)))
  wt <- g[2] - g[1]
  # 第一步：b 用 Laplace 積掉，sb 與能力的 SD 是最大概似
  inner <- function(b, q) -sum(log(lik(b) %*% (dnorm(g, 0, exp(q[2])) * wt))) - sum(dnorm(b, 0, exp(q[1]), log = TRUE))
  at <- function(q) optim(numeric(d$J), inner, q = q, method = "BFGS", control = list(reltol = 1e-13))
  o <- optim(c(-0.3, 0.2), \(q) {
    r <- at(q)
    r$value + 0.5 * determinant(optimHess(r$par, inner, q = q))$modulus - d$J / 2 * log(2 * pi)
  }, control = list(reltol = 1e-8))
  b <- at(o$par)$par
  expect_equal(as.vector(f$cut_values$b), b, tolerance = 2e-3)
  two <- optim(c(0, 0.5), \(u) -sum(log(rowSums(lik(b) * vapply(g, \(t) dnorm(t, u[1] + u[2] * d$x, 1), numeric(d$N)) * wt))), method = "BFGS",
    control = list(reltol = 1e-12))
  expect_equal(unname(coef(f$stage2)[["g"]]), two$par[2], tolerance = 2e-3)
  expect_true(all(f$se > sqrt(diag(f$vcov_naive))))
  # 沒有標記時自動分層，結果相同
  a <- m(quote(normal(0, sb, dim = J) |> cut()))
  a$expr[[5]] <- quote(th ~ normal(g * x, 1, dim = N))
  expect_equal(as.vector(jaba_cut(a, d)$cut_values$b), b, tolerance = 3e-3)
  # 訊息裡只用使用者的名字
  d$ft <- replace(rep(NA_real_, d$N), 1:5, 1)
  e <- testthat::capture_messages(jaba_cut(jaba_model({
    b ~ normal(0, 2, dim = J) |> cut(); g ~ normal(0, 2); th ~ normal(g * x, 1, dim = N) |> fix(ft); y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  }), d))
  expect_match(e[1], "the SD of `th` that jaba_cut() estimates", fixed = TRUE)
  expect_no_match(e, "cut_sd_|cut_loc_|cond_gibbs")
})

lca_data <- function() {
  set.seed(3)
  N <- 200L
  J <- 6L
  cl <- sample(1:2, N, replace = TRUE, prob = c(0.4, 0.6))
  P <- rbind(c(0.8, 0.8, 0.8, 0.2, 0.2, 0.2), c(0.2, 0.2, 0.2, 0.8, 0.8, 0.8))
  Y <- matrix(rbinom(N * J, 1L, P[cl, ]), N, J)
  list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N), y = as.vector(Y))
}
lca_model <- function() jaba_model({
  w ~ dirichlet(c(2, 2))
  b ~ normal(0, 2, dim = c(J, 2))
  z ~ categorical(w, dim = N) |> enumerate()
  y ~ bernoulli(logit = b[item, z[person]], observed = TRUE)
})

test_that("latent classes without starting values: the classes separate and equal the mixture by hand", {
  skip_if_no_torch()
  d <- lca_data()
  Y <- matrix(d$y, d$N)
  ll <- function(w, b) sum(log(exp(vapply(1:2, \(k) log(w[k]) + colSums(dbinom(t(Y), 1, plogis(b[, k]), log = TRUE)), numeric(d$N))) %*% c(1, 1)))
  set.seed(7)
  before <- .Random.seed
  expect_message(f <- jaba_fit(lca_model(), d), "classes 1, 2 of `z` are the same.*10 of the 10 starts")
  expect_identical(.Random.seed, before)
  expect_equal(f$convergence, 0L)
  expect_true(all(f$se > 0))
  cf <- unname(coef(f))
  expect_equal(as.numeric(logLik(f)), ll(cf[1:2], matrix(cf[-(1:2)], d$J)), tolerance = 1e-8)
  o <- optim(c(0, rep(c(1, -1), each = d$J)), \(u) {
    w <- plogis(u[1])
    -ll(c(w, 1 - w), matrix(u[-1], d$J)) - log(w * (1 - w)) - sum(dnorm(u[-1], 0, 2, log = TRUE))
  }, method = "BFGS", control = list(reltol = 1e-13, maxit = 500))
  a <- matrix(o$par[-1], d$J)
  own <- matrix(cf[-(1:2)], d$J)
  # 類別的號碼沒有順序：兩邊都把第一題較高的放前面
  own <- own[, order(-own[1, ])]
  a <- a[, order(-a[1, ])]
  expect_equal(own, a, tolerance = 1e-3)
  # 同一個種子：相同的結果
  expect_identical(coef(suppressMessages(jaba_fit(lca_model(), d))), coef(f))
  # 編譯過的模組與 method = "mml" 也一樣
  g <- suppressMessages(fit(jaba_check(lca_model(), d)))
  expect_gt(as.numeric(logLik(g)), as.numeric(logLik(f)) - 1e-6)
  # jaba_draws(fit) 的類別號碼和 fit 相同
  dr <- suppressMessages(jaba_draws(f, n_samples = 60, n_warmup = 60, seed = 1))
  s <- summary(dr)
  expect_gt(cor(s$mean[match(names(coef(f)), s$par)], coef(f)), 0.95)
})

test_that("starting values that tell the classes apart are not changed; equal ones give convergence = 1", {
  skip_if_no_torch()
  d <- lca_data()
  b0 <- cbind(rep(1, d$J), rep(-1, d$J))
  expect_no_message(f <- jaba_fit(lca_model(), d, inits = list(b = b0)))
  expect_null(f$records$class_starts)
  expect_equal(f$convergence, 0L)
  best <- f$value
  expect_warning(expect_warning(f <- jaba_fit(lca_model(), d, inits = list(b = 0 * b0)), "classes 1, 2 of `z` have the same estimates, and this is not the maximum"),
    "not positive definite")
  expect_equal(f$convergence, 1L)
  # 訊息裡說的兩種做法都得到最大值
  expect_no_warning(g <- jaba_fit(lca_model(), d, inits = f$records$class_starts$inits))
  expect_equal(c(g$value, g$convergence), c(best, 0), tolerance = 1e-6)
  expect_equal(suppressMessages(jaba_fit(lca_model(), d))$value, best, tolerance = 1e-6)
  # 起始值不同的已知比例：本來就分得開
  m <- lca_model()
  m$expr[[2]] <- NULL
  m$expr[[3]] <- quote(z ~ categorical(c(0.3, 0.7), dim = N) |> enumerate())
  expect_no_message(f <- jaba_fit(m, d))
  expect_equal(f$convergence, 0L)
  # 空的類別是正確答案時（沒有零膨脹）不動收斂
  set.seed(1)
  f <- suppressWarnings(jaba_fit(jaba_model({
    p ~ beta(1, 1); lam ~ half_normal(10); z ~ bernoulli(p, dim = n) |> enumerate(); y ~ poisson(ifelse(z == 1, 0.0001, lam), observed = TRUE)
  }), list(n = 100L, y = rpois(100, 6) + 1), method = "mml"))
  expect_equal(f$convergence, 0L)
  # Q 矩陣分不出的組型：模式本來就相同，不是起始點的問題
  A <- as.matrix(expand.grid(0:1, 0:1))
  eta <- A[, c(1, 1, 1, 1)]
  set.seed(2)
  y <- matrix(rbinom(800, 1, ifelse(eta[sample(4, 200, TRUE), ] == 1, 0.85, 0.2)), 200)
  f <- suppressWarnings(jaba_fit(jaba_model({
    g ~ beta(1, 3, dim = 4); s ~ beta(1, 3, dim = 4); w ~ dirichlet(rep(2, 4)); z ~ categorical(w, dim = n) |> enumerate()
    y ~ bernoulli(g[item] + (1 - s[item] - g[item]) * eta[z[id], item], observed = TRUE)
  }), list(n = 200L, eta = eta, y = as.vector(y), id = rep(1:200, 4), item = rep(1:4, each = 200))))
  expect_equal(f$convergence, 0L)
  expect_null(f$records$same_classes)
})

# 常態混合分配的 MAP 目標，手算
mix_model <- function(p) eval(bquote(jaba_model({
  w ~ dirichlet(c(2, 2, 2)); mu ~ .(p); s ~ half_normal(2); z ~ categorical(w, dim = n) |> enumerate(); y ~ normal(mu[z[id]], s, observed = TRUE)
})))
mix_obj <- function(y) function(u) {
  w <- exp(c(u[1:2], 0)) / sum(exp(c(u[1:2], 0)))
  s <- exp(u[6])
  -sum(log(drop(vapply(1:3, \(k) dnorm(y, u[2 + k], s), numeric(length(y))) %*% w))) - log(120) - sum(log(w)) -
    sum(dnorm(u[3:5], 0, 5, log = TRUE)) - dnorm(s, 0, 2, log = TRUE) - log(2)
}
mix_best <- function(y, starts) min(apply(starts, 1L, \(m) optim(c(0, 0, m, 0), mix_obj(y), method = "BFGS", control = list(maxit = 500, reltol = 1e-13))$value))

test_that("equal classes at the maximum are not a failure: convergence stays 0", {
  skip_if_no_torch()
  m <- jaba_model({
    w ~ dirichlet(c(2, 2, 2)); b ~ normal(0, 0.5, dim = c(4, 3)); z ~ categorical(w, dim = N) |> enumerate()
    y ~ bernoulli(logit = b[item, z[person]], observed = TRUE)
  })
  b0 <- cbind(rep(1, 4), rep(0, 4), rep(-1, 4))
  for (sd in 2:3) {
    set.seed(sd)
    Y <- matrix(rbinom(600, 1, 0.75), 150)
    d <- list(N = 150L, person = rep(1:150, 4), item = rep(1:4, each = 150), y = as.vector(Y))
    expect_no_warning(expect_message(f <- jaba_fit(m, d, inits = list(b = b0)), "classes 2, 3 of `z` have the same estimates.*found nothing better"))
    expect_equal(f$convergence, 0L)
    expect_true(all(f$se > 0))
    expect_equal(f$records$same_classes, 2:3)
    hand <- function(u) {
      w <- exp(c(u[1:2], 0)) / sum(exp(c(u[1:2], 0)))
      b <- matrix(u[-(1:2)], 4)
      -sum(log(drop(vapply(1:3, \(k) exp(colSums(dbinom(t(Y), 1, plogis(b[, k]), log = TRUE))), numeric(150)) %*% w))) - log(120) - sum(log(w)) -
        sum(dnorm(b, 0, 0.5, log = TRUE))
    }
    set.seed(1)
    best <- min(replicate(4, optim(rnorm(14, 0, 0.7), hand, method = "BFGS", control = list(maxit = 400, reltol = 1e-12))$value))
    expect_equal(f$value, best, tolerance = 1e-6)
    g <- suppressMessages(jaba_fit(m, d))
    expect_equal(c(g$value, g$convergence), c(best, 0), tolerance = 1e-6)
  }
  # 沒有標準誤時也一樣
  expect_message(f <- jaba_fit(m, d, inits = list(b = b0), se = FALSE), "found nothing better")
  expect_equal(f$convergence, 0L)
})

test_that("classes that are almost equal are found too, with ordered() and with `inits`", {
  skip_if_no_torch()
  set.seed(19)
  y <- rnorm(150, c(-4, -1, 1.5)[rep(1:3, 50)], 0.7)
  d <- list(n = 150L, id = 1:150, y = y)
  best <- mix_best(y, rbind(c(-4, -1, 1.5), c(-1, 1, 2), c(-4, 0, 1)))
  expect_message(f <- jaba_fit(mix_model(quote(normal(0, 5, dim = 3) |> ordered())), d, boundary = FALSE), "classes 1, 2 of `z` are the same")
  expect_equal(c(f$value, f$convergence), c(best, 0), tolerance = 1e-6)
  expect_true(all(diff(coef(f)[4:6]) > 1))
  # 局部最大值（訊息矩陣正定）上兩類相同，起始值是使用者給的：結果不換，convergence = 1，並給出更好的起始值
  m <- mix_model(quote(normal(0, 5, dim = 3)))
  for (sd in c(5, 9)) {
    set.seed(sd)
    y <- rnorm(200, c(-2, 2)[rep(1:2, 100)], 1)
    d <- list(n = 200L, id = 1:200, y = y)
    best <- mix_best(y, rbind(c(-2, 1.5, 2.5), c(-3, -1.5, 2), c(-2, 0, 2), c(-2, 2, 4), c(-4, -2, 2)))
    expect_warning(f <- jaba_fit(m, d, inits = list(mu = c(-2, 0.5, 2)), boundary = FALSE), "classes 2, 3 of `z` have the same estimates, and this is not the maximum")
    expect_equal(f$convergence, 1L)
    expect_gt(f$value, best + 0.1)
    expect_no_warning(g <- jaba_fit(m, d, inits = f$records$class_starts$inits, boundary = FALSE))
    expect_equal(c(g$value, g$convergence), c(best, 0), tolerance = 1e-6)
  }
})

test_that("`inits` for a parameter that all classes share does not count as starting values of the classes", {
  skip_if_no_torch()
  set.seed(8)
  n <- 200L
  y <- rnorm(n, c(-2, 2)[rep(1:2, c(80, 120))])
  m <- jaba_model({
    m1 ~ normal(0, 5); m2 ~ normal(0, 5); s ~ half_normal(3); w ~ beta(2, 2); g ~ bernoulli(w, dim = n) |> enumerate()
    y ~ normal(ifelse(g == 1, m2, m1), s, observed = TRUE)
  })
  a <- suppressMessages(jaba_fit(m, list(n = n, y = y)))
  expect_no_warning(f <- suppressMessages(jaba_fit(m, list(n = n, y = y), inits = list(s = 1))))
  expect_equal(c(f$value, f$convergence), c(a$value, 0), tolerance = 1e-6)
  expect_warning(expect_warning(f <- suppressMessages(jaba_fit(m, list(n = n, y = y), inits = list(m1 = 1, m2 = 1))), "leave `m1`, `m2` out"),
    "not positive definite")
  expect_equal(f$convergence, 1L)
})

test_that("classes the data cannot tell apart give convergence = 1", {
  skip_if_no_torch()
  # 一題二元、兩類，沒有先驗：概似只決定一個比例
  set.seed(1)
  d <- list(n = 100L, id = 1:100, y = rbinom(100, 1, 0.6))
  m <- jaba_model({
    w ~ beta(1, 1); p ~ beta(1, 1, dim = 2); g ~ bernoulli(w, dim = n) |> enumerate(); y ~ bernoulli(p[g[id] + 1], observed = TRUE)
  })
  expect_warning(expect_warning(f <- jaba_fit(m, d, method = "mml"), "do not tell these classes apart, and convergence is set to 1.*Use fewer classes"), "not positive definite")
  expect_equal(f$convergence, 1L)
})

test_that("class models of other kinds separate too: ifelse(), categorical answers, a trait, jaba_cut()", {
  skip_if_no_torch()
  set.seed(8)
  n <- 200L
  cl <- rep(1:2, c(80, 120))
  y <- rnorm(n, c(-2, 2)[cl])
  f <- suppressMessages(jaba_fit(jaba_model({
    m1 ~ normal(0, 5); m2 ~ normal(0, 5); s ~ half_normal(3); w ~ beta(2, 2); g ~ bernoulli(w, dim = n) |> enumerate()
    y ~ normal(ifelse(g == 1, m2, m1), s, observed = TRUE)
  }), list(n = n, y = y)))
  cf <- coef(f)
  expect_gt(abs(cf[["m1"]] - cf[["m2"]]), 3)
  expect_equal(as.numeric(logLik(f)), sum(log((1 - cf[["w"]]) * dnorm(y, cf[["m1"]], cf[["s"]]) + cf[["w"]] * dnorm(y, cf[["m2"]], cf[["s"]]))), tolerance = 1e-8)
  # 有順序的平均數：多數的起點找得到同一個解，和沒有順序的相同
  mo <- function(p) eval(bquote(jaba_model({
    mu ~ .(p); s ~ half_normal(3); w ~ dirichlet(c(1, 1)); z ~ categorical(w, dim = n) |> enumerate(); y ~ normal(mu[z[id]], s, observed = TRUE)
  })))
  dn <- list(n = n, id = 1:n, y = y + 50)
  fo <- suppressMessages(jaba_fit(mo(quote(normal(50, 20, dim = 2) |> ordered())), dn))
  fu <- suppressMessages(jaba_fit(mo(quote(normal(50, 20, dim = 2))), dn))
  expect_equal(fo$value, fu$value, tolerance = 1e-6)
  if (!is.null(st <- fo$records$class_starts)) expect_gte(sum(st$objective < min(st$objective) + 0.01), 5L)
  id <- rep(1:n, 5)
  it <- rep(1:5, each = n)
  yc <- vapply(seq_along(id), \(r) sample(3L, 1L, prob = list(c(0.7, 0.2, 0.1), c(0.1, 0.2, 0.7))[[cl[id[r]]]]), 1L)
  f <- suppressMessages(jaba_fit(jaba_model({
    w ~ dirichlet(c(1, 1)); P ~ dirichlet(c(1, 1, 1), dim = c(5, 2)); z ~ categorical(w, dim = n) |> enumerate()
    y ~ categorical(P[item, z[id], ], observed = TRUE)
  }), list(n = n, y = yc, id = id, item = it)))
  P <- coef(f)
  expect_true(all(abs(P[sprintf("P[%d,1,1]", 1:5)] - P[sprintf("P[%d,2,1]", 1:5)]) > 0.3))
  # 每人一個能力的混合 Rasch：和給起始值的結果相同
  bb <- cbind(c(-1.5, -1, -0.5, 0.5, 1, 1.5), c(1.5, 1, 0.5, -0.5, -1, -1.5))
  d <- list(N = n, J = 6L, person = rep(1:n, 6), item = rep(1:6, each = n))
  d$y <- rbinom(n * 6, 1, plogis(rnorm(n)[d$person] - bb[cbind(d$item, cl[d$person])]))
  m <- jaba_model({
    w ~ dirichlet(c(2, 2)); b ~ normal(0, 2, dim = c(J, 2)); z ~ categorical(w, dim = N) |> enumerate()
    theta ~ normal(0, 1, dim = N) |> quadrature(); y ~ bernoulli(logit = theta[person] - b[item, z[person]], observed = TRUE)
  })
  f <- suppressMessages(jaba_fit(m, d))
  expect_equal(f$convergence, 0L)
  expect_equal(f$value, jaba_fit(m, d, inits = list(b = bb))$value, tolerance = 1e-6)
  dl <- lca_data()
  mc <- lca_model()
  mc$expr[[3]] <- quote(b ~ normal(0, 2, dim = c(J, 2)) |> cut())
  expect_message(f <- jaba_cut(mc, dl), "jaba_cut: the default starting values led to a fit in which classes")
  expect_gt(min(abs(f$cut_values$b[, 1] - f$cut_values$b[, 2])), 1)
})

test_that("markov() names forms that work, and they equal the forward algorithm", {
  skip_if_no_torch()
  set.seed(1)
  N <- 120L
  P <- matrix(c(0.8, 0.3, 0.2, 0.7), 2)
  z <- matrix(1L + (runif(N) < 0.5), N, 4)
  for (t in 2:4) z[, t] <- 1L + (runif(N) < P[z[, t - 1], 2])
  Y <- matrix(rnorm(N * 4, c(-1, 1)[z]), N)
  d <- list(N = N, K = 2L, Tn = 4L, y = as.vector(Y), id = rep(1:N, 4), t = rep(1:4, each = N), p0 = c(0.5, 0.5), P = P)
  m <- jaba_model({
    mu ~ normal(0, 2, dim = K) |> ordered(); z ~ markov(init = p0, trans = P, dim = c(N, Tn)) |> enumerate(); y ~ normal(mu[z[id, t]], 1, observed = TRUE)
  })
  e <- tryCatch(jaba_fit(m, d), error = conditionMessage)
  expect_match(e, "z2 ~ categorical(p = P[z1[id], ], dim = N) |> enumerate()", fixed = TRUE)
  expect_match(e, "nor in jaba or jaba.rtmb", fixed = TRUE)
  expect_no_match(e, "Use the package jaba.rtmb", fixed = TRUE)
  forward <- function(m, p0, P) {
    A <- sweep(outer(Y[, 1], m, dnorm), 2, p0, "*")
    for (t in 2:4) A <- (A %*% P) * outer(Y[, t], m, dnorm)
    sum(log(rowSums(A)))
  }
  # ?jaba_fit 的寫法：每一條路徑一個類別
  state <- unname(as.matrix(expand.grid(rep(list(1:2), 4))))
  m <- jaba_model({
    mu ~ normal(0, 2, dim = 2) |> ordered()
    p0 ~ dirichlet(c(2, 2))
    P ~ dirichlet(c(2, 2), dim = 2)
    path <- p0[s1] * P[s1, s2] * P[s2, s3] * P[s3, s4]
    z ~ categorical(p = path, dim = N) |> enumerate()
    y ~ normal(mu[state[z[id], t]], 1, observed = TRUE)
  })
  f <- jaba_fit(m, c(d[c("N", "y", "id", "t")], list(state = state, s1 = state[, 1], s2 = state[, 2], s3 = state[, 3], s4 = state[, 4])))
  cf <- unname(coef(f)[1:8])
  expect_equal(as.numeric(logLik(f)), forward(cf[1:2], cf[3:4], matrix(cf[5:8], 2)), tolerance = 1e-8)
  # 訊息裡的寫法在 jaba.rtmb 能跑
  skip_if_not_installed("jaba.rtmb")
  m <- jaba_model({
    mu ~ normal(0, 2, dim = 2) |> ordered(); p0 ~ dirichlet(c(2, 2)); P ~ dirichlet(c(2, 2), dim = 2)
    z1 ~ categorical(p = p0, dim = N) |> enumerate(); z2 ~ categorical(p = P[z1[id], ], dim = N) |> enumerate()
    z3 ~ categorical(p = P[z2[id], ], dim = N) |> enumerate(); z4 ~ categorical(p = P[z3[id], ], dim = N) |> enumerate()
    y1 ~ normal(mu[z1[id]], 1, observed = TRUE); y2 ~ normal(mu[z2[id]], 1, observed = TRUE)
    y3 ~ normal(mu[z3[id]], 1, observed = TRUE); y4 ~ normal(mu[z4[id]], 1, observed = TRUE)
  })
  r <- getExportedValue("jaba.rtmb", "jaba")(m, list(N = N, id = 1:N, y1 = Y[, 1], y2 = Y[, 2], y3 = Y[, 3], y4 = Y[, 4]), method = "ml")
  best <- optim(c(-1, 0.7, 0, 1, -1), \(u) {
    a <- plogis(u[3:5])
    -forward(c(u[1], u[1] + exp(u[2])), c(a[1], 1 - a[1]), rbind(c(a[2], 1 - a[2]), c(a[3], 1 - a[3])))
  }, method = "BFGS", control = list(reltol = 1e-12))
  expect_equal(as.numeric(logLik(r)), -best$value, tolerance = 1e-5)
})
