# fix() 的變數被自動積掉、cut() 進了聯合擬合、各類起始值相同、markov() 的訊息。數值和手算的積分比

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

test_that("fix() on a variable that is integrated out stops, in every function and method", {
  skip_if_no_torch()
  d <- fx_data()
  p <- "`lam` has values fixed by fix\\(\\).*unknown parameter \\(`sg`\\).*observed = TRUE.*known\\[...\\] \\+ free"
  m <- fx_model(quote(normal(0, sg, dim = J) |> fix(fx)))
  for (me in c("map", "mml", "laplace", "elbo", "iwvi")) expect_error(jaba_fit(m, d, method = me), p, info = me)
  expect_error(fit(m, d), p)
  expect_error(jaba_draws(m, d), p)
  expect_error(jaba_check(m, d), p)
  for (e in expression(normal(0, sg, dim = J) |> fix(all3), normal(0, sg, dim = J) |> fix(fx) |> tie(tm), normal(0, sg, dim = J) |> tie(tm) |> fix(fx))) {
    expect_error(jaba_fit(fx_model(e), d), p, info = deparse1(e))
  }
  # fixed = 不能用在積掉的變數
  expect_error(jaba_fit(fx_model(quote(normal(0, sg, dim = J))), d, fixed = list(lam = d$fx)), "not outer parameters")
  # 另一個變數有標記；未知數在平均數、在決定性變數裡
  expect_error(jaba_fit(jaba_model({
    s ~ half_normal(1); sg ~ half_normal(1); lam ~ normal(0, sg, dim = J) |> fix(fx); u ~ normal(0, 1, dim = J) |> laplace()
    y ~ normal(lam[item] + u[item], s, observed = TRUE)
  }), d), p)
  expect_error(jaba_fit(jaba_model({
    a ~ normal(0, 1); m <- 2 * a; lam ~ normal(m, 1, dim = J) |> fix(fx); y ~ normal(lam[item], 1, observed = TRUE)
  }), d), "`lam` has values fixed.*`a`")
  # 超參數自己也全部固定
  expect_error(jaba_fit(jaba_model({
    s ~ half_normal(1); sg ~ gamma(20, 10) |> fix(1); lam ~ normal(0, sg, dim = J) |> fix(fx); y ~ normal(lam[item], s, observed = TRUE)
  }), d), "All of `sg` is fixed too: write its value")
  # 類別
  z <- list(n = 6L, y = rnorm(6), zc = c(1, 2, NA, NA, NA, NA), id = 1:6)
  expect_error(jaba_fit(jaba_model({
    m ~ normal(0, 2, dim = 2) |> ordered(); z ~ categorical(c(0.5, 0.5), dim = n) |> fix(zc); y ~ normal(m[z[id]], 1, observed = TRUE)
  }), z), "`z` is a class.*give `z` in `data`")
})

test_that("the two forms the fix() message gives equal integration by hand", {
  skip_if_no_torch()
  d <- fx_data()
  yb <- tapply(d$y, d$item, mean)
  mode_of <- function(n8) {
    optimize(\(s) dgamma(s, 20, 10, log = TRUE) + sum(dnorm(yb[1:4], 0, sqrt(s^2 + 1 / d$N), log = TRUE)) + n8 * dnorm(3, 0, s, log = TRUE),
      c(0.05, 6), maximum = TRUE, tol = 1e-9)$maximum
  }
  est <- function(m, d) coef(suppressWarnings(jaba_fit(m, d, boundary = FALSE)))[["sg"]]
  expect_equal(est(fx_model(quote(normal(0, sg, observed = TRUE))), c(d, list(lam = d$fx))), mode_of(8), tolerance = 1e-5)
  m <- jaba_model({
    sg ~ gamma(20, 10)
    lam ~ normal(0, sg, dim = J)
    y ~ normal(known[item] + free[item] * lam[item], 1, observed = TRUE)
  })
  expect_equal(est(m, c(d, list(known = ifelse(is.na(d$fx), 0, d$fx), free = as.numeric(is.na(d$fx))))), mode_of(0), tolerance = 1e-5)
  # 定錨的人：能力已知的 30 人，其他的人積分
  set.seed(3)
  N <- 80L
  J <- 5L
  th <- rnorm(N, 0, 1.5)
  Y <- matrix(rbinom(N * J, 1, plogis(th)), N)
  e <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N), y = as.vector(Y), theta = c(th[1:30] + 1, rep(NA, N - 30)))
  m <- jaba_model({
    s ~ half_normal(2)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, s, observed = TRUE) |> quadrature(points = 41)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  f <- suppressWarnings(jaba_fit(m, e, method = "mml"))
  g <- seq(-20, 20, length.out = 2001)
  ll <- function(s, b) {
    L <- vapply(g, \(t) colSums(dbinom(t(Y[31:N, ]), 1, plogis(t - b), log = TRUE)), numeric(N - 30))
    sum(dnorm(e$theta[1:30], 0, s, log = TRUE)) + sum(dbinom(Y[1:30, ], 1, plogis(outer(e$theta[1:30], b, "-")), log = TRUE)) +
      sum(log(exp(L) %*% (dnorm(g, 0, s) * (g[2] - g[1]))))
  }
  cf <- unname(coef(f))
  expect_equal(as.numeric(logLik(f)), ll(cf[1], cf[-1]), tolerance = 1e-5)
  o <- optim(c(0, rep(0, J)), \(u) -ll(exp(u[1]), u[-1]), method = "BFGS", control = list(reltol = 1e-12))
  expect_equal(cf, c(exp(o$par[1]), o$par[-1]), tolerance = 2e-3)
  # 已知的類別放進 data
  set.seed(4)
  n <- 120L
  cl <- sample(1:2, n, TRUE)
  y <- rnorm(n, c(0, 1)[cl])
  f <- jaba_fit(jaba_model({
    m ~ normal(0, 2, dim = 2); w ~ dirichlet(c(2, 2)); z ~ categorical(w, observed = TRUE) |> enumerate(); y ~ normal(m[z[id]], 1, observed = TRUE)
  }), list(n = n, y = y, z = replace(cl, 41:n, NA), id = 1:n))
  cf <- unname(coef(f))
  expect_equal(as.numeric(logLik(f)), sum(log(cf[3:4][cl[1:40]]) + dnorm(y[1:40], cf[cl[1:40]], 1, log = TRUE)) +
    sum(log(cf[3] * dnorm(y[41:n], cf[1]) + cf[4] * dnorm(y[41:n], cf[2]))), tolerance = 1e-8)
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
  o <- optim(numeric(d$J), \(u) -ll(c(-1, u[-1]), 0, exp(u[1])), method = "BFGS", control = list(reltol = 1e-12))
  b <- c(-1, o$par[-1])
  expect_equal(as.vector(f$cut_values$b), b, tolerance = 1e-3)
  expect_equal(unname(coef(f$stage2)[["g"]]), optimize(\(k) -ll(b, k * d$x, 1), c(-2, 3), tol = 1e-8)$minimum, tolerance = 2e-3)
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
  expect_message(f <- jaba_fit(lca_model(), d), "same for every class of `z`.*10 of the 10 starts")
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
  expect_warning(expect_warning(f <- jaba_fit(lca_model(), d, inits = list(b = 0 * b0)), "classes 1, 2 of `z` have the same estimates.*Give `b` different values"),
    "not positive definite")
  expect_equal(f$convergence, 1L)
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
  expect_message(f <- jaba_cut(mc, dl), "jaba_cut: the default starting values are the same")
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
