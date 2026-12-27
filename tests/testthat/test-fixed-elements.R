# fix()：固定的元素預設不算先驗參數的資料，fix(values, as_data = TRUE) 才算。每一種積分方法的估計值與對數概似都和手算比

he_fit <- function(...) suppressWarnings(suppressMessages(jaba_fit(...)))
he_model <- function(e) eval(call("jaba_model", e))
he_hess_max <- function(par, fn) optim(par, \(q) -fn(q), method = "BFGS", control = list(reltol = 1e-13, maxit = 500))

# 12 個平均數，8 個固定在 3：y 是常態，積分有公式
he_means <- function() {
  set.seed(2)
  J <- 12L
  N <- 40L
  item <- rep(seq_len(J), each = N)
  lam <- c(rnorm(4, 0, 1.5), rep(3, 8))
  list(J = J, N = N, item = item, y = rnorm(J * N, lam[item], 1), v = c(rep(NA, 4), rep(3, 8)), all3 = rep(3, J), pair = c("a", "a", rep(NA, 10)))
}
he_means_model <- function(prior) he_model(bquote({
  sg ~ gamma(20, 10)
  lam ~ .(prior)
  y ~ normal(lam[item], 1, observed = TRUE)
}))
# 對數概似：k 個自由元素（各有 n 個觀測）的積分，加上固定元素的觀測，as：固定值也是資料的次數
he_means_ll <- function(d, s, as = 0, free = as.list(1:4)) {
  one <- function(j) {
    y <- d$y[d$item %in% j]
    n <- length(y)
    sum(dnorm(y, mean(y), 1, log = TRUE)) + 0.5 * log(2 * pi / n) + dnorm(mean(y), 0, sqrt(s^2 + 1 / n), log = TRUE)
  }
  sum(vapply(free, one, 1)) + sum(dnorm(d$y[d$item > 4], 3, 1, log = TRUE)) + as * dnorm(3, 0, s, log = TRUE)
}

test_that("the fixed elements are no data for the prior by default, and are with as_data = TRUE, for each method", {
  skip_if_no_torch()
  d <- he_means()
  top <- function(as, map) optimize(\(s) he_means_ll(d, s, as) + map * dgamma(s, 20, 10, log = TRUE), c(0.05, 8), maximum = TRUE, tol = 1e-10)$maximum
  for (as in c(FALSE, TRUE)) {
    m <- he_means_model(bquote(normal(0, sg, dim = J) |> fix(v, as_data = .(as))))
    for (me in c("map", "mml", "laplace", "elbo", "iwvi")) {
      f <- he_fit(m, d, method = me, boundary = FALSE)
      s <- coef(f)[["sg"]]
      expect_equal(s, top(8 * as, me == "map"), tolerance = 1e-4, info = paste(me, as))
      ll <- suppressWarnings(logLik(f))
      expect_equal(as.numeric(ll), he_means_ll(d, s, 8 * as), tolerance = 1e-7, info = paste(me, as))
      expect_equal(attr(ll, "df"), 1L)
    }
  }
  # 沒有引數就是 as_data = FALSE
  expect_equal(coef(he_fit(he_means_model(quote(normal(0, sg, dim = J) |> fix(v))), d, method = "mml"))[["sg"]], top(0, 0), tolerance = 1e-4)
})

test_that("each fit prints which rule it used", {
  skip_if_no_torch()
  d <- he_means()
  no <- "jaba_fit: fix() holds 8 of the 12 elements of `lam`, and the fixed values do not count as data for `sg`. fix(as_data = TRUE) counts them\n"
  yes <- "jaba_fit: fix(as_data = TRUE) holds 8 of the 12 elements of `lam`, and the fixed values count as data for `sg`\n"
  said <- function(e) vapply(testthat::capture_messages(e), as.character, "", USE.NAMES = FALSE)
  m <- he_means_model(quote(normal(0, sg, dim = J) |> fix(v)))
  m2 <- he_means_model(quote(normal(0, sg, dim = J) |> fix(v, as_data = TRUE)))
  expect_identical(said(f <- jaba_fit(m, d)), no)
  expect_identical(said(jaba_fit(m2, d, method = "mml")), yes)
  flat <- function(x) gsub("\\s+", " ", paste(x, collapse = " "))
  expect_match(flat(capture.output(print(f))), "do not count as data for `sg`. fix(as_data = TRUE) counts them", fixed = TRUE)
  expect_match(flat(capture.output(print(summary(f)))), "do not count as data for `sg`", fixed = TRUE)
  expect_match(flat(capture.output(print(jaba_check(m2, d)))), "the fixed values count as data for `sg`", fixed = TRUE)
  expect_match(said(jaba_fit(he_model(quote({ lam ~ normal(0, 2, dim = J) |> fix(v); y ~ normal(lam[item], 1, observed = TRUE) })), d)),
    "no unknown parameters: the fixed values are not in the joint density", fixed = TRUE)
  # 沒有 fix() 就沒有這一行
  expect_no_message(jaba_fit(he_means_model(quote(normal(0, sg, dim = J))), d))
})

test_that("a variable that is fixed completely", {
  skip_if_no_torch()
  d <- he_means()
  f <- he_fit(he_means_model(quote(normal(0, sg, dim = J) |> fix(all3, as_data = TRUE))), d)
  s <- optimize(\(s) 12 * dnorm(3, 0, s, log = TRUE) + dgamma(s, 20, 10, log = TRUE), c(0.05, 8), maximum = TRUE, tol = 1e-10)$maximum
  expect_equal(coef(f), c(sg = s, stats::setNames(rep(3, 12), sprintf("lam[%d]", 1:12))), tolerance = 1e-5)
  # 固定值的觀測屬於概似
  expect_equal(as.numeric(logLik(f)), sum(dnorm(d$y, 3, 1, log = TRUE)) + 12 * dnorm(3, 0, s, log = TRUE), tolerance = 1e-7)
  # 不算資料時 sg 沒有資料：沒有別的未知數就停下，有的話說它不估計
  expect_error(he_fit(he_means_model(quote(normal(0, sg, dim = J) |> fix(all3))), d), "nothing is left to estimate.*`lam`.*`sg` has no data and is not estimated")
  m <- he_model(quote({ s ~ half_normal(2); sg ~ gamma(20, 10); lam ~ normal(0, sg, dim = J) |> fix(all3); y ~ normal(lam[item], s, observed = TRUE) }))
  expect_message(f <- jaba_fit(m, d, method = "mml"), "`sg` has no data and is not estimated")
  expect_equal(coef(f)[["s"]], sqrt(mean((d$y - 3)^2)), tolerance = 1e-5)
  expect_equal(attr(logLik(f), "df"), 1L)
})

test_that("coef(), summary(), vcov(), confint(), AIC(), draws and profiles keep the fixed elements at their values and their places", {
  skip_if_no_torch()
  set.seed(6)
  J <- 6L
  n <- 30L
  b <- c(-1, 0.4, 0, 0.8, 1.5, -0.3)
  d <- list(J = J, i = rep(1:J, each = n), v = c(NA, 0.4, NA, NA, 1.5, NA))
  d$y <- rnorm(J * n, b[d$i], 1)
  free <- which(is.na(d$v))
  m <- he_model(quote({ s ~ half_normal(2); b ~ normal(0, 2, dim = J) |> fix(v); y ~ normal(b[i], s, observed = TRUE) }))
  f <- he_fit(m, d, method = "mml")
  hat <- replace(tapply(d$y, d$i, mean), c(2, 5), c(0.4, 1.5))
  s <- sqrt(mean((d$y - hat[d$i])^2))
  nm <- sprintf("b[%d]", 1:J)
  expect_equal(coef(f), c(s = s, stats::setNames(as.vector(hat), nm)), tolerance = 1e-5)
  expect_identical(unname(coef(f)[c("b[2]", "b[5]")]), c(0.4, 1.5))
  tab <- as.data.frame(summary(f))
  expect_identical(tab$par, c("s", nm))
  expect_equal(tab$se[-1], ifelse(1:J %in% free, s / sqrt(n), 0), tolerance = 1e-4)
  expect_identical(tab$layer[-1], ifelse(1:J %in% free, "outer", "fixed"))
  V <- vcov(f, natural = TRUE)
  expect_identical(rownames(V), c("s", nm[free]))
  expect_equal(unname(sqrt(diag(V))[-1]), rep(s / sqrt(n), 4), tolerance = 1e-4)
  expect_identical(rownames(f$hessian), c("s", nm[free]))
  ll <- sum(dnorm(d$y, hat[d$i], s, log = TRUE))
  expect_equal(c(logLik(f)), ll, tolerance = 1e-7)
  expect_equal(AIC(f), -2 * ll + 2 * 5, tolerance = 1e-7)
  expect_equal(BIC(f), -2 * ll + 5 * log(J * n), tolerance = 1e-7)
  # as_data = TRUE：先驗沒有未知數，估計值不變；固定值不算觀測
  m2 <- he_model(quote({ s ~ half_normal(2); b ~ normal(0, 2, dim = J) |> fix(v, as_data = TRUE); y ~ normal(b[i], s, observed = TRUE) }))
  f2 <- he_fit(m2, d, method = "mml")
  expect_equal(coef(f2), coef(f), tolerance = 1e-6)
  expect_identical(nobs(f2), J * n)
  expect_equal(c(logLik(f2)), ll + sum(dnorm(c(0.4, 1.5), 0, 2, log = TRUE)), tolerance = 1e-7)
  # 抽樣：固定的元素是常數
  dr <- suppressMessages(jaba_draws(m, d, n_samples = 60, n_warmup = 60, seed = 1))
  st <- summary(dr)
  expect_identical(st$mean[match(c("b[2]", "b[5]"), st$par)], c(0.4, 1.5))
  expect_equal(st$sd[match(c("b[2]", "b[5]"), st$par)], c(0, 0))
  expect_equal(st$mean[match(nm[free], st$par)], unname(coef(f)[nm[free]]), tolerance = 0.1)
  # 剖面：index 是變數裡的位置，不是第幾個自由元素
  p <- jaba_profile(f, "b[3]", grid = c(-0.1, 0, 0.1))
  hand <- vapply(c(-0.1, 0, 0.1), \(x) { r <- d$y - replace(hat, 3, x)[d$i]; sum(dnorm(r, 0, sqrt(mean(r^2)), log = TRUE)) }, 1)
  expect_equal(p$table$value - min(p$table$value), max(hand) - hand - min(max(hand) - hand), tolerance = 1e-3)
  expect_equal(jaba_profile(f, "b", index = 3L, grid = c(-0.1, 0, 0.1))$table$value, p$table$value, tolerance = 1e-8)
  expect_error(jaba_profile(f, "b", index = 2L), "`b\\[2\\]` is held by fix\\(\\)")
  # fixed = 照變數裡的位置
  g <- he_fit(m, d, method = "mml", fixed = list(b = c(0, NA, NA, NA, NA, NA)))
  expect_equal(coef(g)[["b[1]"]], 0)
  expect_equal(attr(logLik(g), "df"), 4L)
  expect_identical(g$records$fixed, "b[1]")
  expect_error(he_fit(m, d, fixed = list(b = c(NA, 1, NA, NA, NA, NA))), "fix\\(\\) in the model holds at another value")
})

# 能力固定的人（定錨）：其餘的人積分。用細格點手算
he_irt <- function() {
  set.seed(3)
  N <- 80L
  J <- 5L
  th <- rnorm(N, 0, 1.5)
  Y <- matrix(rbinom(N * J, 1, plogis(outer(th, seq(-1, 1, length.out = J), "-"))), N)
  list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N), y = as.vector(Y), v = c(NA, th[2:30] + 1, rep(NA, N - 30L)))
}
he_irt_ll <- function(d, s, b, as) {
  g <- seq(-14, 14, length.out = 801)
  Y <- matrix(d$y, d$N)
  on <- !is.na(d$v)
  L <- vapply(g, \(t) colSums(dbinom(t(Y[!on, ]), 1, plogis(t - b), log = TRUE)), numeric(sum(!on)))
  as * sum(dnorm(d$v[on], 0, s, log = TRUE)) + sum(dbinom(Y[on, ], 1, plogis(outer(d$v[on], b, "-")), log = TRUE)) +
    sum(log(exp(L) %*% (dnorm(g, 0, s) * (g[2] - g[1]))))
}

test_that("fixed persons in an IRT model, integrated by quadrature and by the variational methods", {
  skip_if_no_torch()
  d <- he_irt()
  for (as in c(FALSE, TRUE)) {
    m <- he_model(bquote({
      s ~ half_normal(2)
      b ~ normal(0, 2, dim = J)
      theta ~ normal(0, s, dim = N) |> fix(v, as_data = .(as))
      y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
    }))
    o <- he_hess_max(c(0.3, numeric(5)), \(q) he_irt_ll(d, exp(q[1]), q[-1], as))
    f <- he_fit(m, d, method = "mml", points = 41, units = TRUE)
    cf <- unname(coef(f))
    expect_equal(cf, c(exp(o$par[1]), o$par[-1]), tolerance = 1e-3)
    expect_equal(as.numeric(logLik(f)), he_irt_ll(d, cf[1], cf[-1], as), tolerance = 1e-6)
    expect_equal(attr(logLik(f), "df"), 6L)
    # 每個人的結果照人的位置，固定的人是固定值
    r <- jaba_ranef(f)
    expect_equal(as.numeric(as.matrix(r$mean))[2:30], d$v[2:30])
    expect_equal(as.numeric(as.matrix(r$sd))[2:30], numeric(29))
    post <- \(i) { g <- seq(-12, 12, length.out = 2001); w <- exp(colSums(dbinom(matrix(matrix(d$y, d$N)[i, ], 5, 2001), 1, plogis(outer(-cf[-1], g, "+")), log = TRUE))) * dnorm(g, 0, cf[1]); sum(g * w) / sum(w) }
    expect_equal(as.numeric(as.matrix(r$mean))[c(1, 31, 80)], vapply(c(1, 31, 80), post, 1), tolerance = 0.03)
    # MAP
    f <- he_fit(m, d, points = 41, boundary = FALSE)
    o <- he_hess_max(c(0.3, numeric(5)), \(q) he_irt_ll(d, exp(q[1]), q[-1], as) + dnorm(exp(q[1]), 0, 2, log = TRUE) + sum(dnorm(q[-1], 0, 2, log = TRUE)))
    expect_equal(unname(coef(f)), c(exp(o$par[1]), o$par[-1]), tolerance = 1e-3)
    # 變分：IWVI 收斂到 MML
    f <- he_fit(m, d, method = "iwvi")
    expect_equal(unname(coef(f)), cf, tolerance = 1e-3)
  }
})

# 常態資料的多維潛在變項：每人 K 維，一部分的人固定一部分的維度。自由的維度用它們自己的邊際常態分配
he_mvn <- function(K, N = 60L, seed = 5) {
  set.seed(seed)
  R <- 0.4 + 0.6 * diag(K)
  th <- matrix(rnorm(N * K), N) %*% chol(R)
  v <- matrix(NA_real_, N, K)
  v[1:4, ] <- th[1:4, ]
  v[5:10, 1] <- 0.5
  v[11:14, K] <- -1
  g <- expand.grid(p = 1:N, k = 1:K, r = 1:4)
  list(N = N, K = K, zero = numeric(K), p = g$p, k = g$k, v = v, y = ifelse(is.na(v), th, v)[cbind(g$p, g$k)] + rnorm(nrow(g), 0, 0.8))
}
he_mvn_ll <- function(d, s, R, e) {
  S <- outer(s, s) * R
  sum(vapply(seq_len(d$N), \(i) {
    on <- d$p == i
    k <- d$k[on]
    f <- which(is.na(d$v[i, ]))
    Z <- outer(k, f, `==`) + 0
    m <- ifelse(is.na(d$v[i, k]), 0, d$v[i, k])
    V <- Z %*% S[f, f, drop = FALSE] %*% t(Z) + diag(e^2, length(k))
    L <- chol(V)
    -sum(log(diag(L))) - 0.5 * sum(backsolve(L, d$y[on] - m, transpose = TRUE)^2) - length(k) / 2 * log(2 * pi)
  }, 1))
}

test_that("multi_normal() with some elements fixed: 2 dimensions by quadrature, 3 by the Laplace approximation", {
  skip_if_no_torch()
  for (K in 2:3) {
    d <- he_mvn(K)
    m <- he_model(quote({
      s ~ half_normal(2, dim = K)
      R ~ lkj_corr(2, dim = K)
      e ~ half_normal(2)
      th ~ multi_normal(zero, sd = s, corr = R, dim = N) |> fix(v)
      y ~ normal(th[p, k], e, observed = TRUE)
    }))
    f <- he_fit(m, d, method = "mml", units = K == 2L)
    expect_match(paste(f$records$methods, collapse = " "), if (K == 2L) "`th`: adaptive quadrature" else "`th`: Laplace approximation \\(158 effects together\\)")
    cf <- coef(f)
    R <- diag(K)
    R[lower.tri(R)] <- cf[if (K == 2L) "R[2,1]" else c("R[2,1]", "R[3,1]", "R[3,2]")]
    R[upper.tri(R)] <- t(R)[upper.tri(R)]
    s <- unname(cf[sprintf("s[%d]", 1:K)])
    e <- cf[["e"]]
    expect_equal(as.numeric(logLik(f)), he_mvn_ll(d, s, R, e), tolerance = 1e-6)
    expect_equal(attr(logLik(f), "df"), K + K * (K - 1) / 2 + 1)
    # 最大值：各參數動一點，手算的對數概似都變小
    top <- he_mvn_ll(d, s, R, e)
    for (h in c(-0.02, 0.02)) {
      expect_lt(he_mvn_ll(d, s * exp(h), R, e), top)
      expect_lt(he_mvn_ll(d, s, R, e * exp(h)), top)
      for (j in 1:K) expect_lt(he_mvn_ll(d, replace(s, j, s[j] * exp(h)), R, e), top)
      R2 <- R
      R2[1, 2] <- R2[2, 1] <- R[1, 2] + h
      expect_lt(he_mvn_ll(d, s, R2, e), top)
    }
    fixed <- which(!is.na(d$v))
    if (K == 2L) {
      r <- as.matrix(jaba_ranef(f)$mean)
      expect_equal(dim(r), c(60L, 2L))
      expect_equal(r[fixed], d$v[fixed])
      S <- outer(s, s) * R
      yb <- tapply(d$y, list(d$p, d$k), mean)
      expect_equal(r[20, ], as.vector(S %*% solve(S + diag(e^2 / 4, 2), yb[20, ])), tolerance = 1e-5)
      expect_equal(r[7, 2], S[2, 2] / (S[2, 2] + e^2 / 4) * yb[7, 2], tolerance = 1e-5)
    } else {
      tab <- as.data.frame(summary(f))
      tab <- tab[tab$layer == "psi", ]
      expect_equal(tab$estimate[fixed], d$v[fixed])
      expect_equal(tab$se[fixed], numeric(length(fixed)))
      expect_true(all(tab$se[-fixed] > 0))
    }
    expect_error(he_fit(he_model(quote({
      s ~ half_normal(2, dim = K); th ~ multi_normal(zero, sd = s, corr = diag(K), dim = N) |> fix(v, as_data = TRUE); y ~ normal(th[p, k], 1, observed = TRUE)
    })), d), "as_data")
  }
})

test_that("crossed effects with fixed elements: Laplace, collapsed variational inference, and draws", {
  skip_if_no_torch()
  set.seed(4)
  N <- 40L
  R <- 6L
  d <- list(N = N, R = R, p = rep(1:N, R), r = rep(1:R, each = N), v = c(0.5, -1, rep(NA, R - 2L)))
  d$y <- rnorm(N)[d$p] + c(0.5, -1, rnorm(R - 2L, 0, 0.7))[d$r] + rnorm(N * R, 0, 0.8)
  ll <- function(x, as) {
    L <- chol(x[1]^2 * outer(d$p, d$p, "==") + x[2]^2 * outer(d$r, d$r, "==") * (d$r > 2) + diag(x[3]^2, N * R))
    -sum(log(diag(L))) - 0.5 * sum(backsolve(L, d$y - c(0.5, -1, 0, 0, 0, 0)[d$r], transpose = TRUE)^2) - N * R / 2 * log(2 * pi) +
      as * sum(dnorm(c(0.5, -1), 0, x[2], log = TRUE))
  }
  for (as in c(FALSE, TRUE)) {
    m <- he_model(bquote({
      sp ~ half_normal(2); sr ~ half_normal(2); s ~ half_normal(2)
      th ~ normal(0, sp, dim = N)
      u ~ normal(0, sr, dim = R) |> fix(v, as_data = .(as))
      y ~ normal(th[p] + u[r], s, observed = TRUE)
    }))
    o <- he_hess_max(c(0, -0.3, -0.2), \(q) if (any(abs(q) > 4)) -1e6 else ll(exp(q), as))
    f <- he_fit(m, d, method = "mml")
    expect_equal(unname(coef(f)[1:3]), exp(o$par), tolerance = 1e-4)
    expect_equal(as.numeric(logLik(f)), -o$value, tolerance = 1e-7)
    expect_identical(unname(coef(f)[c("u[1]", "u[2]")]), c(0.5, -1))
    expect_equal(as.data.frame(summary(f))$se[4:5], c(0, 0))
    expect_match(paste(f$records$methods, collapse = " "), "`u`: Laplace approximation (4 effects together)", fixed = TRUE)
    # MAP
    g <- he_fit(m, d, boundary = FALSE)
    o2 <- he_hess_max(c(0, -0.3, -0.2), \(q) if (any(abs(q) > 4)) -1e6 else ll(exp(q), as) + sum(dnorm(exp(q), 0, 2, log = TRUE)))
    expect_equal(unname(coef(g)[1:3]), exp(o2$par), tolerance = 1e-4)
    # CVI：常態模式的變分分配是準的
    if (!lumos::lumos_ad_available()) next
    g <- he_fit(m, d, method = "mml", psi = "cvi", cvi = list(S = 64))
    expect_equal(unname(coef(g)[1:3]), exp(o$par), tolerance = 1e-3)
    expect_equal(-g$value, -o$value, tolerance = 1e-5)
    expect_equal(as.data.frame(summary(g))$se[4:5], c(0, 0))
  }
  skip_if_not(lumos::lumos_ad_available())
  dr <- suppressWarnings(suppressMessages(jaba_draws(m, d, n_samples = 40, n_warmup = 40, units = TRUE, seed = 1)))
  expect_equal(unname(colMeans(dr$units$psi_draws)[1:2]), c(0.5, -1))
  expect_equal(unname(dr$units$psi_sd[1:2]), c(0, 0))
  expect_true(all(dr$units$psi_sd[-(1:2)] > 0))
})

test_that("jaba_cut() with fixed persons, fixed cut parameters and fixed parameters of stage 2", {
  skip_if_no_torch()
  set.seed(5)
  N <- 150L
  J <- 5L
  x <- rnorm(N)
  th <- 0.5 * x + rnorm(N)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = x, x2 = rnorm(N), v = c(NA, th[2:20], rep(NA, N - 20L)), one = c(1, rep(NA, N - 1L)),
    y = rbinom(N * J, 1, plogis(th - rep(seq(-1, 1, length.out = J), each = N))), vb = c(NA, -0.5, NA, 0.6, NA), vg = c(NA, 0.3))
  Y <- matrix(d$y, N)
  g <- seq(-9, 9, length.out = 401)
  on <- which(!is.na(d$v))
  # held：第二個引數是固定的人
  ll <- function(b, mu, s, as = 0, held = integer()) {
    mu <- rep_len(mu, N)
    L <- vapply(g, \(t) colSums(dbinom(t(Y), 1, plogis(t - b), log = TRUE)), numeric(N))
    l <- log(rowSums(exp(L) * vapply(g, \(t) dnorm(t, mu, s) + numeric(N), numeric(N))) * (g[2] - g[1]))
    if (length(held)) l[held] <- rowSums(dbinom(Y[held, ], 1, plogis(outer(d$v[held], b, "-")), log = TRUE)) + as * dnorm(d$v[held], mu[held], s, log = TRUE)
    sum(l)
  }
  for (as in c(FALSE, TRUE)) {
    m <- he_model(bquote({
      b ~ normal(0, 2, dim = J) |> cut()
      g ~ normal(0, 2)
      th ~ normal(g * x, 1, dim = N) |> fix(v, as_data = .(as))
      y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
    }))
    said <- testthat::capture_messages(f <- jaba_cut(m, d, points = 31))
    expect_match(said, if (as) "^jaba_cut, stage [12]: fix\\(as_data = TRUE\\) holds 19 of the 150 elements of `th`" else "^jaba_cut, stage [12]: .*do not count as data")
    expect_no_match(said, "cut_")
    # 第一步：平均數與 SD 自由；第二步照原式，固定值已經在量尺上
    o <- he_hess_max(numeric(J + 2L), \(q) ll(q[-(1:2)], q[1], exp(q[2]), as, on))
    b <- o$par[-(1:2)]
    expect_equal(as.vector(f$cut_values$b), b, tolerance = 1e-4)
    expect_equal(coef(f$stage2)[["g"]], optimize(\(k) ll(b, k * x, 1, as, on), c(-2, 3), maximum = TRUE, tol = 1e-9)$maximum, tolerance = 1e-4)
    expect_error(jaba_cut(m, d, se = "sandwich"), "sandwich")
  }
  # 只有一個固定值、鑑別度自由：尺度沒有定
  expect_error(jaba_cut(he_model(quote({
    a ~ lognormal(0, 0.5, dim = J) |> cut(); b ~ normal(0, 2, dim = J) |> cut(); g ~ normal(0, 2); th ~ normal(g * x, 1, dim = N) |> fix(one)
    y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
  })), d), "one value only.*`a` is free")
  # 中間的元素固定：cut_values 照位置，不是固定的排在後面
  m <- function(p) he_model(bquote({
    b ~ .(p)
    g ~ normal(0, 2, dim = 2) |> fix(vg)
    th ~ normal(g[1] * x + g[2] * x2, 1, dim = N) |> quadrature(points = 31)
    y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  }))
  # 固定的難度定住原點：第一步的平均數也自由
  o <- he_hess_max(numeric(5), \(q) ll(c(q[1], -0.5, q[2], 0.6, q[3]), q[5], exp(q[4])))
  b <- c(o$par[1], -0.5, o$par[2], 0.6, o$par[3])
  for (p in expression(normal(0, 2, dim = J) |> fix(vb) |> cut(), normal(0, 2, dim = J) |> fix(vb, as_data = TRUE) |> cut())) {
    f <- suppressMessages(jaba_cut(m(p), d))
    expect_equal(as.vector(f$cut_values$b), b, tolerance = 1e-4)
    expect_equal(unname(diag(f$vcov_cut) > 0), c(TRUE, FALSE, TRUE, FALSE, TRUE))
    expect_equal(coef(f$stage2)[["g[1]"]], optimize(\(k) ll(b, k * x + 0.3 * d$x2, 1), c(-2, 3), maximum = TRUE, tol = 1e-9)$maximum, tolerance = 1e-4)
    expect_identical(coef(f$stage2)[["g[2]"]], 0.3)
    tab <- summary(f)
    expect_identical(tab$par, c("g[1]", "g[2]"))
    expect_equal(tab$se > 0, c(TRUE, FALSE))
    expect_equal(tab$se[1], sqrt(f$vcov[1, 1]), tolerance = 1e-6)
  }
  expect_true(all(is.finite(suppressMessages(jaba_cut(m(quote(normal(0, 2, dim = J) |> fix(vb) |> cut())), d, se = "sandwich"))$se)))
  expect_error(jaba_cut(m(quote(normal(0, 2, dim = J) |> fix(rep(0, J), as_data = TRUE) |> cut())), d), "all values of `b` are fixed")
  # 先驗有未知數的 cut 參數（Laplace）
  m <- he_model(quote({
    sb ~ half_normal(1); b ~ normal(0, sb, dim = J) |> fix(vb) |> cut(); g ~ normal(0, 2); th ~ normal(g * x, 1, dim = N)
    y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  }))
  f <- suppressMessages(jaba_cut(m, d))
  expect_identical(as.vector(f$cut_values$b)[c(2, 4)], c(-0.5, 0.6))
  expect_equal(unname(diag(f$vcov_cut) > 0), c(TRUE, FALSE, TRUE, FALSE, TRUE))
  inner <- \(q, h) optim(numeric(3), \(z) -ll(c(z[1], -0.5, z[2], 0.6, z[3]), h[3], exp(h[2])) - sum(dnorm(z, 0, exp(h[1]), log = TRUE)), method = "BFGS", control = list(reltol = 1e-12))
  s1 <- coef(f$stage1)
  expect_equal(as.vector(f$cut_values$b)[c(1, 3, 5)], inner(NULL, c(log(c(s1[["sb"]], s1[["cut_sd_th"]])), s1[["cut_mean_th"]]))$par, tolerance = 1e-3)
})

test_that("the default slope prior leaves the fixed slopes out, or counts them with as_data = TRUE", {
  skip_if_no_torch()
  set.seed(9)
  N <- 300L
  J <- 6L
  a <- c(1, 1.6, 0.7, 1.2, 0.9, 1.4)
  th <- rnorm(N)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), v = c(1, NA, NA, 2, NA, NA))
  d$y <- rbinom(N * J, 1, plogis(a[d$i] * th[d$p] - seq(-1, 1, length.out = J)[d$i]))
  Y <- matrix(d$y, N)
  g <- seq(-7, 7, length.out = 201)
  ll <- function(a, b) {
    L <- vapply(g, \(t) colSums(dbinom(t(Y), 1, plogis(a * t - b), log = TRUE)), numeric(N))
    sum(log(exp(L) %*% (dnorm(g) * (g[2] - g[1]))))
  }
  free <- which(is.na(d$v))
  for (as in c(FALSE, TRUE)) for (sp in c("float", "model")) {
    m <- he_model(bquote({
      a ~ lognormal(0, 0.5, dim = J) |> fix(v, as_data = .(as))
      b ~ normal(0, 2, dim = J)
      th ~ normal(0, 1, dim = N) |> quadrature(points = 21)
      y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
    }))
    f <- he_fit(m, d, slope_prior = sp)
    obj <- function(q) {
      full <- replace(d$v, free, exp(q[1:4]))
      l <- if (sp == "model" || as) log(full) else log(full[free])
      pr <- if (sp == "float") -sum((l - mean(l))^2) / (2 * 0.5^2) else sum(dlnorm(if (as) full else full[free], 0, 0.5, log = TRUE))
      ll(full, q[-(1:4)]) + pr + sum(dnorm(q[-(1:4)], 0, 2, log = TRUE))
    }
    o <- he_hess_max(numeric(10), obj)
    cf <- unname(coef(f))
    expect_equal(cf[1:6], replace(d$v, free, exp(o$par[1:4])), tolerance = 2e-3, info = paste(as, sp))
    expect_equal(cf[7:12], o$par[5:10], tolerance = 2e-3)
    expect_identical(cf[c(1, 4)], c(1, 2))
    # logLik() 不含先驗；as_data = TRUE 的固定值照模式裡的先驗算進去
    expect_equal(as.numeric(logLik(f)), ll(cf[1:6], cf[7:12]) + as * sum(dlnorm(c(1, 2), 0, 0.5, log = TRUE)), tolerance = 1e-6)
    expect_equal(attr(logLik(f), "df"), 10L)
  }
  # 分數照題號
  cw <- jaba_casewise(f)
  expect_identical(colnames(cw$scores), c(sprintf("a[%d]", free), sprintf("b[%d]", 1:J)))
  # 只剩一個自由的斜率：floating 先驗是常數，用模式裡的
  d$v <- c(1, 1.5, 0.8, 1.2, 1, NA)
  m <- he_model(quote({
    a ~ lognormal(0, 0.5, dim = J) |> fix(v); b ~ normal(0, 2, dim = J); th ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
  }))
  expect_equal(coef(he_fit(m, d)), coef(he_fit(m, d, slope_prior = "model")), tolerance = 1e-6)
})

test_that("fixed elements in the other integrals equal the model with the values written in", {
  skip_if_no_torch()
  same <- function(m1, m2, d, par, ...) {
    f <- he_fit(m1, d, method = "mml", ...)
    g <- he_fit(m2, d, method = "mml", ...)
    expect_equal(as.numeric(logLik(f)), as.numeric(logLik(g)), tolerance = 1e-7)
    expect_equal(coef(f)[par], coef(g)[par], tolerance = 1e-4)
    invisible(f)
  }
  # 類別：各類的平均數有一個固定，加總是準的
  set.seed(12)
  n <- 150L
  z <- sample(1:3, n, TRUE, c(0.3, 0.3, 0.4))
  d <- list(n = n, id = 1:n, y = rnorm(n, c(-2, 0, 2.5)[z], 0.8), v = c(NA, 0, NA), al = c(2, 2, 2))
  f <- he_fit(he_model(quote({
    w ~ dirichlet(al); mu ~ normal(0, 5, dim = 3) |> fix(v); s ~ half_normal(2); z ~ categorical(w, dim = n) |> enumerate()
    y ~ normal(mu[z[id]], s, observed = TRUE)
  })), d, method = "mml", inits = list(mu = c(-1, 0, 1)))
  cf <- unname(coef(f))
  dens <- \(q) { w <- exp(c(q[1:2], 0)); w <- w / sum(w); sum(log(w[1] * dnorm(d$y, q[3], exp(q[5])) + w[2] * dnorm(d$y, 0, exp(q[5])) + w[3] * dnorm(d$y, q[4], exp(q[5])))) }
  o <- he_hess_max(c(0, 0, -1, 1, 0), dens)
  expect_equal(as.numeric(logLik(f)), o$value * -1, tolerance = 1e-6)
  expect_equal(cf[4:7], c(o$par[3], 0, o$par[4], exp(o$par[5])), tolerance = 1e-3)
  expect_equal(attr(logLik(f), "df"), 5L)
  # 雙因素：一般因素與特定因素的元素固定，題目難度固定
  set.seed(8)
  N <- 80L
  J <- 8L
  g <- rnorm(N)
  sp <- matrix(rnorm(2 * N, 0, 0.8), N)
  d <- list(N = N, J = J, S = 2L, p = rep(1:N, J), i = rep(1:J, each = N), vg = c(1, -1, 0.5, rep(NA, N - 3L)), vb = c(NA, -0.4, rep(NA, J - 2L)))
  d$k <- rep(1:2, each = 4)[d$i]
  d$vs <- replace(matrix(NA_real_, N, 2), c(2, 5, 83), c(0.3, 0.2, -0.6))
  d$y <- rbinom(N * J, 1, plogis(g[d$p] + sp[cbind(d$p, d$k)] - seq(-1, 1, length.out = J)[d$i]))
  for (v in c("vg", "vs", "vb")) {
    d[[sub("v", "x", v)]] <- replace(d[[v]], is.na(d[[v]]), 0)
    d[[sub("v", "o", v)]] <- is.na(d[[v]]) + 0
  }
  bf <- function(g, s, b, y) he_model(bquote({
    sg ~ half_normal(1); ss ~ half_normal(1); b ~ .(b); g ~ .(g); s ~ .(s); y ~ bernoulli(logit = .(y), observed = TRUE)
  }))
  G <- quote(normal(0, sg, dim = N))
  E <- quote(normal(0, ss, dim = c(N, S)))
  B <- quote(normal(0, 2, dim = J))
  at <- quote(g[p] + s[p, k] - b[i])
  par <- c("sg", "ss", "b[1]", "b[3]", "b[8]")
  same(bf(bquote(.(G) |> fix(vg)), E, B, at), bf(G, E, B, quote(xg[p] + og[p] * g[p] + s[p, k] - b[i])), d, par)
  same(bf(G, bquote(.(E) |> fix(vs)), B, at), bf(G, E, B, quote(g[p] + xs[p, k] + os[p, k] * s[p, k] - b[i])), d, par)
  same(bf(G, E, bquote(.(B) |> fix(vb)), at), bf(G, E, B, quote(g[p] + s[p, k] - xb[i] - ob[i] * b[i])), d, par, se = FALSE)
  # 四維，擬蒙地卡羅節點：負荷量固定
  set.seed(3)
  N <- 120L
  d <- expand.grid(p = 1:N, k = 1:4, r = 1:3) |> as.list()
  th <- matrix(rnorm(4 * N), N) %*% chol(0.3 + 0.7 * diag(4))
  d <- c(d, list(N = N, zero = numeric(4), C = 0.3 + 0.7 * diag(4), v = c(1, NA, 0.8, NA), x = c(1, 0, 0.8, 0), o = c(0, 1, 0, 1)))
  d$y <- c(1, 1.2, 0.8, 0.7)[d$k] * th[cbind(d$p, d$k)] + rnorm(length(d$p), 0, 0.7)
  hal <- function(l, y) he_model(bquote({
    l ~ .(l); e ~ half_normal(2); th ~ multi_normal(zero, cov = C, dim = N) |> quadrature(); y ~ normal(.(y), e, observed = TRUE)
  }))
  f <- same(hal(quote(normal(1, 1, dim = 4) |> fix(v)), quote(l[k] * th[p, k])), hal(quote(normal(1, 1, dim = 4)), quote((x[k] + o[k] * l[k]) * th[p, k])),
    d, c("l[2]", "l[4]", "e"), se = FALSE, K = 128L, inits = list(l = c(1, 1, 0.8, 1)))
  expect_match(f$records$methods[1], "quasi-Monte Carlo")
  expect_equal(unname(coef(f)[1:4])[c(1, 3)], c(1, 0.8))
})

test_that("fix() with tie(): one label is one value, and the fixed values follow the same rule", {
  skip_if_no_torch()
  d <- he_means()
  ll <- function(s, as) he_means_ll(d, s, 0, list(1:2, 3, 4)) + as * 8 * dnorm(3, 0, s, log = TRUE)
  for (as in c(FALSE, TRUE)) {
    f <- he_fit(he_means_model(bquote(normal(0, sg, dim = J) |> fix(v, as_data = .(as)) |> tie(pair))), d, method = "mml")
    s <- coef(f)[["sg"]]
    expect_equal(s, optimize(ll, c(0.05, 8), as = as, maximum = TRUE, tol = 1e-10)$maximum, tolerance = 1e-4)
    expect_equal(as.numeric(logLik(f)), ll(s, as), tolerance = 1e-7)
  }
  f <- he_fit(he_model(quote({ lam ~ normal(0, 2, dim = J) |> fix(v) |> tie(pair); y ~ normal(lam[item], 1, observed = TRUE) })), d)
  yb <- tapply(d$y, d$item, mean)
  expect_equal(unname(coef(f)), c(mean(yb[1:2]) * 80 / 80.25, yb[[3]] * 40 / 40.25, yb[[4]] * 40 / 40.25, rep(3, 8)), tolerance = 1e-6)
  expect_identical(names(coef(f))[4:11], sprintf("lam[%d]", 5:12))
  expect_equal(attr(logLik(f), "df"), 3L)
})

# 一列觀測同時讀到同一個人自由的與固定的元素：y = m + b t + u0 + u1 t + e，每人的 y 是多維常態。
he_growth <- function(N = 60L, n = 5L) {
  set.seed(11)
  u0 <- rnorm(N)
  u1 <- 0.5 * u0 + rnorm(N, 0, 0.5)
  v <- c(rep(0, 12), rep(0.4, 8), rep(NA, N - 20L))
  u1 <- ifelse(is.na(v), u1, v)
  p <- rep(1:N, each = n)
  t <- rep(seq_len(n) - 1, N)
  list(N = N, p = p, t = t, v = v, zero = c(0, 0), V = cbind(replace(rep(NA, N), 21:25, u0[21:25]), v), k1 = rep(1, N * n), k2 = rep(2, N * n),
    y = 1 + 0.3 * t + u0[p] + u1[p] * t + rnorm(N * n, 0, 0.7))
}
he_dmvn <- function(x, m, V) {
  L <- chol(V)
  -sum(log(diag(L))) - 0.5 * sum(backsolve(L, x - m, transpose = TRUE)^2) - length(x) / 2 * log(2 * pi)
}
he_flat_top <- function(fn, x, tol) {
  g <- vapply(seq_along(x), \(k) (fn(replace(x, k, x[k] + 1e-4)) - fn(replace(x, k, x[k] - 1e-4))) / 2e-4, 1)
  expect_lt(max(abs(g)), tol)
}

test_that("a row that reads a free and a fixed element of the same person, in either order of the statements", {
  skip_if_no_torch()
  d <- he_growth()
  tt0 <- 0:4
  ll <- function(q, as) sum(vapply(seq_len(d$N), \(i) {
    on <- !is.na(d$v[i])
    he_dmvn(d$y[d$p == i], q[1] + q[2] * tt0 + if (on) d$v[i] * tt0 else 0, q[3]^2 + (!on) * q[4]^2 * outer(tt0, tt0) + diag(q[5]^2, 5)) +
      if (on && as) dnorm(d$v[i], 0, q[4], log = TRUE) else 0
  }, 1))
  prior <- function(q) sum(dnorm(q[1:2], 0, 5, log = TRUE)) + sum(dnorm(q[3:5], 0, 2, log = TRUE))
  nat <- function(q) c(q[1:2], exp(q[3:5]))
  for (as in c(FALSE, TRUE)) {
    u0 <- quote(u0 ~ normal(0, s0, dim = N))
    u1 <- bquote(u1 ~ normal(0, s1, dim = N) |> fix(v, as_data = .(as)))
    mod <- \(a, b) he_model(bquote({
      m ~ normal(0, 5); b ~ normal(0, 5); s0 ~ half_normal(2); s1 ~ half_normal(2); e ~ half_normal(2)
      .(a); .(b)
      y ~ normal(m + b * t + u0[p] + u1[p] * t, e, observed = TRUE)
    }))
    o <- he_hess_max(c(1, 0.3, 0, -0.7, -0.3), \(q) if (any(abs(q) > 4)) -1e6 else ll(nat(q), as))
    o2 <- he_hess_max(c(1, 0.3, 0, -0.7, -0.3), \(q) if (any(abs(q) > 4)) -1e6 else ll(nat(q), as) + prior(nat(q)))
    for (me in c("mml", "laplace", "iwvi", "map")) {
      f <- he_fit(mod(u0, u1), d, method = me, boundary = FALSE)
      cf <- unname(coef(f)[1:5])
      expect_equal(cf, nat((if (me == "map") o2 else o)$par), tolerance = 1e-3, info = paste(me, as))
      expect_equal(as.numeric(suppressWarnings(logLik(f))), ll(cf, as), tolerance = 1e-7, info = paste(me, as))
    }
    f2 <- he_fit(mod(u1, u0), d, boundary = FALSE)
    expect_equal(unname(coef(f2)[1:5]), cf, tolerance = 1e-5)
  }
})

test_that("a row that reads both dimensions of a partly fixed multi_normal() row, or u1 and u2 given u1", {
  skip_if_no_torch()
  d <- he_growth()
  Z <- cbind(1, 0:4)
  m <- he_model(quote({
    m ~ normal(0, 5); b ~ normal(0, 5); s ~ half_normal(2, dim = 2); R ~ lkj_corr(2, dim = 2); e ~ half_normal(2)
    u ~ multi_normal(zero, sd = s, corr = R, dim = N) |> fix(V)
    y ~ normal(m + b * t + u[p, k1] + u[p, k2] * t, e, observed = TRUE)
  }))
  ll <- function(q) sum(vapply(seq_len(d$N), \(i) {
    f <- is.na(d$V[i, ])
    S <- outer(q[3:4], q[3:4]) * matrix(c(1, q[6], q[6], 1), 2)
    he_dmvn(d$y[d$p == i], q[1] + q[2] * 0:4 + Z %*% ifelse(f, 0, d$V[i, ]), Z[, f, drop = FALSE] %*% S[f, f, drop = FALSE] %*% t(Z[, f, drop = FALSE]) + diag(q[5]^2, 5))
  }, 1))
  f <- he_fit(m, d, method = "mml")
  q <- unname(coef(f)[c("m", "b", "s[1]", "s[2]", "e", "R[2,1]")])
  expect_equal(as.numeric(logLik(f)), ll(q), tolerance = 1e-7)
  he_flat_top(ll, q, 0.02)
  expect_equal(nobs(f), d$N)
  # 逐欄寫：u2 給定 u1，jaba.ir 對 as_data = TRUE 建議的寫法。固定的 u2 算資料時是 (y, u2) 的聯合分配
  for (as in c(FALSE, TRUE)) {
    m <- he_model(bquote({
      m ~ normal(0, 5); b ~ normal(0, 5); s1 ~ half_normal(2); s2 ~ half_normal(2); r ~ normal(0, 2); e ~ half_normal(2)
      u1 ~ normal(0, s1, dim = N)
      u2 ~ normal(r * u1, s2, dim = N) |> fix(v, as_data = .(as))
      y ~ normal(m + b * t + u1[p] + u2[p] * t, e, observed = TRUE)
    }))
    ll2 <- function(q) sum(vapply(seq_len(d$N), \(i) {
      y <- d$y[d$p == i]
      mu <- q[1] + q[2] * 0:4
      E <- diag(q[6]^2, 5)
      if (is.na(d$v[i])) return(he_dmvn(y, mu, q[3]^2 * tcrossprod(1 + q[5] * 0:4) + q[4]^2 * tcrossprod(0:4) + E))
      mu <- mu + d$v[i] * 0:4
      if (!as) return(he_dmvn(y, mu, q[3]^2 + E))
      he_dmvn(c(y, d$v[i]), c(mu, 0), q[3]^2 * tcrossprod(c(rep(1, 5), q[5])) + diag(c(rep(q[6]^2, 5), q[4]^2)))
    }, 1))
    f <- he_fit(m, d, method = "mml")
    q <- unname(coef(f)[c("m", "b", "s1", "s2", "r", "e")])
    expect_equal(as.numeric(logLik(f)), ll2(q), tolerance = 1e-7)
    he_flat_top(ll2, q, 0.02)
  }
})

test_that("the printed line names the mean of the log slopes when the floating slope prior is used", {
  skip_if_no_torch()
  set.seed(9)
  N <- 200L
  d <- list(N = N, J = 5L, p = rep(1:N, 5), i = rep(1:5, each = N), v = c(1, NA, NA, 2, NA))
  d$y <- rbinom(N * 5, 1, plogis(c(1, 1.5, 0.7, 2, 0.9)[d$i] * rnorm(N)[d$p]))
  mod <- function(prior) he_model(bquote({
    a ~ .(prior); b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[i] * theta[p] - b[i], observed = TRUE)
  }))
  said <- function(...) grep("holds", testthat::capture_messages(suppressWarnings(jaba_fit(..., data = d, se = FALSE))), value = TRUE)
  no <- mod(quote(lognormal(0, 0.5, dim = J) |> fix(v)))
  yes <- mod(quote(lognormal(0, 0.5, dim = J) |> fix(v, as_data = TRUE)))
  expect_identical(said(no), paste0("jaba_fit: fix() holds 2 of the 5 elements of `a`, and the fixed values do not count as data for the mean of the log ",
    "slopes (slope_prior = \"float\"). fix(as_data = TRUE) counts them\n"))
  expect_identical(said(yes), paste0("jaba_fit: fix(as_data = TRUE) holds 2 of the 5 elements of `a`, and the fixed values count as data for the mean of ",
    "the log slopes (slope_prior = \"float\")\n"))
  f <- he_fit(no, d)
  for (x in list(f, summary(f))) {
    x <- gsub("\\s+", " ", paste(capture.output(print(x)), collapse = " "))
    expect_match(x, "do not count as data for the mean of the log slopes", fixed = TRUE)
    expect_no_match(x, "constant only")
  }
  # 用模式裡的先驗時，只差一個常數
  for (m in list(no, yes)) {
    expect_match(said(m, slope_prior = "model"), "changes the log posterior by a constant only")
    expect_match(said(m, method = "mml"), "changes the log posterior by a constant only")
  }
})

test_that("nobs() and BIC() count the units with a free latent variable and each response of the fixed ones", {
  skip_if_no_torch()
  set.seed(2)
  N <- 60L
  J <- 6L
  th <- rnorm(N)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), y = rbinom(N * J, 1, plogis(rep(th, J) - rep(seq(-1, 1, length.out = J), each = N))))
  mod <- \(as) he_model(bquote({
    s ~ half_normal(2); b ~ normal(0, 2, dim = J); theta ~ normal(0, s, dim = N) |> fix(v, as_data = .(as))
    y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE)
  }))
  for (k in c(20L, 59L, 60L)) for (as in c(FALSE, TRUE)) {
    f <- he_fit(mod(as), c(d, list(v = ifelse(1:N <= k, th, NA))), method = "mml")
    n <- N - k + k * J + as * k
    expect_identical(nobs(f), as.integer(n), info = paste(k, as))
    expect_equal(BIC(f), -2 * c(logLik(f)) + log(n) * attr(logLik(f), "df"), tolerance = 1e-10)
  }
  expect_identical(nobs(f, type = "rows"), N * J)
  # 固定的題目難度不改變人數，存檔後相同
  f <- he_fit(he_model(quote({
    s ~ half_normal(2); b ~ normal(0, 2, dim = J) |> fix(vb); theta ~ normal(0, s, dim = N); y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE)
  })), c(d, list(vb = c(-1, rep(NA, J - 1L)))), method = "mml")
  expect_identical(nobs(f), N)
  file <- tempfile()
  on.exit(unlink(file))
  jaba_save(f, file)
  expect_identical(nobs(jaba_load(file)), N)
  # 交叉的效果：觀測把所有單位連成一個時取大的（40 個人；或 1 個單位加 50 筆只讀到固定值的觀測）
  N <- 40L
  d <- list(N = N, R = 6L, p = rep(1:N, 6), r = rep(1:6, each = N), v = c(0.5, -1, NA, NA, NA, NA), w = c(rep(0.3, 25), rep(NA, 15)))
  d$y <- rnorm(N)[d$p] + rnorm(6)[d$r] + rnorm(N * 6)
  m <- function(th) he_model(bquote({
    sp ~ half_normal(2); sr ~ half_normal(2); th ~ .(th); u ~ normal(0, sr, dim = R) |> fix(v); y ~ normal(th[p] + u[r], 1, observed = TRUE)
  }))
  expect_identical(nobs(he_fit(m(quote(normal(0, sp, dim = N))), d, method = "mml")), 40L)
  expect_identical(nobs(he_fit(m(quote(normal(0, sp, dim = N) |> fix(w))), d, method = "mml")), 51L)
})

test_that("a parameter that only fixed elements depend on is named", {
  skip_if_no_torch()
  set.seed(4)
  d <- list(J = 12L, g = rep(1:3, each = 4), v = c(rep(NA, 4), rep(1, 4), rep(NA, 4)), i = rep(1:12, 10))
  d$y <- rnorm(12)[d$i] + rnorm(120)
  m <- \(as) he_model(bquote({ tau ~ gamma(4, 4, dim = 3); u ~ normal(0, tau[g], dim = J) |> fix(v, as_data = .(as)); y ~ normal(u[i], 1, observed = TRUE) }))
  said <- function(...) paste(testthat::capture_messages(suppressWarnings(jaba_fit(..., data = d))), collapse = "")
  expect_match(said(m(FALSE), method = "mml"), "only fixed elements depend on `tau[2]`, so there are no data for it: the result stays near the starting value", fixed = TRUE)
  expect_match(said(m(FALSE)), "no data for it: the result is the mode of the prior", fixed = TRUE)
  expect_equal(coef(he_fit(m(FALSE), d))[["tau[2]"]], 3 / 4, tolerance = 1e-5)
  expect_no_match(said(m(TRUE)), "no data")
})

test_that("jaba_ranef() with fix() and tie() has one row for each element of the variable", {
  skip_if_no_torch()
  set.seed(3)
  g <- rep(1:8, each = 2)
  d <- list(N = 16L, g = g, v = c(rep(0.5, 4), rep(NA, 12)), p = rep(1:16, 4))
  d$y <- replace(rnorm(8)[g], 1:4, 0.5)[d$p] + rnorm(64)
  f <- he_fit(he_model(quote({ s ~ half_normal(2); u ~ normal(0, s, dim = N) |> fix(v) |> tie(g); y ~ normal(u[p], 1, observed = TRUE) })), d,
    method = "mml", units = TRUE)
  r <- jaba_ranef(f)
  s2 <- coef(f)[["s"]]^2
  sum_y <- tapply(d$y, g[d$p], sum)
  expect_equal(as.numeric(as.matrix(r$mean)), replace((sum_y / (8 + 1 / s2))[g], 1:4, 0.5), tolerance = 1e-5, ignore_attr = TRUE)
  expect_equal(as.numeric(as.matrix(r$sd_plugin)), replace(rep(sqrt(1 / (8 + 1 / s2)), 16), 1:4, 0), tolerance = 1e-3)
  expect_equal(as.numeric(as.matrix(r$sd))[1:4], numeric(4))
  # 自由的標籤 6 個，固定的元素有 16 筆觀測
  expect_identical(nobs(f), 22L)
  expect_error(jaba_casewise(f), "holds the latent variable of some units")
})

# method = "elbo"：常態模型配常態的變分分配沒有近似誤差，所以估計值、SE、下界都等於多變量常態的精確解
test_that("ELBO equals the exact answer of a normal model, with parameters called m and s, with and without fix()", {
  skip_if_no_torch()
  set.seed(1)
  N <- 40L
  u <- rnorm(N, 0, 1.2)
  p <- rep(seq_len(N), each = 5L)
  d <- list(N = N, p = p, y = 1 + u[p] + rnorm(5L * N, 0, 0.7), v = ifelse(seq_len(N) <= 10L, u, NA))
  ll <- function(q, fixed) {
    if (any(q[2:3] <= 0)) return(-1e10)
    sum(vapply(seq_len(N), \(i) {
      hold <- fixed && i <= 10L
      he_dmvn(d$y[p == i], rep(q[1L] + if (hold) u[i] else 0, 5L), diag(q[3L]^2, 5L) + if (hold) 0 else q[2L]^2)
    }, 1))
  }
  for (fixed in c(FALSE, TRUE)) {
    m <- he_model(bquote({
      m ~ normal(0, 5)
      s ~ half_normal(2)
      e ~ half_normal(2)
      u ~ .(if (fixed) quote(normal(0, s, dim = N) |> fix(v)) else quote(normal(0, s, dim = N)))
      y ~ normal(m + u[p], e, observed = TRUE)
    }))
    f <- he_fit(m, d, method = "elbo")
    o <- optim(c(1, 1, 0.7), \(q) -ll(q, fixed), method = "BFGS", control = list(reltol = 1e-14, maxit = 500))
    expect_identical(f$convergence, 0L)
    expect_equal(unname(coef(f)[c("m", "s", "e")]), o$par, tolerance = 1e-4, info = fixed)
    expect_equal(as.numeric(suppressWarnings(logLik(f))), -o$value, tolerance = 1e-8, info = fixed)
    # SE：精確的對數概似在外層尺度（log SD）的曲率
    H <- optimHess(c(o$par[1L], log(o$par[2:3])), \(q) -ll(c(q[1L], exp(q[2:3])), fixed))
    expect_equal(unname(f$se), sqrt(diag(solve(H))), tolerance = 1e-3, info = fixed)
  }
})

test_that("ELBO of a 2PL with fixed persons is a lower bound close to the maximum likelihood fit", {
  skip_if_no_torch()
  set.seed(3)
  N <- 300L
  J <- 6L
  a <- c(0.8, 1.4, 1.2, 0.9, 1.1, 1.3)
  b <- seq(-1, 1, length.out = J)
  th <- rnorm(N, 0.3, 1)
  d <- list(N = N, J = J, p = rep(seq_len(N), J), i = rep(seq_len(J), each = N), v = ifelse(seq_len(N) <= 60L, th, NA))
  d$y <- rbinom(N * J, 1, plogis(a[d$i] * (th[d$p] - b[d$i])))
  m <- he_model(quote({
    m ~ normal(0, 1)
    s ~ half_normal(2)
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    th ~ normal(m, s, dim = N) |> fix(v)
    y ~ bernoulli(logit = a[i] * (th[p] - b[i]), observed = TRUE)
  }))
  f <- he_fit(m, d, method = "elbo")
  g <- he_fit(m, d, method = "mml")
  gap <- as.numeric(logLik(g)) - as.numeric(suppressWarnings(logLik(f)))
  expect_gt(gap, 0)
  expect_lt(gap, 2)
  expect_lt(max(abs(lumos::lumos_pack(f$par) - lumos::lumos_pack(g$par)) / g$se), 0.25)
})

test_that("ELBO that finds no estimates says why and what to do", {
  skip_if_no_torch()
  local_mocked_bindings(lumos_fit = function(...) stop("lumos: the outer optimizer ended at a point where the objective cannot be evaluated: the objective is NaN. It could not be evaluated at the starting values either: give other starting values"))
  expect_error(jaba_run_fit(list(spec = list(embedding = "learned", objective = "elbo")), list()),
    "method = \"elbo\" found no estimates (the outer optimizer ended at a point where the objective cannot be evaluated: the objective is NaN). Give starting values (`inits`), for example the estimates of method = \"mml\", or use method = \"mml\"",
    fixed = TRUE)
})

# 標記過的模式不能加 fix()，拿掉標記時 MAP 的預設（避免邊界的項、floating 先驗）不能跟著消失
test_that("an integrated variable with fix() gets the MAP defaults of a marked one, and the fit says so", {
  skip_if_no_torch()
  said <- function(e) vapply(testthat::capture_messages(e), as.character, "", USE.NAMES = FALSE)
  d <- he_means()
  mk <- function(prior) he_model(bquote({
    sg ~ half_normal(2)
    lam ~ .(prior)
    y ~ normal(lam[item], 1, observed = TRUE)
  }))
  m <- mk(quote(normal(0, sg, dim = J) |> fix(v)))
  top <- function(as, k) optimize(\(s) he_means_ll(d, s, as) + dnorm(s, 0, 2, log = TRUE) + k * log(s), c(0.01, 8), maximum = TRUE, tol = 1e-10)$maximum
  line <- "jaba_fit: `lam` with fix() gets the MAP defaults of a variable marked quadrature() or laplace(): the boundary term for `sg` (boundary = FALSE leaves it out)\n"
  expect_true(line %in% said(f <- jaba_fit(m, d)))
  expect_equal(coef(f)[["sg"]], top(0, 1), tolerance = 1e-4)
  expect_identical(f$records$map$boundary_avoiding, "sg")
  expect_match(gsub("\\s+", " ", paste(capture.output(print(f)), collapse = " ")), "gets the MAP defaults of a variable marked", fixed = TRUE)
  expect_equal(coef(he_fit(mk(quote(normal(0, sg, dim = J) |> fix(v, as_data = TRUE))), d))[["sg"]], top(8, 1), tolerance = 1e-4)
  # 關掉，或不是 MAP：沒有這一項，也沒有這一行
  expect_false(any(grepl("MAP defaults", said(f0 <- jaba_fit(m, d, boundary = FALSE)))))
  expect_equal(coef(f0)[["sg"]], top(0, 0), tolerance = 1e-4)
  expect_false(any(grepl("MAP defaults", said(jaba_fit(m, d, method = "mml")))))
  # 不固定任何元素時和標記過的模式相同
  d$none <- rep(NA_real_, d$J)
  expect_equal(coef(he_fit(mk(quote(normal(0, sg, dim = J) |> fix(none))), d)), coef(he_fit(mk(quote(normal(0, sg, dim = J) |> quadrature())), d)),
    tolerance = 1e-4)
})

test_that("the floating slope prior is used when some persons are fixed, as with quadrature()", {
  skip_if_no_torch()
  set.seed(8)
  N <- 200L
  J <- 5L
  a <- c(0.6, 1, 1.4, 1.8, 1.1)
  th <- rnorm(N)
  d <- list(N = N, J = J, p = rep(seq_len(N), J), i = rep(seq_len(J), each = N), v = c(th[1:40], rep(NA, N - 40L)), zero = c(rep(0, 40L), rep(NA, N - 40L)))
  d$y <- rbinom(N * J, 1, plogis(a[d$i] * th[d$p]))
  mk <- function(sd, wrap) he_model(as.call(c(as.name("{"), if (is.name(sd)) quote(s ~ half_normal(2)), as.list(bquote({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    th ~ .(as.call(append(as.list(wrap), bquote(normal(0, .(sd), dim = N)), 1L)))
    y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
  }))[-1L])))
  # 先驗有未知的 SD 時才積掉；fixed = list(s = 1) 就是標準常態
  expect_match(testthat::capture_warnings(suppressMessages(jaba_fit(mk(1, quote(fix(v))), d, maxit = 3L))), "unknown SD, `s ~ half_normal(1)` and `th ~ normal(0, s, ",
    fixed = TRUE, all = FALSE)
  msg <- testthat::capture_messages(f <- jaba_fit(mk(quote(s), quote(fix(v))), d, fixed = list(s = 1)))
  expect_match(msg, "`th` with fix() gets the MAP defaults of a variable marked quadrature() or laplace(): the boundary term for `s` (boundary = FALSE leaves it out), the floating prior for `a` (slope_prior = \"model\" uses the prior in the model)",
    fixed = TRUE, all = FALSE)
  # 眾數：手算的對數概似加上 log a 的 floating 先驗
  hand <- function(la, b) {
    eta <- function(x) outer(x, exp(la)) - rep(b, each = length(x))
    Y <- matrix(d$y, N, J)
    x <- seq(-8, 8, length.out = 401)
    w <- dnorm(x) * (x[2L] - x[1L])
    lp <- function(e, y) rowSums(y * e - log1p(exp(e)))
    free <- vapply(41:N, \(k) log(sum(w * exp(lp(eta(x), matrix(Y[k, ], length(x), J, byrow = TRUE))))), 1)
    sum(lp(eta(th[1:40]), Y[1:40, ])) + sum(free) - 2 * sum((la - mean(la))^2) + sum(dnorm(b, 0, 2, log = TRUE))
  }
  o <- optim(c(log(a), rep(0, J)), \(q) -hand(q[1:J], q[J + 1:J]), method = "BFGS", control = list(reltol = 1e-12, maxit = 300))
  cf <- coef(f)
  expect_equal(unname(cf[sprintf("a[%d]", 1:J)]), exp(o$par[1:J]), tolerance = 2e-3)
  # 固定在 0 以外的人定下尺度，所以 SD 可以自由估計；全部固定在 0 時尺度沒有定下來
  expect_true(all(is.finite(coef(he_fit(mk(quote(s), quote(fix(v))), d)))))
  expect_error(he_fit(mk(quote(s), quote(fix(zero))), d), "the scale of `th` is not identified")
  # 全部是 NA：和標記過的標準常態相同
  d$none <- rep(NA_real_, N)
  expect_equal(coef(he_fit(mk(quote(s), quote(fix(none))), d, fixed = list(s = 1)))[-1L], coef(he_fit(mk(1, quote(quadrature())), d)), tolerance = 1e-5)
})

test_that("two slopes, one written as a and one as exp(la), each get the floating prior on their own scale", {
  skip_if_no_torch()
  m <- he_model(quote({
    a ~ lognormal(0, 0.5, dim = J)
    la ~ normal(0, 0.5, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(a[i] * th[p], 1, observed = TRUE)
    x ~ normal(exp(la[i]) * th[p], 1, observed = TRUE)
  }))
  o <- jaba_map_outer(m, FALSE, TRUE, "float")(c(a = "log", la = "identity"))
  E <- list(val = list(a = torch::torch_tensor(c(1, 2, 4)), la = torch::torch_tensor(c(-1, 0, 2))))
  got <- sort(vapply(o$extra, \(f) as.numeric(f(E)), 1))
  expect_equal(got, sort(c(-2 * sum((log(c(1, 2, 4)) - log(2))^2), -2 * sum((c(-1, 0, 2) - 1 / 3)^2))), tolerance = 1e-6)
})

# log 的積分：平均 0、SD s 的常態先驗，每個單位以 0 為中心的密格點
he_marg <- function(lj, s, g = seq(-9, 9, length.out = 2001L)) {
  v <- lj(g * s) + rep(dnorm(g, log = TRUE), each = nrow(lj(0)))
  k <- apply(v, 1L, max)
  k + log(rowSums(exp(v - k)) * (g[2L] - g[1L]))
}

test_that("poor starting values lead to the maximum, by quadrature and by the ELBO", {
  skip_if_no_torch()
  set.seed(202)
  N <- 80L
  p <- rep(1:N, each = 4L)
  x <- rnorm(length(p))
  u <- rnorm(N, 0, 0.8)
  y <- rpois(length(p), exp(0.3 + 0.5 * x + u[p]))
  d <- list(N = N, p = p, x = x, y = y, v = ifelse(1:N <= 20, u, NA))
  m <- he_model(quote({ m ~ normal(0, 5); b ~ normal(0, 5); s ~ half_normal(3); u ~ normal(0, s, dim = N) |> fix(v)
    y ~ poisson(exp(m + b * x + u[p]), observed = TRUE) }))
  hand <- function(q) {
    eta <- q[1L] + q[2L] * x
    hold <- p <= 20
    lj <- function(t) rowsum(outer(y[!hold], t) + y[!hold] * eta[!hold] - outer(exp(eta[!hold]), exp(t)) - lgamma(y[!hold] + 1), p[!hold])
    sum(dpois(y[hold], exp(eta + u[p])[hold], log = TRUE)) + sum(he_marg(lj, exp(q[3L])))
  }
  o <- he_hess_max(c(0.3, 0.5, -0.3), hand)
  for (st in list(list(m = -8), list(m = -20, b = 5, s = 20))) {
    f <- he_fit(m, d, method = "mml", inits = st)
    expect_identical(as.integer(f$convergence), 0L)
    expect_equal(as.numeric(logLik(f)), -o$value, tolerance = 1e-6)
    expect_equal(unname(coef(f)[c("m", "b", "s")]), c(o$par[1:2], exp(o$par[3L])), tolerance = 1e-3)
    g <- he_fit(m, d, method = "elbo", inits = st)
    gap <- -o$value - as.numeric(suppressWarnings(logLik(g)))
    expect_gt(gap, 0)
    expect_lt(gap, 1)
  }
  # 有次序的類別
  set.seed(11)
  N <- 120L
  p <- rep(1:N, each = 6L)
  x <- rnorm(length(p))
  u <- rnorm(N, 0, 1.2)
  y <- 1L + findInterval(0.5 * x + u[p] + rlogis(length(p)), c(-1, 0.2, 1.5))
  m <- he_model(quote({ k ~ ordered(normal(0, 5, dim = 3)); b ~ normal(0, 5); s ~ half_normal(3); u ~ normal(0, s, dim = N)
    y ~ ordered_logistic(b * x + u[p], k, observed = TRUE) }))
  hand <- function(q) {
    k <- c(-Inf, cumsum(c(q[1L], exp(q[2:3]))), Inf)
    sum(he_marg(\(t) rowsum(log(plogis(outer(k[y + 1L] - q[4L] * x, t, "-")) - plogis(outer(k[y] - q[4L] * x, t, "-"))), p), exp(q[5L])))
  }
  o <- he_hess_max(c(-1, 0.2, 0.2, 0.5, 0), hand)
  f <- he_fit(m, list(N = N, p = p, x = x, y = y), method = "mml", inits = list(k = c(-3.8, -0.9, -0.8), b = -0.68, s = 0.04))
  expect_identical(as.integer(f$convergence), 0L)
  expect_equal(as.numeric(logLik(f)), -o$value, tolerance = 1e-6)
  expect_equal(unname(coef(f)[c("b", "s")]), c(o$par[4L], exp(o$par[5L])), tolerance = 1e-3)
})

test_that("the integral check prints the log-likelihood of the whole fit and advice that works with fix()", {
  skip_if_no_torch()
  N <- 120L
  J <- 20L
  # slope：斜率越大，需要的點數越多
  make <- function(slope) {
    set.seed(909)
    th <- rnorm(N, 0, 3)
    b <- rnorm(J, 0, 2)
    p <- rep(1:N, J)
    i <- rep(1:J, each = N)
    list(N = N, J = J, p = p, i = i, v = ifelse(1:N <= 40, th, NA), y = rbinom(N * J, 1, plogis(slope * (th[p] - b[i]))))
  }
  m <- he_model(quote({ s ~ half_normal(3); a ~ lognormal(1, 0.5, dim = J); b ~ normal(0, 2, dim = J); t ~ normal(0, s, dim = N) |> fix(v)
    y ~ bernoulli(logit = a[i] * (t[p] - b[i]), observed = TRUE) }))
  hand <- function(d, cf) {
    sgn <- 2 * t(matrix(d$y, N, J)) - 1
    a <- cf[sprintf("a[%d]", 1:J)]
    b <- cf[sprintf("b[%d]", 1:J)]
    lj <- function(at) vapply(at, \(z) colSums(plogis(sgn[, 41:N] * (a * (z - b)), log.p = TRUE)), numeric(N - 40L))
    sum(plogis(sgn[, 1:40] * (a * (rep(d$v[1:40], each = J) - b)), log.p = TRUE)) + sum(he_marg(lj, cf[["s"]], seq(-9, 9, length.out = 6001L)))
  }
  number <- function(txt, before) as.numeric(sub(paste0(".*", before, " (-[0-9.]+).*"), "\\1", txt))
  # 印兩位小數
  same <- function(a, b) expect_lt(abs(a - b), 0.0051)
  d <- make(3)
  for (me in c("mml", "map")) {
    w <- grep("is wrong at the estimates", testthat::capture_warnings(f <- suppressMessages(jaba_fit(m, d, method = me, slope_prior = "model", points = 5L))),
      value = TRUE)
    expect_length(w, 1L)
    same(number(w, "The log-likelihood is"), as.numeric(logLik(f)))
    same(number(w, "adaptive points and"), hand(d, coef(f)))
    expect_equal(f$records$dense_check$dense, hand(d, coef(f)), tolerance = 1e-6, info = me)
    expect_match(w, "Refit with more points (`points = 11` in jaba_fit()) until this warning is gone", fixed = TRUE)
  }
  # 預設的 10 點不夠：訊息裡是第一次擬合的兩個數字
  d <- make(6)
  msg <- grep("is not enough here", testthat::capture_messages(suppressWarnings(jaba_fit(m, d, slope_prior = "model"))), value = TRUE)
  expect_length(msg, 1L)
  f <- he_fit(m, d, slope_prior = "model", points = 10L)
  same(number(msg, "log-likelihood"), as.numeric(logLik(f)))
  same(number(msg, "fine grid"), hand(d, coef(f)))
})

test_that("ELBO with `fixed` equals the exact answer of a normal model", {
  skip_if_no_torch()
  set.seed(6)
  N <- 50L
  u <- rnorm(N)
  p <- rep(1:N, each = 4L)
  d <- list(N = N, p = p, y = 0.5 + u[p] + rnorm(4L * N, 0, 0.7), v = ifelse(1:N <= 15, u, NA))
  m <- he_model(quote({ m ~ normal(0, 5); s ~ half_normal(1); e ~ half_normal(2); u ~ normal(0, s, dim = N) |> fix(v)
    y ~ normal(m + u[p], e, observed = TRUE) }))
  o <- he_hess_max(c(0.5, -0.3), \(q) if (abs(q[2L]) > 4) -1e10 else sum(vapply(1:N, \(i) he_dmvn(d$y[p == i], rep(q[1L] + if (i <= 15) u[i] else 0, 4L),
    diag(exp(2 * q[2L]), 4L) + if (i <= 15) 0 else 1), 1)))
  f <- he_fit(m, d, method = "elbo", fixed = list(s = 1))
  expect_equal(unname(coef(f)[c("m", "s", "e")]), c(o$par[1L], 1, exp(o$par[2L])), tolerance = 1e-4)
  expect_equal(as.numeric(suppressWarnings(logLik(f))), -o$value, tolerance = 1e-8)
  expect_identical(attr(suppressWarnings(logLik(f)), "df"), 2L)
  expect_error(jaba_fit(m, d, method = "iwvi", fixed = list(s = 1)), "`fixed` cannot be used with method = \"iwvi\". Use method = \"mml\"", fixed = TRUE)
})

test_that("ELBO and IWVI say what to do for models they do not take", {
  skip_if_no_torch()
  set.seed(7)
  N <- 40L
  d <- list(N = N, R = 6L, p = rep(1:N, 6), r = rep(1:6, each = N), v = c(rnorm(10), rep(NA, 30)), all = rnorm(N), y = rnorm(6 * N))
  mk <- function(u, w) he_model(bquote({ s ~ half_normal(2); q ~ half_normal(2); m ~ normal(0, 2); u ~ .(u); w ~ .(w); y ~ normal(m + u[p] + w[r], 1, observed = TRUE) }))
  for (me in c("elbo", "iwvi")) {
    fail <- function(m) expect_error(suppressWarnings(jaba_fit(m, d, method = me)))
    expect_match(conditionMessage(fail(mk(quote(normal(0, s, dim = N) |> fix(v)), quote(normal(0, q, dim = R))))),
      paste0("method = \"", me, "\" needs latent variables that belong to one unit each.*The units share `w`. Use method = \"map\" or \"mml\"$"))
    one <- function(u) he_model(bquote({ s ~ half_normal(2); m ~ normal(0, 2); u ~ .(u); y ~ normal(m + u[p], s, observed = TRUE) }))
    expect_match(conditionMessage(fail(one(quote(normal(0, 1, dim = N) |> fix(all))))), "integrated out, and this model has none. Use method = \"map\" or \"mml\"$")
    expect_match(conditionMessage(fail(one(quote(normal(0, 1, dim = N) |> fix(v))))),
      "If `u` is a latent variable, give its prior an unknown SD, `s ~ half_normal(1)` and `u ~ normal(0, s, dim = ...) |> fix(...)`", fixed = TRUE)
  }
})
