# 任務 Z7（lab/jaba_torch/eng_Z7.md）：單一 ELGM 樣板。對照答案是 D1 的 torch_laplace_obj()（同一個 Laplace 近似）；
# AGHQ 對照 stats::integrate()；每單位分數對照數值微分
elgm_pair <- function(m, p = m$obj$par) {
  list(d1 = torch_laplace_obj(m, p, n_chunk = 1L), el = torch_elgm_obj(m, p))
}
expect_same_lap <- function(m) {
  o <- elgm_pair(m)
  p2 <- 1.01 * m$obj$par + 0.01
  f1 <- o$d1$with_tol(1e-12, o$d1$fn(p2))
  f2 <- o$el$with_tol(1e-12, o$el$fn(p2))
  expect_lt(abs(f1 - f2) / max(1, abs(f1)), 1e-11)
  g1 <- o$d1$with_tol(1e-12, as.numeric(o$d1$gr(p2)))
  g2 <- o$el$with_tol(1e-12, as.numeric(o$el$gr(p2)))
  expect_lt(max(abs(g1 - g2)) / max(1, abs(g1)), 1e-9)
  invisible(o)
}

test_that("the template gives the same Laplace value and gradient as the general torch path", {
  skip_if_no_torch()
  set.seed(7)
  n <- 60
  J <- 4
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  # 2PL
  yb <- rbinom(nrow(g), 1, plogis(1.1 * th[g$person] - 0.2))
  m2 <- jaba(jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  }), data = list(y = yb, person = g$person, item = g$item, n = n, J = J))
  expect_same_lap(m2)
  # 兩因素 CFA（結構路徑）
  e2 <- 0.4 * th + rnorm(n)
  f1 <- c(1, 1, 0, 0)
  yc <- f1[g$item] * th[g$person] + (1 - f1[g$item]) * e2[g$person] + rnorm(nrow(g), 0, 0.6)
  mc <- jaba(jaba_model({
    nu ~ normal(0, 10, dim = J)
    lambda ~ normal(0, 10, dim = J)
    sigma ~ half_normal(10, dim = J)
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[item] + lambda[item] * (f1[item] * eta1[person] + f2[item] * eta2[person]), sigma[item])
  }), data = list(y = yc, person = g$person, item = g$item, f1 = f1, f2 = 1 - f1, n = n, J = J))
  expect_same_lap(mc)
  # 二項加隨機斜率（列層級負荷乘數 A = x）
  ng <- 30
  x <- rnorm(ng * 5)
  grp <- rep(seq_len(ng), each = 5)
  u0 <- rnorm(ng, 0, 0.5)
  u1 <- rnorm(ng, 0, 0.3)
  size <- rep(6, length(x))
  r <- rbinom(length(x), size, plogis(-0.3 + 0.5 * x + u0[grp] + u1[grp] * x))
  mb <- jaba(jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s0 ~ half_normal(2)
    s1 ~ half_normal(2)
    v0 ~ normal(0, s0, dim = ng) |> laplace()
    v1 ~ normal(0, s1, dim = ng) |> laplace()
    r ~ binomial(size, logit = b0 + b1 * x + v0[grp] + v1[grp] * x)
  }), data = list(r = r, size = size, x = x, grp = grp, ng = ng))
  expect_same_lap(mb)
})

test_that("GRM (cumulative logit) matches, and the per-unit scores are the parameter-replication gradients", {
  skip_if_no_torch()
  set.seed(8)
  n <- 50
  J <- 3
  K <- 4
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  ct <- t(apply(matrix(rnorm(J * (K - 1)), J), 1, sort))
  yo <- vapply(seq_len(nrow(g)), \(r) sample.int(K, 1, prob = diff(c(0, plogis(ct[g$item[r], ] - th[g$person[r]]), 1))),
    integer(1))
  m <- suppressMessages(jaba(jaba_model({
    cut ~ normal(0, 3, dim = c(J, 3))
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ ordered_logistic(theta[person], cut[item, ])
  }), data = list(y = (K + 1L) - yo, person = g$person, item = g$item, n = n, J = J), inits = list(cut = ct)))
  o <- expect_same_lap(m)
  el <- o$el
  p <- m$obj$par + 0.02
  sc <- el$with_tol(1e-12, el$scores(p))
  expect_equal(dim(sc), c(n, length(p)))
  expect_lt(max(abs(colSums(sc) - el$with_tol(1e-12, as.numeric(el$gr(p))))), 1e-9)
  # 數值微分：第 1 個單位對第 1、2 個參數
  h <- 1e-5
  for (j in 1:2) {
    e <- replace(numeric(length(p)), j, h)
    num <- (el$with_tol(1e-12, el$unit_values(p + e))[1] - el$with_tol(1e-12, el$unit_values(p - e))[1]) / (2 * h)
    expect_lt(abs(num - sc[1, j]) / max(1, abs(sc[1, j])), 1e-6)
  }
})

test_that("AGHQ: one point is Laplace, a linear Gaussian model is exact, 2PL matches integrate()", {
  skip_if_no_torch()
  set.seed(9)
  n <- 20
  J <- 5
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  yb <- rbinom(nrow(g), 1, plogis(th[g$person]))
  m <- jaba(jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  }), data = list(y = yb, person = g$person, item = g$item, n = n, J = J))
  p <- m$obj$par + 0.05
  o1 <- torch_elgm_obj(m, p)
  q1 <- torch_elgm_obj(m, p, quad_points = 1L, check = FALSE)
  q30 <- torch_elgm_obj(m, p, quad_points = 30L, check = FALSE)
  expect_lt(abs(o1$with_tol(1e-12, o1$fn(p)) - q1$with_tol(1e-12, q1$fn(p))), 1e-12 * abs(o1$fn(p)))
  a <- p[names(p) == "a"]
  dd <- p[names(p) == "d"]
  ref <- vapply(seq_len(n), \(u) {
    rows <- g$person == u
    f <- function(t) vapply(t, \(ti) exp(sum(dbinom(yb[rows], 1, plogis(a[g$item[rows]] * ti + dd[g$item[rows]]), log = TRUE)) +
      dnorm(ti, log = TRUE)), 0)
    -log(stats::integrate(f, -Inf, Inf, rel.tol = 1e-12)$value)
  }, 0)
  expect_lt(max(abs(q30$unit_values(p) - ref)), 1e-8)
  # 線性高斯：Laplace 是精確的，任何點數都一樣
  yc <- th[g$person] + rnorm(nrow(g), 0, 0.5)
  mc <- jaba(jaba_model({
    nu ~ normal(0, 10, dim = J)
    sigma ~ half_normal(10)
    eta ~ normal(0, 1, dim = n) |> laplace()
    y ~ normal(nu[item] + eta[person], sigma)
  }), data = list(y = yc, person = g$person, item = g$item, n = n, J = J))
  pc <- mc$obj$par + 0.05
  v1 <- torch_elgm_obj(mc, pc, check = FALSE)$fn(pc)
  v7 <- torch_elgm_obj(mc, pc, quad_points = 7L, check = FALSE)
  expect_lt(abs(v1 - v7$fn(pc)) / abs(v1), 1e-10)
  # AGHQ 的梯度（autograd 路徑）對數值微分
  gq <- as.numeric(q30$gr(p))
  h <- 1e-5
  e <- replace(numeric(length(p)), 1, h)
  num <- (q30$fn(p + e) - q30$fn(p - e)) / (2 * h)
  expect_lt(abs(num - gq[1]) / max(1, abs(gq[1])), 1e-6)
})

test_that("control$torch$elgm uses the template in jaba_ml() and falls back to the general path when out of scope", {
  skip_if_no_torch()
  set.seed(10)
  dat <- list(y = rnorm(60), g = rep(1:12, 5), n_g = 12)
  m <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sigma ~ half_normal(2)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = n_g) |> laplace()
    y ~ normal(mu + u[g], sigma)
  }), dat)
  fe <- jaba_ml(m, control = list(laplace_engine = "torch", torch = list(elgm = TRUE)))
  fd <- jaba_ml(m, control = list(laplace_engine = "torch"))
  expect_s3_class(fe$model$obj, "jaba_torch_elgm")
  expect_lt(abs(fe$nll - fd$nll), 1e-8)
  expect_error(louis_control(list(torch = list(elgm = "yes"))), "TRUE or FALSE")
})
