# SHASH 的列與積分的變數；自己造基底的平滑曲線

test_that("SHASH response times with a speed variable give the marginal likelihood of a dense grid", {
  set.seed(3)
  N <- 60; J <- 5
  p <- rep(1:N, J); i <- rep(1:J, each = N)
  lt <- seq(3.5, 4.5, length.out = J)[i] - rnorm(N, 0, 0.3)[p] + 0.3 * sinh((asinh(rnorm(N * J)) + 0.5) / 0.9)
  m <- jaba_model({
    sz ~ half_normal(1); lam ~ normal(4, 2, dim = J); s ~ half_normal(1); nu ~ normal(0, 1); tau ~ lognormal(0, 0.5)
    zeta ~ normal(0, sz, dim = N) |> quadrature()
    lt ~ shash(lam[i] - zeta[p], s, nu, tau, observed = TRUE)
  })
  fit <- jaba_fit(m, list(lt = lt, p = p, i = i, N = N, J = J), threads = 1L)
  co <- coef(fit)
  g <- seq(-3, 3, length.out = 3001)
  L <- matrix(dnorm(g, 0, co[["sz"]], log = TRUE) + log(g[2] - g[1]), N, length(g), byrow = TRUE)
  for (k in seq_along(lt)) {
    v <- (lt[k] - co[[paste0("lam[", i[k], "]")]] + g) / co[["s"]]
    r <- co[["tau"]] * asinh(v) - co[["nu"]]
    L[p[k], ] <- L[p[k], ] + log(co[["tau"]]) + log(cosh(r)) - log(co[["s"]]) - 0.5 * log(2 * pi) - 0.5 * log1p(v^2) - sinh(r)^2 / 2
  }
  top <- apply(L, 1, max)
  expect_equal(as.numeric(logLik(fit)), sum(top + log(rowSums(exp(L - top)))), tolerance = 1e-4)
})

test_that("a P-spline in mixed model form is close to mgcv, and dense columns give no Laplace warning", {
  skip_if_not_installed("mgcv")
  set.seed(1)
  n <- 300; K <- 14
  x <- runif(n)
  B <- splines::splineDesign(seq(-3 / 11, 1 + 3 / 11, length.out = K + 4), x, ord = 4, outer.ok = TRUE)
  D <- diff(diag(K), differences = 2)
  Z <- B %*% t(D) %*% solve(tcrossprod(D))
  m <- jaba_model({
    b0 ~ normal(0, 10); b1 ~ normal(0, 10); tau ~ half_normal(5); s ~ half_normal(5)
    u ~ normal(0, tau, dim = K)
    y ~ normal(b0 + b1 * x + Z %*% u, s, observed = TRUE)
  })
  y <- sin(2 * pi * x) + rnorm(n, 0, 0.3)
  co <- coef(jaba_fit(m, list(y = y, x = x, Z = Z, K = K - 2), threads = 1L))
  curve <- co[["b0"]] + co[["b1"]] * x + drop(Z %*% co[paste0("u[", seq_len(K - 2), "]")])
  s <- mgcv::s
  ref <- mgcv::gam(y ~ s(x, bs = "ps", k = K, m = c(2, 2)), method = "REML")
  expect_lt(max(abs(curve - fitted(ref))), 0.03)
  m <- jaba_model({
    b0 ~ normal(0, 10); b1 ~ normal(0, 10); tau ~ half_normal(5)
    u ~ normal(0, tau, dim = K)
    y ~ bernoulli(logit = b0 + b1 * x + Z %*% u, observed = TRUE)
  })
  expect_no_warning(jaba_fit(m, list(y = rbinom(n, 1, plogis(2 * sin(2 * pi * x))), x = x, Z = Z, K = K - 2), threads = 1L), message = "Laplace")
})
