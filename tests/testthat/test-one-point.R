# variational(parameters = "point", prior = FALSE): the same likelihood as ecm(objective = "ml"), and natural gradient variational(theta = "normal", K = 1) in ten dimensions

two_pl <- function(N = 400, J = 6) {
  set.seed(1)
  a <- seq(0.8, 1.6, length.out = J)
  b <- seq(-1, 1, length.out = J)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(a[d$i] * rnorm(N)[d$p] - b[d$i]))
  d
}

m_2pl <- jaba.graph::jaba_model({
  a ~ lognormal(0, 1, dim = J)
  b ~ normal(0, 2, dim = J)
  th ~ normal(0, 1, dim = N)
  y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
})

m_1pl <- jaba.graph::jaba_model({
  a ~ lognormal(0, 1)
  b ~ normal(0, 2, dim = J)
  th ~ normal(0, 1, dim = N)
  y ~ bernoulli(logit = a * th[p] - b[i], observed = TRUE)
})

fit_with <- function(m, d, how) suppressMessages(jaba.graph::fit(jaba.graph::integrate_out(jaba.graph::jaba_graph(m, d), th), how))

test_that("variational(parameters = 'point', prior = FALSE) gives the maximum of the likelihood, and the tools for it work", {
  skip_if_no_jaba_py()
  d <- two_pl()
  f <- fit_with(m_2pl, d, variational(parameters = "point", prior = FALSE))
  r <- fit_with(m_1pl, d, variational(parameters = "point", prior = FALSE))
  expect_true(f$converged)
  ll <- logLik(f)
  expect_equal(attr(ll, "df"), 12)
  expect_equal(AIC(f), -2 * as.numeric(ll) + 24)
  expect_s3_class(anova(r, f), "data.frame")
  skip_if_not_installed("jaba.rcpp")
  e <- fit_with(m_2pl, d, jaba.rcpp::ecm(objective = "ml"))
  expect_equal(as.numeric(ll), as.numeric(logLik(e)), tolerance = 1e-7)
  expect_equal(coef(f), coef(e)[names(coef(f))], tolerance = 1e-3)
  expect_equal(sqrt(diag(vcov(f))), sqrt(diag(vcov(e)))[names(coef(f))], tolerance = 1e-3)
})

test_that("variational(parameters = 'point', prior = FALSE) refuses a hierarchical prior", {
  skip_if_no_jaba_py()
  m <- jaba.graph::jaba_model({
    tau ~ half_normal(1)
    b ~ normal(0, tau, dim = J)
    th ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  })
  expect_error(fit_with(m, two_pl(), variational(parameters = "point", prior = FALSE)), "does not say how to treat `b`.*integrate_out\\(th, b\\), variational\\(\\)")
})

test_that("variational(theta = 'normal', K = 1) works with ten latent dimensions", {
  skip_if_no_jaba_py()
  set.seed(3)
  D <- 10
  N <- 500
  J <- 50
  dm <- rep(1:D, each = 5)
  a <- rep(c(1, 1.25, 1.5, 1.75, 2), D)
  b <- rep(c(-1, 0, 1, 0.5, -0.5), D)
  R <- matrix(0.5, D, D) + 0.5 * diag(D)
  th <- matrix(rnorm(N * D), N) %*% chol(R)
  d <- list(N = N, J = J, D = D, dm = dm, m0 = rep(0, D), p = rep(1:N, J), i = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(a[d$i] * th[cbind(d$p, dm[d$i])] - b[d$i]))
  m <- jaba.graph::jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 3, dim = J)
    R ~ lkj_corr(1, dim = D)
    th ~ multi_normal(m0, R, dim = N)
    y ~ bernoulli(logit = a[i] * th[p, dm[i]] - b[i], observed = TRUE)
  })
  f <- fit_with(m, d, variational(theta = "normal", K = 1, rule = "gh", seed = 1))
  expect_true(f$converged)
  est <- coef(f)
  expect_lt(abs(mean(est[sprintf("a[%d]", 1:J)] / a) - 1), 0.06)
  expect_gt(cor(est[sprintf("b[%d]", 1:J)], b), 0.95)
})
