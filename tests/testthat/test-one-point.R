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

test_that("random effects keep a distribution when the other parameters are one point", {
  skip_if_no_jaba_py()
  set.seed(4)
  N <- 200; J <- 20
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(rnorm(N)[d$p] - rnorm(J, 0.3, 0.8)[d$i]))
  m <- jaba.graph::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(2)
    s ~ half_normal(2)
    b ~ normal(mu, tau, dim = J)
    th ~ normal(0, s, dim = N)
    y ~ bernoulli(logit = th[p] - b[i], observed = TRUE)
  })
  how <- variational(parameters = "point", prior = FALSE)
  expect_error(fit_with(m, d, how), "integrate_out\\(th, b\\), variational\\(parameters = \"point\", prior = FALSE\\)")
  f <- suppressMessages(jaba.graph::fit(jaba.graph::integrate_out(jaba.graph::jaba_graph(m, d), th, b), how))
  expect_true(f$converged)
  expect_equal(attr(logLik(f), "df"), 3)
  expect_match(paste(capture.output(print(f)), collapse = " "), "b: normal distributions")
  skip_if_not_installed("lme4")
  l <- lme4::glmer(y ~ 1 + (1 | p) + (1 | i), data = as.data.frame(d[c("y", "p", "i")]), family = binomial)
  v <- as.data.frame(lme4::VarCorr(l))
  expect_equal(unname(coef(f)[c("mu", "tau", "s")]), c(-lme4::fixef(l)[[1]], v$sdcor[v$grp == "i"], v$sdcor[v$grp == "p"]), tolerance = 0.03)
})

test_that("a family can be asked for one parameter", {
  skip_if_no_jaba_py()
  d <- two_pl()
  f <- fit_with(m_2pl, d, variational(parameters = c(b = "normal")))
  expect_equal(unlist(f$diagnostics$normal), "b")
  expect_true(f$converged)
  expect_error(variational(parameters = c(b = "exact")), "`parameters` is")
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

test_that("a Python that is not there stops, and what a plugin prints is seen", {
  expect_error(jaba_py_python("/no/such/python"), "there is no Python at /no/such/python", fixed = TRUE)
  skip_if_no_jaba_py()
  file <- tempfile(fileext = ".py")
  writeLines(c("from jaba_py.plugin import variational_objective", "@variational_objective('talks')", "def talks(ctx):",
    "    if ctx.n_units and not hasattr(ctx.eng, 'said'):", "        ctx.eng.said = True", "        print('units:', ctx.n_units)", "    return ctx.elbo_1d_gh()"), file)
  g <- jaba.graph::jaba_graph(jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  }), jaba.graph::jaba_data(matrix(rep(c(0, 1, 1, 0, 1), 24), 40)))
  expect_output(jaba.graph::fit(g, torch_solver("talks", file = file, seed = 1L)), "units: 40", fixed = TRUE)
})
