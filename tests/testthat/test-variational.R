# variational(): one family for each layer, the former names, and the print in two ways

d_ways <- function(N = 300, J = 6) {
  set.seed(3)
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N))
  d$y <- rbinom(N * J, 1, plogis(seq(0.8, 1.6, length.out = J)[d$i] * rnorm(N)[d$p] - seq(-1, 1, length.out = J)[d$i]))
  d
}

g_ways <- function() {
  m <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = a[i] * th[p] - b[i], observed = TRUE)
  })
  jaba.graph::integrate_out(jaba.graph::jaba_graph(m, d_ways()), th)
}

test_that("the graph fills in the families, and the print shows both ways to read the fit", {
  skip_if_no_jaba_py()
  f <- jaba.graph::fit(g_ways(), variational(seed = 1))
  expect_equal(unlist(f$diagnostics[c("theta", "parameters", "hyper")], use.names = FALSE), c("exact", "normal", "exact"))
  out <- paste(capture.output(print(f)), collapse = "\n")
  expect_match(out, "bernoulli\\(y \\| th, a, b\\)")
  expect_match(out, "loss of 1,800 responses \\+ distance from the priors")
  expect_match(out, "th +300 units +all distributions \\([0-9]+ shared nodes\\)")
  expect_match(out, "converged, 0.00 sd from the optimum")
})

test_that("one point is the posterior mode of ecm(), and prior = FALSE the maximum of the likelihood", {
  skip_if_no_jaba_py()
  skip_if_not_installed("jaba.rcpp")
  for (o in c("map", "ml")) {
    f <- suppressMessages(jaba.graph::fit(g_ways(), variational(parameters = "point", prior = o == "map")))
    e <- suppressMessages(jaba.graph::fit(g_ways(), jaba.rcpp::ecm(objective = o)))
    expect_equal(coef(f), coef(e)[names(coef(f))], tolerance = 1e-4)
    expect_equal(sqrt(diag(vcov(f))), sqrt(diag(vcov(e)))[names(coef(f))], tolerance = 1e-3)
    expect_equal(as.numeric(logLik(f)), as.numeric(logLik(e)), tolerance = 1e-6)
  }
})

test_that("settings of another way, missing ways and former names stop with a clear message", {
  expect_error(cvb(), "now variational\\(\\)")
  expect_error(iwvi(K = 1), "variational\\(theta = \"normal\"\\)")
  expect_error(mml(), "prior = FALSE")
  expect_error(variational(theta = "point"), "`theta` is \"exact\" or \"normal\"")
  skip_if_no_jaba_py()
  expect_error(jaba.graph::fit(g_ways(), variational(K = 4)), "does not use `K`")
  expect_error(jaba.graph::fit(g_ways(), variational(theta = "normal", parameters = "normal", hyper = "point")), "no way with")
})
