# Hierarchical priors as they are written in Stan or PyMC, without integrate_out()
fit_prior <- function(model, seed = 1) {
  skip_if_not(jaba_py_available())
  set.seed(11)
  y <- matrix(rbinom(300 * 8, 1, plogis(outer(rnorm(300), exp(rnorm(8, 0.1, 0.35))) - rep(rnorm(8), each = 300))), 300)
  suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(model, jaba.graph::jaba_data(y)), variational(seed = seed)))
}

test_that("a slope with a lognormal prior and its log with a normal prior are one model", {
  one <- fit_prior(jaba.graph::jaba_model({
    m ~ normal(0, 1)
    s ~ half_normal(1)
    a ~ lognormal(m, s, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
  }))
  two <- fit_prior(jaba.graph::jaba_model({
    m ~ normal(0, 1)
    s ~ half_normal(1)
    la ~ normal(m, s, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = exp(la[item]) * theta[person] - b[item]) |> manifest()
  }))
  expect_true(one$converged && two$converged)
  same <- c("m", "s", "b[1]", "b[8]")
  expect_equal(coef(one)[same], coef(two)[same], tolerance = 1e-4)
  expect_equal(as.numeric(logLik(one)), as.numeric(logLik(two)), tolerance = 1e-6)
})

test_that("centred and non-centred give the same answer", {
  one <- fit_prior(jaba.graph::jaba_model({
    s ~ half_normal(2)
    b ~ normal(0, s, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  }))
  two <- fit_prior(jaba.graph::jaba_model({
    s ~ half_normal(2)
    z ~ normal(0, 1, dim = J)
    b <- s * z
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  }))
  expect_lt(abs(coef(one)[["s"]] - coef(two)[["s"]]), 0.1 * sqrt(vcov(one)["s", "s"]))
})

test_that("the sd of nearly equal items is small: its nodes lie where the posterior is", {
  skip_if_not(jaba_py_available())
  set.seed(3)
  y <- matrix(rbinom(200 * 6, 1, 0.5), 200)
  m <- jaba.graph::jaba_model({
    tau ~ half_normal(1)
    b ~ normal(0, tau, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  })
  f <- suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(m, jaba.graph::jaba_data(y)), variational(seed = 1)))
  # 0.145 on a fine grid and with nuts(); it was 0.53 with nodes 4.6 times too far apart
  expect_equal(coef(f)[["tau"]], 0.145, tolerance = 0.15)
})

test_that("class probabilities of their own for each group: one dirichlet() prior with rows", {
  skip_if_not(jaba_py_available())
  set.seed(2)
  N <- 200L
  g <- rep(1:2, N / 2)
  z <- ifelse(g == 1, sample(3, N, TRUE, c(0.6, 0.3, 0.1)), sample(3, N, TRUE, c(0.1, 0.3, 0.6)))
  d <- list(y = rnorm(N * 4, c(-2, 0, 2)[rep(z, 4)], 0.7), person = rep(1:N, 4), N = N, g = g, al = c(1, 1, 1))
  m <- jaba.graph::jaba_model({
    p ~ dirichlet(al, dim = 2)
    m ~ normal(0, 3, dim = 3) |> ordered()
    z ~ categorical(p[g, ], dim = N) |> latent()
    y ~ normal(m[z[person]], 0.7) |> manifest()
  })
  f <- suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(m, d), variational(seed = 1)))
  # nuts(): 0.603 0.106 0.232 0.245 0.164 0.649
  expect_equal(unname(coef(f)[c("p[1,1]", "p[2,1]", "p[1,3]", "p[2,3]")]), c(0.603, 0.106, 0.164, 0.649), tolerance = 0.03)
  expect_equal(sum(coef(f)[c("p[1,1]", "p[1,2]", "p[1,3]")]), 1)
})

test_that("probabilities that do not sum to 1 are divided by their sum, as in ecm()", {
  skip_if_not(jaba_py_available())
  g <- jaba.graph::jaba_graph(jaba.graph::jaba_model({
    w ~ gamma(2, 1, dim = 3)
    y ~ categorical(w) |> manifest()
  }), list(y = rep(1:3, c(45, 40, 35))))
  f <- suppressMessages(jaba.graph::fit(g, variational(parameters = "point")))
  expect_lt(max(coef(f)), 3)  # it was 46, 41, 36: the likelihood grew with the size of w
  expect_equal(unname(coef(f) / sum(coef(f))), c(45, 40, 35) / 120, tolerance = 0.02)
})
