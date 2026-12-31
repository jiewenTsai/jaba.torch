# Defects that used to converge silently to a wrong posterior (numerics are tested in pyjaba).

rasch_hier <- function() {
  set.seed(5)
  N <- 100L; J <- 10L
  d <- jaba.graph::jaba_data(matrix(rbinom(N * J, 1L, plogis(outer(rnorm(N), 0.3 + 0.15 * rnorm(J), "-"))), N, J))
  m <- jaba.graph::jaba_model({
    mu_b ~ normal(0, 2)
    tau_b ~ half_normal(1)
    b ~ normal(mu_b, tau_b, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  })
  jaba.graph::integrate_out(jaba.graph::jaba_graph(m, d), b)
}

test_that("hyperparameter draws are continuous, and a random effect is never one point", {
  skip_if_not(jaba.torch::jaba_py_available())
  g <- rasch_hier()
  f <- jaba.graph::fit(g, variational(draws = 1000L, seed = 1L))
  expect_gt(length(unique(f$draws[, "tau_b"])), 500L)
  expect_true(suppressMessages(jaba.graph::fit(g, variational(theta = "normal", seed = 1L)))$converged)  # the scale is one point, b is not
  expect_error(jaba.graph::fit(g, variational(theta = "normal", K = 1L, seed = 1L)), "no random effects")
  expect_error(jaba.graph::fit(g, variational(theta = "normal", amortized = TRUE, seed = 1L)), "does not use `amortized`")
})

test_that("a zero-mean slope prior does not stop at the saddle", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(4)
  N <- 250L; J <- 8L
  d <- jaba.graph::jaba_data(matrix(rbinom(N * J, 1L, plogis(outer(rnorm(N), exp(rnorm(J, 0, 0.3))))), N, J))
  g <- jaba.graph::jaba_graph(jaba.graph::jaba_model({
    a ~ normal(0, 1, dim = J)
    b ~ normal(0, 1.5, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
  }), d)
  f <- jaba.graph::fit(g, variational(draws = 500L, seed = 1L))
  expect_true(f$converged)
  expect_lt(max(f$sd), 1)
})
