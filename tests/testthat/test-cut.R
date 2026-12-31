# cut_from(): two fits in a row
cut_case <- function() {
  set.seed(4)
  N <- 200L; J <- 6L
  th <- rnorm(N)
  d <- jaba.graph::jaba_data(matrix(rbinom(N * J, 1, plogis(outer(th, seq(-1, 1, length.out = J), "-"))), N))
  d$t <- rnorm(N * J, 2 - 0.6 * th[d$person] + 0.4 * c(1, -1)[d$item %% 2 + 1] * th[d$person]^2, 1)
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    k ~ normal(0, 2)
    l ~ normal(0, 2)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
    t ~ normal(k + l * theta[person], 1) |> manifest()
  })
  list(model = m, data = d)
}

test_that("the cut item parameters are those of the model without the second outcome", {
  skip_if_not(jaba_py_available())
  x <- cut_case()
  alone <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
  })
  one <- suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(alone, x$data), variational(seed = 1)))
  cut <- suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(x$model, x$data) |> jaba.graph::cut_from(b, t), variational(seed = 1, cut_points = 3)))
  b <- paste0("b[", 1:6, "]")
  expect_equal(coef(cut)[b], coef(one)[b])
  expect_equal(diag(vcov(cut))[b], diag(vcov(one))[b], tolerance = 1e-6)
  expect_setequal(names(coef(cut)), c(b, "k", "l"))
  expect_output(print(cut), "Two fits, not the posterior")
  expect_error(logLik(cut), "without `t`|not the likelihood")
})

test_that("a cut latent variable does not learn from the second outcome", {
  skip_if_not(jaba_py_available())
  x <- cut_case()
  g <- jaba.graph::jaba_graph(x$model, x$data)
  whole <- suppressMessages(jaba.graph::fit(g, variational(seed = 1)))
  cut <- suppressMessages(jaba.graph::fit(jaba.graph::undo(g, theta) |> jaba.graph::cut_from(theta, t), variational(seed = 1, cut_points = 4)))
  expect_lt(abs(coef(cut)[["l"]]), abs(coef(whole)[["l"]]) - 0.05)
})

test_that("a cut that leaves nothing to learn from stops", {
  skip_if_not(jaba_py_available())
  x <- cut_case()
  g <- jaba.graph::jaba_graph(x$model, x$data)
  expect_error(jaba.graph::fit(g |> jaba.graph::cut_from(l, t), variational(seed = 1)), "nothing to cut")
  expect_error(jaba.graph::fit(g |> jaba.graph::cut_from(b, t), variational(parameters = "point")), "needs distributions")
})
