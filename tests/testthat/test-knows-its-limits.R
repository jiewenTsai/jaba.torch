# A wrong answer must not look like a right one
test_that("a negative loading is found although all loadings start positive", {
  skip_if_not(jaba_py_available())
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    k ~ normal(0, 2)
    l ~ normal(0, 2)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
    t ~ normal(k + l * theta[person], 1) |> manifest()
  })
  for (s in c(2, 4, 5)) {  # l was 1.03, 0.80 and 0.68
    set.seed(s)
    N <- 200L; J <- 6L
    th <- rnorm(N)
    d <- jaba.graph::jaba_data(matrix(rbinom(N * J, 1, plogis(outer(th, seq(-1, 1, length.out = J), "-"))), N))
    d$t <- rnorm(N * J, 2 - 0.6 * th[d$person], 1)
    g <- jaba.graph::jaba_graph(m, d)
    for (how in list(variational(seed = 1), variational(parameters = "point"))) {
      l <- coef(suppressMessages(jaba.graph::fit(g, how)))[["l"]]
      expect_lt(l, -0.4)
    }
  }
})

test_that("a posterior far from normal comes with a warning that names the variables", {
  skip_if_not(jaba_py_available())
  set.seed(1)
  N <- 300L; J <- 5L
  y <- matrix(rbinom(N * J, 1, 0.2 + 0.8 * plogis(outer(rnorm(N), seq(-1, 1, length.out = J), "-"))), N)
  m <- jaba.graph::jaba_model({
    g ~ beta(5, 17, dim = J)
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(p = g[item] + (1 - g[item]) * plogis(a[item] * theta[person] - b[item])) |> manifest()
  })
  expect_warning(f <- suppressMessages(jaba.graph::fit(jaba.graph::jaba_graph(m, jaba.graph::jaba_data(y)), variational(seed = 1))), "far from normal")
  expect_true(f$diagnostics$mean_corrected)
})

test_that("a category that few chose: the centre and the width follow the posterior, whatever the seed", {
  skip_if_not(jaba_py_available())
  set.seed(9)
  N <- 200L; J <- 5L
  th <- rnorm(N)
  y <- matrix(findInterval(outer(th, rep(1, J)) + rlogis(N * J), c(-1, 1, 1.02)) + 1L, N)
  m <- jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    k ~ normal(0, 3, dim = c(J, 3)) |> ordered()
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ ordered_logistic(a[item] * theta[person], k[item, ]) |> manifest()
  })
  g <- jaba.graph::jaba_graph(m, jaba.graph::jaba_data(y))
  one <- suppressMessages(suppressWarnings(jaba.graph::fit(g, variational(seed = 1, draws = 20000))))
  two <- suppressMessages(suppressWarnings(jaba.graph::fit(g, variational(seed = 2, draws = 20000))))
  expect_true(one$diagnostics$mean_corrected)
  expect_lt(max(abs(coef(one) - coef(two)) / sqrt(diag(vcov(one)))), 0.05)
})
