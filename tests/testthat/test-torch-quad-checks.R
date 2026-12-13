# integrate() 的求積檢查（2026-12-13 探測 D、G4、G8 與 40474ef 的多維索引）

test_that("2D integrate with a per-unit outcome indexed th[pid, k] matches hand Gauss-Hermite", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  set.seed(5)
  N <- 40L
  J <- 4L
  th <- matrix(rnorm(N * 2), N, 2)
  dim_i <- c(1L, 1L, 2L, 2L)
  Y <- matrix(rbinom(N * J, 1, plogis(th[, dim_i])), N, J)
  # 每人一列的結果；欄索引 k 長度剛好等於 n_unit
  k <- rep(1:2, length.out = N)
  z <- th[cbind(seq_len(N), k)] * 0.8 + rnorm(N, 0, 0.6)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, person = g$person, dd = dim_i[g$item], y = as.vector(Y), z = z, pid = seq_len(N), k = k,
    zero = c(0, 0), I2 = diag(2))
  m <- jaba_model({
    b1 ~ normal(0, 5)
    s ~ half_normal(3)
    th ~ multi_normal(zero, cov = I2, dim = N) |> integrate(points = 15)
    y ~ bernoulli(logit = th[person, dd])
    z ~ normal(b1 * th[pid, k], s)
  })
  q <- c(0.8, 0.6)
  gh <- statmod::gauss.quad.prob(31, "normal")
  G <- as.matrix(expand.grid(gh$nodes, gh$nodes))
  W <- as.vector(outer(gh$weights, gh$weights))
  A <- sapply(seq_len(nrow(G)), \(r) {
    eta <- matrix(G[r, dim_i], N, J, byrow = TRUE)
    rowSums(Y * plogis(eta, log.p = TRUE) + (1 - Y) * plogis(eta, log.p = TRUE, lower.tail = FALSE)) +
      dnorm(z, q[1] * G[r, k], q[2], log = TRUE)
  }) + matrix(log(W), N, nrow(G), byrow = TRUE)
  mx <- apply(A, 1, max)
  hand <- -sum(mx + log(rowSums(exp(A - mx))))
  ob <- as_objective(m, dat, bayes = FALSE)
  expect_lt(abs(ob$fn(q) - hand), 1e-5)
})

test_that("default integrate() rule is the product rule with default_quad_points(d)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(6)
  N <- 20L
  th <- matrix(rnorm(N * 3), N, 3)
  g <- expand.grid(person = seq_len(N), item = 1:3)
  dat <- list(N = N, person = g$person, dd = g$item, y = rbinom(nrow(g), 1, plogis(th[cbind(g$person, g$item)])),
    zero = rep(0, 3), I3 = diag(3))
  m <- jaba_model({
    b ~ normal(0, 3)
    th ~ multi_normal(zero, cov = I3, dim = N) |> integrate()
    y ~ bernoulli(logit = th[person, dd] - b)
  })
  ob <- suppressMessages(as_objective(m, dat, bayes = FALSE))
  expect_identical(ob$env$quad_info$rule, "product")
  expect_equal(ob$env$quad_info$points, default_quad_points(3))
  expect_equal(ob$env$quad_info$Q, default_quad_points(3)^3)
})

test_that("jaba_fit warns when the integrate() objective changes between q and 2q points", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  m2 <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 2)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  expect_warning(f2 <- jaba_fit(m2, dat, method = "ml"), "not stable at the estimate")
  expect_false(f2$quad_check$ok)
  expect_identical(f2$quad_check$q2, 4L)
  expect_equal(f2$quad_check$diff_q_fit, f2$quad_check$nll_q - f2$quad_check$nll_fit)
  expect_equal(f2$quad_check$diff_2q_q, f2$quad_check$nll_2q - f2$quad_check$nll_q)
  m10 <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f10 <- jaba_fit(m10, dat, method = "ml")
  expect_true(f10$quad_check$ok)
  expect_lt(abs(f10$quad_check$nll_q - f10$quad_check$nll_2q), 0.1)
})

test_that("jaba_check rejects a laplace() variable whose distribution depends on an integrate() variable", {
  skip_if_no_torch()
  dat <- list(y = c(1, 0, 1, 1, 0, 1), person = rep(1:3, 2), item = rep(1:2, each = 3), n = 3L, J = 2L)
  m <- jaba_model({
    b ~ normal(0, 3, dim = J)
    su ~ half_normal(2)
    theta ~ normal(0, 1, dim = n) |> integrate()
    u ~ normal(theta, su, dim = n) |> laplace()
    y ~ bernoulli(logit = u[person] - b[item])
  })
  expect_error(jaba_check(m, dat), "depends on `theta` \\(\\|> integrate\\(\\)\\)")
})

test_that("jaba_check gives no misleading spelling hint for a malformed pipe", {
  skip_if_no_torch()
  dat <- list(y = c(1, 0, 1), person = 1:3, n = 3L)
  expect_error(
    jaba_check(jaba_model({
      theta ~ normal(0, 1, dim = n) |> integrate() |> laplace()
      y ~ bernoulli(logit = theta[person])
    }), dat),
    "must be a distribution"
  )
  err <- tryCatch(jaba_check(jaba_model({
    theta ~ normal(0, 1, dim = n) |> integrate() |> laplace()
    y ~ bernoulli(logit = theta[person])
  }), dat), error = conditionMessage)
  expect_false(grepl("did you mean", err))
})
