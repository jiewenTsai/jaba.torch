test_that("custom plugin receives M directly and keeps its own default max_iter", {
  skip_if_not(jaba.torch::jaba_py_available())

  plugin_code <- c(
    "import numpy as np",
    "from jaba_py.plugin import solver, VariationalProblem",
    "",
    "@solver('probe_kwarg_plugin')",
    "def solve_probe(eng, max_iter=123, M=10, draws=20, seed=1):",
    "    # Must receive int default 123 (NOT injected None) and explicit M=42",
    "    max_iter_int = int(max_iter)",
    "    M_int = int(M)",
    "    prob = VariationalProblem(eng, seed=seed)",
    "    psi, phi = prob.init_tensors(requires_grad=False)",
    "    return prob.finish(",
    "        psi, phi, log_evidence=-1.0, converged=True, se='none', draws=int(draws),",
    "        diagnostics={'method': 'probe_kwarg_plugin', 'got_max_iter': max_iter_int, 'got_M': M_int},",
    "    )"
  )
  probe_fn <- jaba.torch::register_torch_solver("probe_kwarg_plugin", code = plugin_code)

  set.seed(1)
  N <- 15L
  J <- 4L
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  d$y <- rbinom(nrow(d), 1L, 0.5)
  m <- jaba.graph::jaba_model({
    theta ~ normal(0, 1, dim = N)
    b ~ normal(0, 1, dim = J)
    y ~ bernoulli(logit = theta[person] + b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, d) |> jaba.graph::integrate_out(theta)

  # Omit max_iter and pass explicit M = 42: must neither crash on int(None) nor swallow M!
  expect_no_warning(f <- jaba.graph::fit(g, probe_fn(M = 42L, draws = 20L, seed = 1L)))
  expect_equal(as.integer(f$diagnostics$got_max_iter), 123L)
  expect_equal(as.integer(f$diagnostics$got_M), 42L)
})

test_that("predict(type = 'theta') works on 2D latents and torch_solver('iwvi') uses schur SE", {
  skip_if_not(jaba.torch::jaba_py_available())

  set.seed(42)
  N <- 25L
  J <- 6L
  th_true <- cbind(rnorm(N), rnorm(N))
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  b_true <- seq(-0.8, 0.8, length.out = J)
  a1 <- ifelse(seq_len(J) <= 3L, 1.2, 0.0)
  a2 <- ifelse(seq_len(J) > 3L, 1.2, 0.0)
  eta <- a1[d$item] * th_true[d$person, 1L] + a2[d$item] * th_true[d$person, 2L] + b_true[d$item]
  d$y <- rbinom(nrow(d), 1L, plogis(eta))

  d_list <- list(person = d$person, item = d$item, y = d$y, N = N, J = J)
  m <- jaba.graph::jaba_model({
    R ~ lkj_corr(2, dim = 2)
    theta ~ multi_normal(c(0, 0), corr = R, sd = c(1, 1), dim = N)
    b ~ normal(0, 2, dim = J)
    y ~ bernoulli(logit = theta[person, 1] + theta[person, 2] + b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, d_list) |> jaba.graph::integrate_out(theta)

  # Calling built-in iwvi via torch_solver("iwvi") must resolve se = "auto" -> "schur"
  f <- jaba.graph::fit(g, jaba.torch::torch_solver("iwvi", K = 1L, rule = "gh", n_points = 7L, draws = 40L, seed = 1L))
  expect_identical(f$diagnostics$se_method, "schur")

  # Multi-column predict(type = "theta") must return a 2*N row data.frame, not crash
  pr <- stats::predict(f, type = "theta")
  expect_s3_class(pr, "data.frame")
  expect_equal(nrow(pr), N * 2L)
  expect_true(all(c("mean", "sd") %in% names(pr)))
  expect_equal(rownames(pr)[1L], "theta[1, 1]")
  expect_equal(rownames(pr)[N + 1L], "theta[1, 2]")
  expect_true(all(is.finite(pr$mean)))
  expect_true(all(is.finite(pr$sd)))
})

test_that("_vi_cond_coloring does not miscolor dense unindexed regression block X %*% beta", {
  skip_if_not(jaba.torch::jaba_py_available())

  set.seed(7)
  N <- 40L
  P <- 15L
  X <- matrix(rnorm(N * P), nrow = N, ncol = P)
  beta_true <- seq(-0.5, 0.5, length.out = P)
  theta_true <- rnorm(N, 0, 0.5)
  eta <- as.numeric(X %*% beta_true) + theta_true
  y <- rbinom(N, 1L, plogis(eta))
  d <- list(y = y, X = X, person = seq_len(N))

  m <- jaba.graph::jaba_model({
    theta ~ normal(0, 0.5, dim = N)
    beta ~ normal(0, 2, dim = P)
    y ~ bernoulli(logit = X %*% beta + theta[person], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, d) |> jaba.graph::integrate_out(theta)

  f <- jaba.graph::fit(g, jaba.torch::variational(theta = "normal", K = 1L, max_iter = 60L, se = "cond", draws = 40L, seed = 1L))
  # Must NOT collapse beta into 1 color (n_colors must be P = 15, not 1)
  expect_equal(as.integer(f$diagnostics$n_colors), P)
})
