# Tests for gvaq() (1D-GH + full Cholesky + Schur SE) and amvi() (MLP encoder + 1D-GH + Schur SE)

test_that("gvaq() and amvi() recover 2D correlated MGRM cleanly with finite Schur SEs", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(909)
  N <- 120L; J <- 8L; K <- 2L; R1 <- 2L
  dim_of <- rep(1:2, each = 4L)
  a_t <- seq(0.8, 1.5, length.out = J)
  k_t <- cbind(rep(-0.7, J), rep(0.7, J))
  S <- matrix(c(1, 0.6, 0.6, 1), 2, 2)
  th <- matrix(rnorm(N * K), N, K) %*% chol(S)
  eta <- sweep(th[, dim_of], 2, a_t, "*")
  u <- matrix(runif(N * J), N, J)
  Y <- matrix(1L, N, J)
  for (r in 1:2) Y <- Y + as.integer(u < plogis(sweep(eta, 2, k_t[, r], "-")))

  m <- jaba.ir::jaba_model({
    a     ~ lognormal(0, 1, dim = J)
    k     ~ ordered(normal(0, 3, dim = c(J, R1)), axis = 2)
    Rm    ~ lkj_corr(2, dim = K)
    theta ~ quadrature(multi_normal(zero, cov = Rm, dim = N))
    y     ~ ordered_logistic(a[item] * theta[person, dimn[item]], k[item, ], observed = TRUE)
  })
  dat <- list(
    y = as.integer(t(Y)), person = rep(seq_len(N), each = J), item = rep(seq_len(J), N),
    dimn = dim_of, N = N, J = J, K = K, R1 = R1, zero = c(0, 0)
  )
  g <- jaba.ir::jaba_graph(m, dat)

  fg <- jaba.ir::fit(g, gvaq(points = 15L, maxiter = 150L, S = 200L, seed = 909L))
  fa <- jaba.ir::fit(g, amvi(points = 15L, hidden = 32L, steps = 200L, batch = 120L, polish = 25L, S = 200L, seed = 909L))

  expect_true(fg$converged)
  expect_true(fa$converged)
  expect_equal(fg$diagnostics$se_method, "schur")
  expect_equal(fa$diagnostics$se_method, "schur")
  expect_true(all(is.finite(sqrt(diag(vcov(fg))))))
  expect_true(all(is.finite(sqrt(diag(vcov(fa))))))
  # gvaq and amvi should converge to essentially the same ELBO and parameters
  expect_lt(abs(fg$log_lik - fa$log_lik), 2.0)
  a_nm <- sprintf("a[%d]", seq_len(J))
  expect_gt(cor(coef(fg)[a_nm], coef(fa)[a_nm]), 0.99)
  expect_gt(unname(coef(fg)["Rm[2,1]"]), 0.2)
  expect_gt(unname(coef(fa)["Rm[2,1]"]), 0.2)
})

test_that("torch_solver() dynamically loads and runs an external Python plugin file", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(910)
  N <- 80L; J <- 6L
  th <- rnorm(N)
  b_t <- seq(-0.8, 0.8, length.out = J)
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  y <- rbinom(N * J, 1L, plogis(th[p] - b_t[i]))
  m <- jaba.ir::jaba_model({
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y     ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.ir::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |>
    jaba.ir::integrate_out(theta)

  py_plugin <- tempfile(fileext = ".py")
  on.exit(unlink(py_plugin), add = TRUE)
  writeLines(c(
    "from jaba_py.engine import register_solver, solve_gvaq",
    "@register_solver('ext_custom_gvaq')",
    "def solve_ext_custom_gvaq(eng, custom_tag='ok', **kwargs):",
    "    res = solve_gvaq(eng, **kwargs)",
    "    res.diagnostics['custom_tag'] = str(custom_tag)",
    "    return res"
  ), py_plugin)

  f_ext <- jaba.ir::fit(
    g,
    torch_solver("ext_custom_gvaq", file = py_plugin, points = 11L, maxiter = 100L,
                 S = 200L, seed = 910L, custom_tag = "plugin_verified")
  )
  expect_true(f_ext$converged)
  expect_equal(f_ext$diagnostics$custom_tag, "plugin_verified")
  expect_gt(cor(coef(f_ext), b_t), 0.85)
  expect_true(all(is.finite(sqrt(diag(vcov(f_ext))))))

  # User-friendly plugin workflow: zero-underscore template + register_torch_solver + list_torch_solvers
  tpl_path <- tempfile(fileext = ".py")
  on.exit(unlink(tpl_path), add = TRUE)
  use_torch_solver_template(tpl_path, name = "tpl_gvaq")
  tpl_src <- paste(readLines(tpl_path), collapse = "\n")
  expect_false(grepl("eng\\._", tpl_src))

  tpl_fn <- register_torch_solver("tpl_gvaq", file = tpl_path, gh_points = 11L)
  expect_true("tpl_gvaq" %in% list_torch_solvers())
  f_tpl <- jaba.ir::fit(g, tpl_fn(S = 150L, seed = 910L))
  expect_true(f_tpl$converged)
  expect_gte(f_tpl$diagnostics$maxiter_used, 400L)
  expect_gt(cor(coef(f_tpl), b_t), 0.85)
  expect_true(all(is.finite(sqrt(diag(vcov(f_tpl))))))

  # Adaptive gvaq() default maxiter + hit_maxiter warning on tiny cap
  f_auto <- jaba.ir::fit(g, gvaq(points = 11L, S = 100L, seed = 910L))
  expect_true(f_auto$converged)
  expect_gte(f_auto$diagnostics$maxiter_used, 400L)
  expect_warning(
    jaba.ir::fit(g, gvaq(points = 11L, maxiter = 1L, S = 50L, seed = 910L)),
    "reached maxiter = 1"
  )

  # Typo in plugin argument triggers a clear warning
  expect_warning(
    jaba.ir::fit(g, tpl_fn(S = 50L, seed = 910L, gh_point_typo = 9L)),
    "Unknown argument\\(s\\) ignored by solver 'tpl_gvaq'.*gh_point_typo"
  )

  # Runtime error inside plugin surfaces Python file/line traceback automatically
  bad_plugin <- tempfile(fileext = ".py")
  on.exit(unlink(bad_plugin), add = TRUE)
  writeLines(c(
    "from jaba_py.plugin import solver",
    "@solver('broken_demo')",
    "def solve_broken(eng, **_):",
    "    raise ValueError('intentional plugin failure')"
  ), bad_plugin)
  expect_error(
    jaba.ir::fit(g, torch_solver("broken_demo", file = bad_plugin)),
    "Traceback.*intentional plugin failure"
  )
})
