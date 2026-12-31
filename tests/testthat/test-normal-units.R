# variational(theta = "normal") with one point and quadrature (1D-GH + full Cholesky + Schur SE), with free or amortized q (MLP encoder); plugins

test_that("variational(theta = 'normal', K = 1, rule = 'gh') and variational(theta = 'normal', amortized = TRUE) recover 2D correlated MGRM cleanly with finite Schur SEs", {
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

  m <- jaba.graph::jaba_model({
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
  g <- jaba.graph::jaba_graph(m, dat)

  fg <- jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 15L, draws = 200L, seed = 909L))
  fa <- jaba.graph::fit(g, variational(theta = "normal", amortized = TRUE, n_points = 15L, hidden = 32L, max_iter = 200L, batch_size = 120L, polish = 25L, draws = 200L, seed = 909L))

  expect_true(fg$converged)
  expect_true(fa$converged)
  expect_equal(fg$diagnostics$se_method, "schur")
  expect_equal(fa$diagnostics$se_method, "schur")
  expect_true(all(is.finite(sqrt(diag(vcov(fg))))))
  expect_true(all(is.finite(sqrt(diag(vcov(fa))))))
  # free and amortized q should converge to essentially the same ELBO and parameters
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
  m <- jaba.graph::jaba_model({
    b     ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y     ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |>
    jaba.graph::integrate_out(theta)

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

  f_ext <- jaba.graph::fit(
    g,
    torch_solver("ext_custom_gvaq", file = py_plugin, n_points = 11L, max_iter = 100L,
                 draws = 200L, seed = 910L, custom_tag = "plugin_verified")
  )
  expect_true(f_ext$converged)
  expect_equal(f_ext$diagnostics$custom_tag, "plugin_verified")
  expect_gt(cor(coef(f_ext), b_t), 0.85)
  expect_true(all(is.finite(sqrt(diag(vcov(f_ext))))))

  # User-friendly plugin workflow: all 3 template kinds (objective / optimizer / neural)
  tpl_obj <- tempfile(fileext = ".py")
  tpl_opt <- tempfile(fileext = ".py")
  tpl_nn  <- tempfile(fileext = ".py")
  on.exit(unlink(c(tpl_obj, tpl_opt, tpl_nn)), add = TRUE)

  use_torch_solver_template(tpl_obj, name = "tpl_obj", kind = "objective")
  use_torch_solver_template(tpl_opt, name = "tpl_opt", kind = "optimizer")
  use_torch_solver_template(tpl_nn,  name = "tpl_nn",  kind = "neural")
  expect_false(grepl("eng\\._", paste(readLines(tpl_obj), collapse = "\n")))
  expect_false(grepl("eng\\._", paste(readLines(tpl_opt), collapse = "\n")))
  expect_false(grepl("eng\\._", paste(readLines(tpl_nn),  collapse = "\n")))

  obj_fn <- register_torch_solver("tpl_obj", file = tpl_obj, n_points = 11L)
  opt_fn <- register_torch_solver("tpl_opt", file = tpl_opt, n_points = 11L, max_iter = 120L, lr = 0.05)
  nn_fn  <- register_torch_solver("tpl_nn",  file = tpl_nn,  n_points = 11L, hidden = 24L, max_iter = 150L, lr = 0.03)
  expect_true(all(c("tpl_obj", "tpl_opt", "tpl_nn") %in% list_torch_solvers()))

  f_obj <- jaba.graph::fit(g, obj_fn(draws = 150L, seed = 910L))
  f_opt <- jaba.graph::fit(g, opt_fn(draws = 150L, seed = 910L))
  f_nn  <- jaba.graph::fit(g, nn_fn(draws = 150L, seed = 910L))
  expect_true(f_obj$converged)
  expect_gte(f_obj$diagnostics$max_iter_used, 400L)
  expect_gt(cor(coef(f_obj), b_t), 0.85)
  expect_gt(cor(coef(f_opt), b_t), 0.85)
  expect_gt(cor(coef(f_nn),  b_t), 0.85)
  expect_true(all(is.finite(sqrt(diag(vcov(f_obj))))))
  expect_true(all(is.finite(sqrt(diag(vcov(f_opt))))))
  expect_true(all(is.finite(sqrt(diag(vcov(f_nn))))))

  # Tier-1 MC ELBO with automatic CRN inside L-BFGS-B (4 lines!)
  mc_code <- c(
    "from jaba_py.plugin import variational_objective",
    "@variational_objective('mini_mc_elbo', se='schur')",
    "def mini_mc(ctx, K=12):",
    "    z = ctx.sample_z(K)",
    "    return ctx.log_lik(z).mean(dim=1) + ctx.kl_neg"
  )
  f_mc <- jaba.graph::fit(g, torch_solver("mini_mc_elbo", code = mc_code, K = 12L, draws = 100L, seed = 910L))
  expect_true(f_mc$converged)
  expect_equal(f_mc$diagnostics$se_method, "schur")
  expect_gt(cor(coef(f_mc), b_t), 0.85)
  expect_true(all(is.finite(sqrt(diag(vcov(f_mc)))) & sqrt(diag(vcov(f_mc))) > 0))

  # The default max_iter grows with the problem; a small one gives a warning
  f_auto <- jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 11L, draws = 100L, seed = 910L))
  expect_true(f_auto$converged)
  expect_gte(f_auto$diagnostics$max_iter_used, 400L)
  expect_warning(
    jaba.graph::fit(g, torch_solver("iwvi", K = 1L, rule = "gh", n_points = 11L, max_iter = 1L, draws = 50L, seed = 910L)),
    "reached max_iter = 1"
  )

  # An unknown argument is an error, also for a plugin; a former name says the present one
  expect_error(
    jaba.graph::fit(g, obj_fn(draws = 50L, seed = 910L, gh_point_typo = 9L)),
    "tpl_obj.*unknown argument `gh_point_typo`"
  )

  expect_error(variational(S = 10L), "`S` is now `draws`")
  expect_error(variational(theta = "normal", steps = 10L), "`steps` is now `max_iter`")
  expect_error(variational(theta = "normal", optimizer = "adam"), "unknown argument `optimizer`")
  expect_error(jaba.graph::fit(g, variational(theta = "normal", n_points = 9L)), "uses `n_points` with `K = 1`")
  expect_error(jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", lr = 0.1)), "does not use `lr`")
  expect_error(jaba.graph::fit(g, torch_solver("cvb", S = 10L)), "`S` is now `draws`")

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
    jaba.graph::fit(g, torch_solver("broken_demo", file = bad_plugin)),
    "Traceback.*intentional plugin failure"
  )
})

test_that("the teaching plugins run from R and agree with variational(theta = 'normal')", {
  skip_if_not(jaba.torch::jaba_py_available())
  set.seed(7)
  N <- 150L; J <- 5L
  d <- jaba.graph::jaba_data(matrix(rbinom(N * J, 1L, plogis(outer(rnorm(N), seq(-1, 1, length.out = J), "-"))), N, J))
  g <- jaba.graph::jaba_graph(jaba.graph::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> latent()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item]) |> manifest()
  }), d)
  plugin <- function(name) register_torch_solver(name, file = system.file("plugins", paste0(name, ".py"), package = "jaba.torch"))
  ref <- jaba.graph::fit(g, variational(theta = "normal", K = 1L, rule = "gh", n_points = 15L, draws = 500L, seed = 1L))
  f <- jaba.graph::fit(g, plugin("gvaq")(n_points = 15L, draws = 500L, seed = 1L))
  expect_equal(f$log_lik, ref$log_lik, tolerance = 1e-6)
  expect_equal(jaba.graph::fit(g, plugin("gva")(K = 64L, draws = 200L, seed = 1L))$log_lik, ref$log_lik, tolerance = 0.01)
  am <- jaba.graph::fit(g, plugin("amvi")(max_iter = 150L, hidden = 32L, polish = 200L, draws = 200L, seed = 1L))
  expect_equal(am$log_lik, ref$log_lik, tolerance = 1e-4)
  expect_true(all(is.finite(am$unit_scores$sd)))
})
