# Offline tests for jaba.graph::graph_gllvam_spec() (run even without Python/PyTorch!)

test_that("graph_gllvam_spec handles q_u == 1 JSON array shape, reversed named prior args, and NA in y", {
  m <- jaba.graph::jaba_model({
    mu ~ normal(sigma = 2, mu = 1)
    y ~ normal(mu, 1, observed = TRUE)
  })
  dat <- list(y = c(1.0, NA_real_, 2.5, 0.5))
  g <- jaba.graph::jaba_graph(m, dat)
  td <- tempfile("spec_qu1_")
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)

  out <- jaba.graph::graph_gllvam_spec(g, out_dir = td)
  raw_txt <- paste(readLines(out$spec_path, warn = FALSE), collapse = "\n")
  # q_u == 1 must serialize rows/cols as JSON arrays [0], never scalar 0!
  expect_true(grepl('"rows":[0]', raw_txt, fixed = TRUE))
  expect_true(grepl('"cols":[0]', raw_txt, fixed = TRUE))
  # Reversed named args normal(sd = 2, mean = 1) must canonicalize to [1, 2]
  args_mu <- out$spec$layer2_u[[1L]]$arg_asts
  expect_equal(args_mu[[1L]]$val, 1)
  expect_equal(args_mu[[2L]]$val, 2)
  # Observed outcome y MUST be float64 (preserving IEEE NaN, never INT32_MIN)
  expect_equal(out$spec$data_manifest$y$dtype, "float64")
})

test_that("graph_gllvam_spec detects non-standard double/factor index cols, 3D arrays, and L2 prior coupling", {
  m <- jaba.graph::jaba_model({
    mu_b ~ normal(0, 2)
    b ~ normal(mu_b, 1, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[student] + b[question], observed = TRUE)
  })
  dat <- list(
    y = c(1L, 0L, NA_integer_, 1L, 0L, 1L),
    student = factor(c("s1", "s1", "s2", "s2", "s3", "s3")),
    question = c(1, 2, 1, 2, 1, 2), # R double, non-standard column name!
    arr3 = array(seq_len(24), dim = c(2L, 3L, 4L)),
    N = 3L, J = 2L
  )
  g <- jaba.graph::jaba_graph(m, dat) |> jaba.graph::integrate_out(theta)
  td <- tempfile("spec_edge_")
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)

  out <- jaba.graph::graph_gllvam_spec(g, out_dir = td)
  expect_true("student" %in% out$spec$index_cols)
  expect_true("question" %in% out$spec$index_cols)
  expect_equal(out$spec$data_manifest$student$dtype, "int32")
  expect_equal(out$spec$data_manifest$question$dtype, "int32")
  # Observed integer y with NA_integer_ MUST serialize as float64 (IEEE NaN, not -2147483648!)
  expect_equal(out$spec$data_manifest$y$dtype, "float64")
  # 3D array stored in Fortran column-major order
  expect_equal(out$spec$data_manifest$arr3$order, "F")
  expect_equal(as.integer(out$spec$data_manifest$arr3$shape), c(2L, 3L, 4L))
  # Layer 2 prior coupling: mu_b (idx 0) MUST have edges to b[1], b[2] (idx 1, 2)
  rows <- as.integer(out$spec$hessian_pattern$rows)
  cols <- as.integer(out$spec$hessian_pattern$cols)
  expect_true(any(rows == 0L & cols == 1L))
  expect_true(any(rows == 0L & cols == 2L))
})

test_that("graph_gllvam_spec rejects 0/negative/NA index values immediately", {
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[student] + b[question], observed = TRUE)
  })
  bad_dat <- list(y = c(1, 0), student = c(0, 1), question = c(1, 2), N = 2L, J = 2L)
  g <- jaba.graph::jaba_graph(m, bad_dat) |> jaba.graph::integrate_out(theta)
  expect_error(jaba.graph::graph_gllvam_spec(g), "positive 1-based integers")
})
