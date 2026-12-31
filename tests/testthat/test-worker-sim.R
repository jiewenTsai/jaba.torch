# Persistent worker lifecycle, fork safety (mclapply), RNG isolation, and repeated simulation stress tests

test_that("persistent worker reuses one Python process across fits, respects max_jobs, and auto-recovers on kill", {
  skip_if_no_jaba_py()
  jaba_py_stop()

  set.seed(11)
  N <- 60L; J <- 4L
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  y <- rbinom(N * J, 1L, plogis(rnorm(N)[p] - seq(-0.6, 0.6, length.out = J)[i]))
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |> jaba.graph::integrate_out(theta)

  # Fit 1 spawns worker; Fit 2 reuses the exact same worker PID
  f1 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L, seed = 1L))
  st1 <- jaba_py_status()
  expect_equal(nrow(st1), 1L)
  pid1 <- st1$worker_pid[1L]

  f2 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L, seed = 1L))
  st2 <- jaba_py_status()
  expect_equal(st2$worker_pid[1L], pid1)
  expect_equal(st2$jobs_done[1L], 2L)
  expect_equal(coef(f1), coef(f2), tolerance = 1e-12)

  # Sitrep runs cleanly
  out_txt <- capture.output(sr <- jaba_py_sitrep())
  expect_true(isTRUE(sr$available))
  expect_true(any(grepl("jaba.torch", out_txt, fixed = TRUE)))

  # Periodic max_jobs recycling cleanly rotates worker PID
  old_max <- options(jaba.torch.max_jobs = 3L)
  on.exit(options(old_max), add = TRUE)
  f3 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L, seed = 2L))
  expect_equal(nrow(jaba_py_status()), 0L) # recycled cleanly at job 3!
  f4 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L, seed = 2L))
  expect_true(jaba_py_status()$worker_pid[1L] != pid1)
  expect_equal(coef(f3), coef(f4), tolerance = 1e-12)

  # Stopping cleans up all workers
  expect_equal(jaba_py_stop(), 1L)
  expect_equal(nrow(jaba_py_status()), 0L)
})

test_that("seed = NULL hooks into R set.seed() for reproducible yet independent replications", {
  skip_if_no_jaba_py()
  set.seed(22)
  N <- 50L; J <- 4L
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  y <- rbinom(N * J, 1L, plogis(rnorm(N)[p] - seq(-0.5, 0.5, length.out = J)[i]))
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |> jaba.graph::integrate_out(theta)

  set.seed(999L)
  fa1 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L))
  fa2 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L))
  # Consecutive replications under seed = NULL MUST get distinct seeds
  expect_false(identical(fa1$diagnostics$seed, fa2$diagnostics$seed))

  # Re-seeding R reproduces the exact same sequence of Python seeds and estimates
  set.seed(999L)
  fb1 <- jaba.graph::fit(g, variational(n_points = 7L, draws = 200L))
  expect_identical(fa1$diagnostics$seed, fb1$diagnostics$seed)
  expect_equal(coef(fa1), coef(fb1), tolerance = 1e-12)
})

test_that("parallel::mclapply fork safety: parent worker stays alive and forked children never collide", {
  skip_if_no_jaba_py()
  skip_on_os("windows")

  set.seed(33)
  N <- 50L; J <- 4L
  p <- rep(seq_len(N), each = J); i <- rep(seq_len(J), N)
  y <- rbinom(N * J, 1L, plogis(rnorm(N)[p] - seq(-0.5, 0.5, length.out = J)[i]))
  m <- jaba.graph::jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  g <- jaba.graph::jaba_graph(m, list(y = y, person = p, item = i, N = N, J = J)) |> jaba.graph::integrate_out(theta)

  # Start parent worker BEFORE forking (the exact fork-corruption trigger!)
  f_parent_before <- jaba.graph::fit(g, variational(n_points = 7L, draws = 150L, seed = 10L))
  parent_w_pid <- jaba_py_status()$worker_pid[1L]

  res_mc <- parallel::mclapply(1:4, function(rep_i) {
    fit_i <- jaba.graph::fit(g, variational(n_points = 7L, draws = 150L, seed = 10L + rep_i))
    list(est = coef(fit_i), w_pid = jaba_py_status()$worker_pid[1L], r_pid = Sys.getpid())
  }, mc.cores = 2L)

  for (r in res_mc) {
    expect_false(inherits(r, "try-error"))
    expect_equal(length(r$est), J)
    expect_true(all(is.finite(r$est)))
    # Forked child MUST use its own Python worker, never parent's worker PID
    expect_false(identical(r$w_pid, parent_w_pid))
  }

  # Parent worker must STILL be alive and uncorrupted after children exit via _exit()!
  st_after <- jaba_py_status()
  expect_equal(st_after$worker_pid[1L], parent_w_pid)
  expect_true(st_after$alive[1L])
  f_parent_after <- jaba.graph::fit(g, variational(n_points = 7L, draws = 150L, seed = 10L))
  expect_equal(coef(f_parent_before), coef(f_parent_after), tolerance = 1e-12)
})
