# MAP 的預設（D13）：不含 Jacobian、被積掉的尺度參數加 boundary-avoiding 項、鑑別度用 floating 先驗
sim_sparse <- function() {
  set.seed(7); N <- 200L; J <- 15L; R <- 8L
  it <- as.vector(sapply(seq_len(N), \(i) sort(sample.int(J, R)))); pe <- rep(seq_len(N), each = R)
  a <- exp(rnorm(J, 0, .3)); b <- rnorm(J); th <- rnorm(N)
  list(N = N, J = J, person = pe, item = it, y = rbinom(N * R, 1, plogis(a[it] * th[pe] - b[it])))
}

test_that("default MAP: natural-scale mode, floating slope prior equals the reparameterized model", {
  skip_if_not_installed("lumos")
  d <- sim_sparse()
  m <- jaba.ir::jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) })
  f <- jaba_fit(m, d, threads = 1L)
  expect_false(f$records$map$jacobian)
  expect_identical(f$records$map$slope_params, "a")
  # la = mu + 0.5 z，z ~ N(0, 1)，mu 幾乎平坦：和 log a ~ N(mean(log a), 0.5) 的眾數相同
  m2 <- jaba.ir::jaba_model({ mu ~ normal(0, 1000); z ~ normal(0, 1, dim = J); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = exp(mu + 0.5 * z[item]) * theta[person] - b[item], observed = TRUE) })
  f2 <- jaba_fit(m2, d, threads = 1L, slope_prior = "model")
  expect_equal(exp(as.numeric(f$par$a)), exp(as.numeric(f2$par$mu) + 0.5 * as.numeric(f2$par$z)), tolerance = 1e-3)
  # slope_prior = "model"、jacobian = TRUE：舊的 MAP（未受限尺度的眾數），a 比較大
  g <- jaba_fit(m, d, threads = 1L, slope_prior = "model", jacobian = TRUE)
  expect_true(g$records$map$jacobian)
  expect_gt(mean(exp(as.numeric(g$par$a))), mean(exp(as.numeric(jaba_fit(m, d, threads = 1L, slope_prior = "model")$par$a))))
})

test_that("boundary-avoiding term keeps a half_normal scale off zero; without it the boundary is reported", {
  skip_if_not_installed("lumos")
  d <- sim_sparse()
  m <- jaba.ir::jaba_model({ mu_a ~ normal(0, 1); s_a ~ half_normal(1)
    la ~ normal(mu_a, s_a, dim = J) |> laplace(); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = exp(la[item]) * theta[person] - b[item], observed = TRUE) })
  f <- jaba_fit(m, d, threads = 1L)
  expect_identical(f$records$map$boundary_avoiding, "s_a")
  expect_gt(exp(as.numeric(f$par$s_a)), 0.05)
  expect_warning(g <- jaba_fit(m, d, threads = 1L, boundary = FALSE), "MAP estimate at the boundary \\(s_a")
  expect_lt(exp(as.numeric(g$par$s_a)), 1e-3)
  # gamma(2, ...) 在 0 的密度已經是 0：不再加
  m3 <- jaba.ir::jaba_model({ mu_a ~ normal(0, 1); s_a ~ gamma(2, 0.1)
    la ~ normal(mu_a, s_a, dim = J) |> laplace(); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = exp(la[item]) * theta[person] - b[item], observed = TRUE) })
  expect_identical(jaba_fit(m3, d, threads = 1L, se = FALSE)$records$map$boundary_avoiding, character())
})

test_that("jaba_draws() on a MAP fit without Jacobian refits with the Jacobian", {
  skip_if_not_installed("lumos")
  set.seed(2); G <- 20L; grp <- rep(seq_len(G), each = 5L); y <- rnorm(G * 5L, rep(rnorm(G), each = 5L))
  m <- jaba.ir::jaba_model({ mu ~ normal(0, 5); s_u ~ half_normal(2); s_e ~ half_normal(2)
    u ~ normal(0, s_u, dim = G) |> quadrature(points = 11)
    y ~ normal(mu + u[grp], s_e, observed = TRUE) })
  dat <- list(G = G, grp = grp, y = y)
  f <- jaba_fit(m, dat, threads = 1L)
  expect_message(d1 <- jaba_draws(f, sampler = "mala", n_chains = 2L, n_warmup = 10L, n_samples = 10L, seed = 3L, threads = 1L), "refitting with jacobian = TRUE")
  d2 <- jaba_draws(m, dat, sampler = "mala", n_chains = 2L, n_warmup = 10L, n_samples = 10L, seed = 3L, threads = 1L)
  expect_true(d2$map_fit$records$map$jacobian)
  expect_equal(as.array(d1$draws), as.array(d2$draws))
})
