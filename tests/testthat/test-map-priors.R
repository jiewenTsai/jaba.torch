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

test_that("boundary-avoiding term for a correlation matrix (Chung et al. 2015): 0.5 log det R, only for lkj_corr(eta <= 1)", {
  skip_if_not_installed("lumos")
  set.seed(7010); G <- 10L; n <- 5L
  L <- t(chol(matrix(c(1, .8, .8, 1), 2))); u <- t(L %*% matrix(rnorm(2 * G), 2)) * rep(c(1, .3), each = G)
  g <- rep(seq_len(G), each = n); x <- rep(seq(-1, 1, length.out = n), G)
  d <- list(G = G, g = g, x = x, y = 1 + u[g, 1] + (0.5 + u[g, 2]) * x + rnorm(G * n, 0, 0.5))
  mk <- function(eta) eval(bquote(jaba.ir::jaba_model({ b0 ~ normal(0, 10); b1 ~ normal(0, 10); sigma ~ half_normal(5)
    s ~ half_normal(5, dim = 2); R ~ lkj_corr(.(eta), dim = 2)
    u ~ multi_normal(c(0, 0), sd = s, corr = R, dim = G) |> laplace()
    y ~ normal(b0 + u[g, 1] + (b1 + u[g, 2]) * x, sigma, observed = TRUE) })))
  expect_identical(jaba.torch:::jaba_hier_corr(mk(1)), "R")
  expect_identical(jaba.torch:::jaba_hier_corr(mk(2)), character())
  expect_identical(jaba.torch:::jaba_hier_scales(mk(1), c("s", "sigma")), "s")
  f <- jaba_fit(mk(1), d, se = FALSE, threads = 1L)
  expect_setequal(f$records$map$boundary_avoiding, c("s", "R"))
  r_on <- as.numeric(f$spec$module$transform$to_natural(f$par)$R)[2]
  # lkj_corr(1) 加 0.5 log det R 和 lkj_corr(1.5) 不加（密度 det(R)^(eta - 1)）是同一個目標
  f15 <- jaba_fit(mk(1.5), d, se = FALSE, threads = 1L)
  expect_equal(r_on, as.numeric(f15$spec$module$transform$to_natural(f15$par)$R)[2], tolerance = 1e-5)
  expect_lt(abs(r_on), 0.99)
})
