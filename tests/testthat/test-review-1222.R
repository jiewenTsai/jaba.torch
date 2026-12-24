# 外部審查（2026-12-22）確認成立、已修的項目的回歸測試
skip_if_not_installed("jaba.ir")

rv_dat <- function(N = 300L, J = 5L, seed = 1L) {
  set.seed(seed)
  th <- rnorm(N)
  d0 <- rnorm(J)
  person <- rep(seq_len(N), J)
  item <- rep(seq_len(J), each = N)
  list(N = N, J = J, person = person, item = item, y = rbinom(N * J, 1, plogis(1.3 * th[person] + d0[item])))
}

test_that("MAP floating slope prior: a single slope keeps the user's prior (review 17a)", {
  dat <- rv_dat()
  m <- jaba.ir::jaba_model({
    a ~ lognormal(3, 0.1); d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = a * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, dat, threads = 1L, se = FALSE)
  fm <- jaba_fit(m, dat, threads = 1L, se = FALSE, slope_prior = "model")
  expect_equal(as.numeric(f$par$a), as.numeric(fm$par$a), tolerance = 1e-6)
})

test_that("MAP prior detection: lkj_corr without eta, fix() and `<-` statements (review 17b, 17c)", {
  m_lkj <- jaba.ir::jaba_model({
    b0 ~ normal(0, 10); sigma ~ half_normal(5); s ~ half_normal(5, dim = 2); R ~ lkj_corr(dim = 2)
    u ~ multi_normal(c(0, 0), sd = s, corr = R, dim = G) |> laplace()
    y ~ normal(b0 + u[g, 1] + u[g, 2] * x, sigma, observed = TRUE)
  })
  expect_identical(jaba.torch:::jaba_hier_corr(m_lkj), "R")
  m_fix <- jaba.ir::jaba_model({
    b0 ~ normal(0, 10); sigma ~ half_normal(5); s ~ half_normal(5, dim = 2) |> fix(c(1, NA)); R ~ lkj_corr(1, dim = 2)
    u ~ multi_normal(c(0, 0), sd = s, corr = R, dim = G) |> laplace()
    y ~ normal(b0 + u[g, 1] + u[g, 2] * x, sigma, observed = TRUE)
  })
  expect_true("s" %in% jaba.torch:::jaba_hier_scales(m_fix, c("s", "sigma")))
  m_def <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J); d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    eta <- a[item] * th[person] + d[item]
    y ~ bernoulli(logit = eta, observed = TRUE)
  })
  expect_identical(names(jaba.torch:::jaba_slope_params(m_def, "a", c("a", "d"))), "a")
})

test_that("casewise: labels follow the free parameters with fix() (review 15)", {
  dat <- rv_dat()
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J) |> fix(c(1, NA, NA, NA, NA)); d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 11)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, dat, threads = 1L)
  cw <- jaba_casewise(f)
  expect_equal(ncol(cw$scores), sum(vapply(f$par, \(t) as.integer(t$numel()), 1L)))
  expect_false(anyDuplicated(colnames(cw$scores)) > 0)
})

test_that("casewise: modes of units whose log density is not concave at the start (review 18)", {
  dt <- torch::torch_float64()
  # two bumps, the higher at 2: at 0 the log density is convex, and an undamped Newton step goes the wrong way
  lj1 <- function(u) {
    x <- u[, 1]
    torch::torch_logsumexp(torch::torch_stack(list(log(0.3) - 2 * (x + 2)^2, log(0.7) - 2 * (x - 2)^2), 2), 2)
  }
  hfun <- jaba.torch:::casewise_unit_hessian(\(x) lj1(x)$sum())
  u <- jaba.torch:::casewise_modes(lj1, hfun, 1L, 1L, dt)
  expect_lt(as.numeric(hfun(u)), 0)
  expect_equal(abs(as.numeric(u)), 2, tolerance = 0.05)
  # 3PL with steep slopes: many units are not concave at 0
  set.seed(11)
  N <- 800L
  J <- 10L
  a0 <- rep(4, J)
  b0 <- c(-2.5, -2, -1.5, -1, 0.5, 0.5, 1, 1.5, 2, 2.5)
  th <- rnorm(N)
  person <- rep(seq_len(N), J)
  item <- rep(seq_len(J), each = N)
  dat <- list(N = N, J = J, person = person, item = item,
    y = rbinom(N * J, 1, 0.25 + 0.75 * plogis(a0[item] * (th[person] - b0[item]))))
  m <- jaba.ir::jaba_model({
    a ~ lognormal(1.2, 0.3, dim = J); d ~ normal(0, 3, dim = J); g ~ beta(25, 75, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(p = g[item] + (1 - g[item]) * plogis(a[item] * th[person] + d[item]), observed = TRUE)
  })
  f <- jaba_fit(m, dat, threads = 1L)
  cw <- jaba_casewise(f)
  expect_true(all(is.finite(cw$scores)))
  expect_lt(max(abs(colMeans(cw$scores_centred))), 1e-8)
})

test_that("IPC regression: HC3 with a collinear covariate and a unit of leverage 1 (review M10)", {
  dat <- rv_dat()
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J); d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 11)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, dat, threads = 1L)
  x <- rnorm(dat$N)
  r1 <- jaba_ipcr(f, data.frame(x = x, x2 = 2 * x), parameters = 1, se = "HC3")
  expect_true(all(is.finite(r1$se)))
  one <- c(1, rep(0, dat$N - 1L))
  r2 <- jaba_ipcr(f, data.frame(x = x, one = one), parameters = 1, se = "HC3")
  expect_true(all(is.finite(r2$se)))
})

test_that("boundary prior on a correlation: eta and D given as symbols in the data (review 17b)", {
  mk <- function(rhs) eval(bquote(jaba.ir::jaba_model({ b0 ~ normal(0, 10); sigma ~ half_normal(5)
    s ~ half_normal(5, dim = 2); R ~ .(rhs)
    u ~ multi_normal(c(0, 0), sd = s, corr = R, dim = G) |> laplace()
    y ~ normal(b0 + u[g, 1] + u[g, 2] * x, sigma, observed = TRUE) })))
  expect_identical(jaba.torch:::jaba_hier_corr(mk(quote(lkj_corr(eta_v, dim = 2))), list(eta_v = 1)), "R")
  expect_identical(jaba.torch:::jaba_hier_corr(mk(quote(lkj_corr(eta_v, dim = 2))), list(eta_v = 2)), character())
  mw <- jaba.ir::jaba_model({ b0 ~ normal(0, 10); sigma ~ half_normal(5); Sig ~ wishart(3, diag(D))
    u ~ multi_normal(c(0, 0), cov = Sig, dim = G) |> laplace()
    y ~ normal(b0 + u[g, 1] + u[g, 2] * x, sigma, observed = TRUE) })
  expect_identical(jaba.torch:::jaba_hier_corr(mw, list(D = 2)), "Sig")
})

cut_dat <- function() {
  set.seed(12); N <- 120L; G <- 12L; g <- rep(seq_len(G), each = N / G)
  x1 <- rnorm(N); x2 <- rnorm(N); z1 <- 0.5 + rnorm(N, 0, 0.5); uu <- rnorm(G, 0, 0.7)
  list(z1 = z1, y2 = 0.5 + 0.6 * x1 + 0.3 * x2 + uu[g] + rnorm(N, 0, 0.8), x1 = x1, x2 = x2, g = g, G = G)
}

test_that("jaba_cut: naive skips the stage-1 covariance; fixed goes to its module; the model's cut(se) is the default (review 19)", {
  dat <- cut_dat()
  m <- jaba.ir::jaba_model({ mu ~ normal(0, 5) |> cut(from = z1); beta ~ normal(0, 5, dim = 2); s_u ~ half_normal(1)
    u ~ normal(0, s_u, dim = G) |> laplace()
    z1 ~ normal(mu, 0.5, observed = TRUE)
    y2 ~ normal(mu + beta[1] * x1 + beta[2] * x2 + u[g], 0.8, observed = TRUE) })
  cn <- jaba_cut(m, dat, se = "naive", threads = 1L)
  expect_identical(cn$se_kind, "naive")
  expect_null(cn$stage1$vcov)
  expect_true(all(is.finite(cn$se)))
  cc <- jaba_cut(m, dat, threads = 1L)
  expect_equal(unlist(lapply(cc$par, as.numeric)), unlist(lapply(cn$par, as.numeric)), tolerance = 1e-8)
  cf <- jaba_cut(m, dat, fixed = list(beta = c(NA, 0.3)), threads = 1L)
  expect_equal(as.numeric(cf$par$beta)[2], 0.3)
  expect_identical(cf$se_kind, "corrected")
  expect_error(jaba_cut(m, dat, fixed = list(nope = 1), threads = 1L), "not parameters of either module")
  m3 <- jaba.ir::jaba_model({ mu ~ normal(0, 5) |> cut(from = z1, se = "naive"); beta ~ normal(0, 5)
    z1 ~ normal(mu, 0.5, observed = TRUE)
    y2 ~ normal(mu + beta * x1, 0.8, observed = TRUE) })
  expect_identical(jaba_cut(m3, dat, threads = 1L)$se_kind, "naive")
})
