# 外層最佳化（outer_opt.R）與快速路徑退回通知（2026-12-13，perf/outer-optimizer）

test_that("lumos_bfgs reaches the same minimum as optim on an ill-scaled quadratic", {
  set.seed(11)
  d <- 12L
  Q <- crossprod(matrix(rnorm(d * d), d)) + diag(10^seq(-1, 2, length.out = d))
  b <- rnorm(d)
  fn <- function(p) 0.5 * sum(p * (Q %*% p)) - sum(b * p)
  gr <- function(p) as.numeric(Q %*% p - b)
  o <- lumos_bfgs(rep(0, d), fn, gr)
  expect_equal(o$convergence, 0L)
  expect_equal(o$par, as.numeric(solve(Q, b)), tolerance = 1e-6)
  expect_lt(o$iterations, 10L)
})

test_that("lumos_outer_optimize hands over to nlminb when a bound becomes active", {
  fn <- function(p) sum((p - c(2, -3))^2)
  gr <- function(p) 2 * (p - c(2, -3))
  o <- lumos_outer_optimize(c(0, 0), fn, gr, lower = c(-Inf, -1), upper = c(Inf, Inf))
  expect_match(o$optimizer, "^qn\\+nlminb")
  expect_equal(o$par, c(2, -1), tolerance = 1e-6)
})

test_that("jaba_fit gives the same ML fit with qn and nlminb, and records backend and optimizer", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(2412)
  g <- rep(1:30, each = 12)
  u <- rnorm(30, 0, 0.9)
  y <- rbinom(length(g), 1, plogis(-0.3 + u[g]))
  m <- jaba({
    s ~ half_normal(1)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 30) |> laplace()
    y ~ bernoulli(logit = b0 + u[g])
  })
  f_qn <- jaba_fit(m, list(y = y, g = g), method = "ml")
  f_nl <- jaba_fit(m, list(y = y, g = g), method = "ml", control = list(optimizer = "nlminb"))
  expect_equal(f_qn$optimizer, "qn")
  expect_equal(f_nl$optimizer, "nlminb")
  expect_equal(f_qn$nll, f_nl$nll, tolerance = 1e-6)
  expect_equal(unname(f_qn$par), unname(f_nl$par), tolerance = 1e-3)
  expect_true(is.character(f_qn$backend) && nzchar(f_qn$backend))
  # 只給 optimizer 時，iter.max 的預設（1000）仍保留
  expect_equal(f_nl$convergence, 0L)
})

# P4a：快速樣板拿掉之後，提示與上限只在通用 Laplace 找不到結構（稠密 Hessian）時出現
test_that("dense_laplace_notice reports a dense Hessian, and can error or stay silent", {
  expect_silent(dense_laplace_notice(10))
  expect_message(dense_laplace_notice(80), "dense 80 x 80 Laplace Hessian")
  withr::with_options(list(jaba.torch.fallback = "error"), {
    expect_error(dense_laplace_notice(80), "no block-diagonal or crossed structure")
  })
  withr::with_options(list(jaba.torch.fallback = "silent"), {
    expect_silent(dense_laplace_notice(80))
  })
})

test_that("the dense Laplace stops above jaba.torch.generic_laplace_max_dim (default 500)", {
  # plans/eng/r10_scope/notes.md: K = 500 fits in 33.55 s and 0.88 GB, K = 1000 takes 179.72 s and 2.51 GB
  expect_identical(generic_laplace_max_dim, 500L)
  expect_error(dense_laplace_notice(600), "dense with 600 dimensions.*limit of 500.*quadrature\\(\\).*jaba")
  expect_message(dense_laplace_notice(300), "dense 300 x 300")
  withr::with_options(list(jaba.torch.generic_laplace_max_dim = 1000L), {
    expect_message(dense_laplace_notice(600), "dense 600 x 600")
  })
})

crossed_600 <- function() {
  set.seed(1)
  g <- expand.grid(person = 1:550, item = 1:50)
  dat <- list(n_p = 550L, n_i = 50L, person = g$person, item = g$item, y = rbinom(nrow(g), 1, 0.5))
  m <- jaba_model({
    mu ~ normal(0, 3)
    s_u ~ half_normal(2)
    s_v ~ half_normal(2)
    u ~ normal(0, s_u, dim = n_p) |> laplace()
    v ~ normal(0, s_v, dim = n_i) |> laplace()
    y ~ bernoulli(logit = mu + u[person] + v[item])
  })
  list(m = m, dat = dat)
}

test_that("a 600-dimension crossed model uses the Schur structure; with it switched off the limit error comes first", {
  cr <- crossed_600()
  ob <- as_objective(cr$m, cr$dat, bayes = FALSE)
  expect_identical(ob$env$backend, "torch_laplace_schur")
  expect_true(is.finite(ob$fn(ob$par)))
  withr::with_options(list(jaba.torch.laplace_schur = FALSE), {
    expect_error(jaba_fit(cr$m, cr$dat, method = "ml"), "dense with 600 dimensions, above the limit of 500")
  })
})
