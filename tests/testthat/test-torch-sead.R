# 通用 AD 路徑（options(jaba.torch.sead = TRUE)，TE198）：和原本的路徑同一個目標，換成沿單位切塊、逐塊 autograd

sead_both <- function(m, dat, ini, p = NULL, tol = 1e-9, cells = 2000) {
  mk <- function(on) {
    withr::local_options(jaba.torch.sead = on, jaba.torch.sead_cells = cells, jaba.torch.linpred = FALSE, jaba.torch.jit = FALSE)
    o <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
    x <- if (is.null(p)) as.numeric(o$par) + 0.05 else p
    o$refresh_centers(x)
    list(f = o$fn(x), g = o$gr(x), inner = if (!is.null(o$inner_u)) as.numeric(o$inner_u$get()), parts = o$env$sead_parts)
  }
  a <- mk(FALSE)
  b <- mk(TRUE)
  expect_null(a$parts)
  expect_gt(b$parts, 1L) # really on the new path, in several chunks
  expect_equal(b$f, a$f, tolerance = tol)
  expect_equal(b$g, a$g, tolerance = tol * 100)
  expect_equal(b$inner, a$inner, tolerance = 1e-6)
  invisible(b)
}
sead_data <- function(N = 40L, J = 6L, C = 2L) {
  set.seed(8)
  list(N = N, J = J, H = 2L, person = rep(seq_len(N), J), item = rep(seq_len(J), each = N),
    y = if (C == 2L) rbinom(N * J, 1L, 0.5) else sample(C, N * J, TRUE), x = rnorm(N * J), cnt = rpois(N * J, 2))
}

test_that("theta-only and theta + psi models agree with the default path", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  sead_both(jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  }), dat, list(a = rep(1, 6), d = rep(0, 6)))
  sead_both(jaba_model({
    la ~ normal(0, 1)
    mu ~ normal(0, 2)
    ls ~ normal(0, 1)
    d ~ normal(mu, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  }), dat, list(la = 0, mu = 0, ls = 0))
})

test_that("likelihoods without a hand-written kernel work (probit, Poisson, normal)", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  sead_both(jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(probit = exp(la) * theta[person] + d[item])
  }), dat, list(la = 0, ls = 0))
  sead_both(jaba_model({
    la ~ normal(0, 1)
    d ~ normal(0, 1, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    cnt ~ poisson(exp(exp(la) * theta[person] + d[item]))
  }), dat, list(la = -1))
  sead_both(jaba_model({
    la ~ normal(0, 1)
    le ~ normal(0, 1)
    d ~ normal(0, 1, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    x ~ normal(exp(la) * theta[person] + d[item], exp(le))
  }), dat, list(la = -1, le = 0))
})

test_that("moving embeddings: the gradient matches finite differences with a psi layer", {
  skip_if_not(torch::torch_is_installed())
  withr::local_options(jaba.torch.sead = TRUE, jaba.torch.sead_cells = 500, jaba.torch.theta_onestep = TRUE)
  m <- jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  })
  o <- suppressMessages(as_objective(m, sead_data(), inits = list(la = 0, ls = 0), he_mode = "none"))
  expect_gt(o$env$sead_parts, 1L)
  p <- c(0.2, -0.3)
  h <- 1e-3
  fd <- vapply(1:2, \(k) {
    e <- replace(c(0, 0), k, h)
    (o$fn(p - 2 * e) - 8 * o$fn(p - e) + 8 * o$fn(p + e) - o$fn(p + 2 * e)) / (12 * h)
  }, numeric(1))
  expect_equal(o$gr(p), fd, tolerance = 1e-7)
})

test_that("two latent dimensions with a multi_normal prior and the randomised rule agree", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  dat$zero <- c(0, 0)
  dat$dm <- rep(1:2, 3)
  m <- jaba_model({
    R ~ lkj_corr(eta = 2, dim = H)
    d ~ normal(0, 1, dim = J) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person, dm[item]] + d[item])
  })
  sead_both(m, dat, list())
  withr::local_options(jaba.torch.theta_rule = "rqmc")
  sead_both(m, dat, list())
})
