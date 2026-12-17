# 通用 AD 路徑（options(jaba.torch.sead = TRUE)，TE198）：和原本的路徑同一個目標，換成沿單位切塊、逐塊 autograd

sead_both <- function(m, dat, ini, p = NULL, tol = 1e-9, cells = 2000) {
  mk <- function(on) {
    withr::local_options(jaba.torch.sead = on, jaba.torch.sead_cells = cells, jaba.torch.theta_onestep = FALSE, jaba.torch.linpred = FALSE, jaba.torch.jit = FALSE)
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
  withr::local_options(jaba.torch.sead = TRUE, jaba.torch.sead_cells = 500)
  m <- jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  })
  o <- suppressMessages(as_objective(m, sead_data(), inits = list(la = 0, ls = 0), he_mode = "none"))
  expect_gt(o$env$sead_parts, 1L)
  expect_true(o$env$sead_moving)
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

test_that("jaba_fit with sead = TRUE moves the centres and skips the correction", {
  skip_if_not(torch::torch_is_installed())
  set.seed(21)
  dat <- sead_data(N = 150L)
  dat$y <- rbinom(900L, 1L, plogis(1.2 * rnorm(150)[dat$person] + seq(-1, 1, length.out = 6)[dat$item]))
  m1 <- jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  })
  m2 <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  for (k in 1:2) {
    m <- list(m1, m2)[[k]]
    ini <- list(list(la = 0, ls = 0), list(a = rep(1, 6), d = rep(0, 6)))[[k]]
    f0 <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = ini))
    withr::with_options(list(jaba.torch.sead = TRUE, jaba.torch.sead_cells = 2000), {
      f1 <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = ini))
    })
    expect_true(f0$theta_correct$applied)
    expect_true(f1$objective$env$sead_moving)
    expect_null(f1$theta_correct)
    se <- sqrt(diag(f0$vcov))
    expect_lt(max(abs(f1$par - f0$par) / se), 1e-2)
    expect_lt(max(abs(sqrt(diag(f1$vcov)) / se - 1)), 1e-2)
    expect_equal(f1$objective$fn(f1$par), f1$nll, tolerance = 1e-9)
  }
})

test_that("models the path does not cover keep the default path", {
  skip_if_not(torch::torch_is_installed())
  withr::local_options(jaba.torch.sead = TRUE)
  dat <- list(G = 12L, g = rep(1:12, each = 5), x = rnorm(60))
  m <- jaba_model({
    ls ~ normal(0, 1)
    u ~ normal(0, 1, dim = G) |> grid(nodes = seq(-4, 4, 0.5))
    x ~ normal(u[g], exp(ls))
  })
  o <- suppressMessages(as_objective(m, dat, inits = list(ls = 0), he_mode = "none"))
  expect_null(o$env$sead_parts)
  expect_null(o$env$sead_moving)
})
