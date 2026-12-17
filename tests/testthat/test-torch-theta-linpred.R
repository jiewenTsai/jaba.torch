# The C++ row pass for integrate()-only models must give the torch path's fn and gr, and step aside when eta is not
# affine in theta.
skip_if_not_installed("torch")
skip_if_not(torch::torch_is_installed())

tl_data <- function(N = 60L, J = 8L, seed = 4L) {
  set.seed(seed)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  th <- matrix(rnorm(N * 2L), N)
  x <- rnorm(N)
  list(N = N, J = J, D = 2L, person = g$person, item = g$item, x = x, f = as.numeric(g$item > J / 2),
    y = rbinom(N * J, 1L, plogis(th[g$person, 1L] + 0.4 * x[g$person] + 0.1 * g$item)),
    rt = rnorm(N * J, 0.5 * th[g$person, 1L], 1))
}

# fn and gr at several points, also after the centres are refreshed; returns whether the C++ path was still in use
tl_compare <- function(m, dat, ini, points = NULL, tol_f = 1e-11, tol_g = 1e-8) {
  mk <- function(lp) {
    withr::local_options(jaba.torch.linpred = lp)
    as_objective(m, dat, inits = ini, bayes = FALSE, points = points)
  }
  a <- mk(FALSE)
  b <- mk(TRUE)
  expect_null(a$env$theta_linpred)
  for (i in 1:3) {
    p <- a$par + 0.15 * i * sin(seq_along(a$par) + i)
    expect_equal(b$fn(p), a$fn(p), tolerance = tol_f)
    expect_equal(b$gr(p), a$gr(p), tolerance = tol_g)
    if (i == 2L) {
      a$refresh_centers(p)
      b$refresh_centers(p)
      expect_equal(b$gr(p), a$gr(p), tolerance = tol_g) # gr first, without fn
    }
  }
  ra <- a$report(p)
  rb <- b$report(p)
  expect_equal(rb[c("eap", "post_sd")], ra[c("eap", "post_sd")], tolerance = 1e-7)
  b$env$theta_linpred
}

test_that("2PL with a fixed prior", {
  dat <- tl_data()
  m <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  ini <- list(a = rep(1, dat$J), d = rep(0, dat$J))
  expect_true(tl_compare(m, dat, ini))
  withr::local_options(jaba.torch.theta_onestep = TRUE)
  expect_true(tl_compare(m, dat, ini, tol_g = 1e-6))
})

test_that("the prior of theta depends on parameters and a covariate", {
  dat <- tl_data()
  m <- jaba_model({
    d ~ normal(0, 2, dim = J)
    b ~ normal(0, 1)
    sigma ~ exponential(1)
    theta ~ normal(b * x, sigma, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + d[item])
  })
  ini <- list(d = rep(0, dat$J), b = 0.1, sigma = 0.8)
  expect_true(tl_compare(m, dat, ini))
  withr::local_options(jaba.torch.theta_onestep = TRUE)
  expect_true(tl_compare(m, dat, ini, tol_g = 1e-6))
})

test_that("a second likelihood on the same theta stays in torch", {
  dat <- tl_data()
  m <- jaba_model({
    d ~ normal(0, 2, dim = J)
    lam ~ normal(0, 1)
    s ~ exponential(1)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + d[item])
    rt ~ normal(lam * theta[person], s)
  })
  expect_true(tl_compare(m, dat, list(d = rep(0, dat$J), lam = 0.4, s = 1)))
})

test_that("two dimensions, in one block and in node chunks", {
  dat <- tl_data()
  m <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = c(N, D)) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person, 1] + f * theta[person, 2] + d[item])
  })
  ini <- list(a = rep(1, dat$J), d = rep(0, dat$J))
  expect_true(tl_compare(m, dat, ini, points = 5L))
  withr::local_options(jaba.torch.chunk_rows = 6 * length(dat$y))
  expect_true(as_objective(m, dat, inits = ini, bayes = FALSE, points = 5L)$env$theta_chunked)
  expect_true(tl_compare(m, dat, ini, points = 5L))
})

test_that("eta not affine in theta falls back to torch with the same values", {
  dat <- tl_data()
  m <- jaba_model({
    d ~ normal(0, 2, dim = J)
    b ~ normal(0, 1)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + b * theta[person]^2 + d[item])
  })
  # at b = 0 eta is affine, so the check must also catch the change later
  expect_false(tl_compare(m, dat, list(d = rep(0, dat$J), b = 0)))
})

test_that("even_chunks() covers all nodes and leaves no single-node chunk", {
  for (Q in c(2L, 7L, 25L, 343L, 512L)) {
    for (size in c(1L, 2L, 3L, 6L, 24L, 1000L)) {
      ch <- even_chunks(Q, size)
      expect_identical(unlist(ch), seq_len(Q))
      expect_lte(max(lengths(ch)), max(size, 3L))
      if (size > 1L) expect_gt(min(lengths(ch)), 1L)
    }
  }
})
