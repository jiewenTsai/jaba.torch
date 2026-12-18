# 通用 AD 路徑（options(jaba.torch.sead = TRUE)，TE198）：和原本的路徑同一個目標，換成沿單位切塊、逐塊 autograd

sead_both <- function(m, dat, ini, p = NULL, tol = 1e-9, cells = 2000) {
  mk <- function(on) {
    # sead_rows = FALSE: the same objective as the default path (row by row holds the nodes fixed in the Hessian of psi)
    withr::local_options(jaba.torch.sead = on, jaba.torch.sead_cells = cells, jaba.torch.sead_rows = FALSE, jaba.torch.theta_onestep = FALSE, jaba.torch.linpred = FALSE, jaba.torch.jit = FALSE)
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
  withr::local_options(jaba.torch.theta_rule = "is")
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

# 同一個目標：lumos_unit_marginal()（C++）與 R 版
sead_engines <- function(m, dat, ini, threads = 1L, tol = 1e-9) {
  mk <- function(cpp) {
    withr::local_options(jaba.torch.sead = TRUE, jaba.torch.sead_cells = 500, jaba.torch.sead_rows = FALSE, jaba.torch.sead_cpp = cpp, jaba.torch.sead_threads = threads)
    o <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
    x <- as.numeric(o$par) + 0.05
    list(f = c(o$fn(x), o$fn(x - 0.1)), g = o$gr(x), engine = o$env$sead_state$engine)
  }
  a <- mk(FALSE)
  b <- mk(TRUE)
  expect_identical(c(a$engine, b$engine), c("r", "cpp"))
  expect_equal(b$f, a$f, tolerance = tol)
  expect_equal(b$g, a$g, tolerance = tol * 100)
}

test_that("the C++ engine and the R path agree on every kind of model it covers", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  # theta only; theta + psi; two integrate() variables (no batched steps); laplace() only, one unit per person
  sead_engines(jaba_model({
    a ~ normal(1, 1, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person])
  }), dat, list(a = rep(1, 6)), threads = 2L)
  sead_engines(jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  }), dat, list(la = 0, ls = 0), threads = 2L)
  sead_engines(jaba_model({
    la ~ normal(0, 1)
    lb ~ normal(0, 1)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 5)
    tau ~ normal(0, 1, dim = N) |> integrate(points = 5)
    y ~ bernoulli(logit = exp(la) * theta[person])
    x ~ normal(tau[person] + theta[person], exp(lb))
  }), dat, list(la = 0, lb = 0))
  sead_engines(jaba_model({
    b ~ normal(0, 2, dim = J)
    ls ~ normal(0, 1)
    theta ~ normal(0, exp(ls), dim = N) |> laplace()
    cnt ~ poisson(exp(theta[person] + b[item]))
  }), dat, list(b = rep(0, 6), ls = 0))
})

test_that("group effects above the integrate() units go through the same path", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  dat$S <- 8L
  dat$school <- rep(1:8, each = 5)
  m <- jaba_model({
    ls ~ normal(0, 1)
    u ~ normal(0, exp(ls), dim = S) |> laplace()
    theta ~ normal(u[school], 1, dim = N) |> integrate()
    b ~ normal(0, 2, dim = J)
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  sead_engines(m, dat, list(ls = 0, b = rep(0, 6)))
})

test_that("the R path takes over when C++ cannot be used, with the reason kept", {
  skip_if_not(torch::torch_is_installed())
  p <- tt(1)
  # recording fails
  st <- sead_cpp(make = \(p, psi) stop("cannot replay: value read in R"), ref = \(p, psi) 1)
  expect_null(st$run("f", p))
  expect_identical(st$engine, "r")
  expect_match(st$why, "value read in R")
  # a different value is not used
  st <- sead_cpp(make = \(p, psi) \(mode, p, psi, M) list(tt(2)), ref = \(p, psi) 1)
  expect_null(st$run("f", p))
  expect_match(st$why, "differs from the R path")
  # a point where the R path has no value decides nothing
  ref_v <- NaN
  st <- sead_cpp(make = \(p, psi) \(mode, p, psi, M) list(tt(1)), ref = \(p, psi) ref_v)
  expect_null(st$run("f", p))
  expect_null(st$why)
  ref_v <- 1
  expect_equal(as.numeric(st$run("f", p)[[1L]]), 1)
  expect_identical(st$engine, "cpp")
  # single failing points fall back one by one; five in a row end it
  bad <- FALSE
  st <- sead_cpp(make = \(p, psi) \(mode, p, psi, M) if (bad) stop("no mode found") else list(tt(1)), ref = \(p, psi) 1)
  expect_length(st$run("f", p), 1L)
  bad <- TRUE
  for (k in 1:4) expect_null(st$run("f", p))
  expect_identical(st$engine, "cpp")
  bad <- FALSE
  expect_length(st$run("f", p), 1L)
  bad <- TRUE
  for (k in 1:5) expect_null(st$run("f", p))
  expect_identical(st$engine, "r")
})

test_that("latent classes with an integrate() variable run in C++ and agree with the R path and the default path", {
  skip_if_not(torch::torch_is_installed())
  dat <- sead_data()
  dat$alpha_p <- c(1, 1)
  m <- jaba_model({
    p ~ dirichlet(alpha_p)
    d ~ normal(0, 2, dim = c(J, 2))
    la ~ normal(0, 1)
    cls ~ categorical(p, dim = N) |> enumerate()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item, cls[person]])
  })
  ini <- list(la = 0, d = cbind(seq(-1, 1, length.out = 6), seq(1, -1, length.out = 6)))
  sead_engines(m, dat, ini)
  o0 <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
  withr::local_options(jaba.torch.sead = TRUE)
  o1 <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
  x <- as.numeric(o0$par) + 0.05
  o0$refresh_centers(x)
  expect_equal(o1$fn(x), o0$fn(x), tolerance = 1e-9)
  expect_identical(o1$env$sead_state$engine, "cpp")
})

test_that("theta_rule = \"is\" refuses fewer than 32 points instead of replacing them", {
  skip_if_not(torch::torch_is_installed())
  m <- jaba_model({
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 16)
    y ~ bernoulli(logit = theta[person] + d[item])
  })
  dat <- sead_data(N = 20L)
  dat$y <- rep(0:1, length.out = length(dat$person))
  withr::local_options(jaba.torch.theta_rule = "is")
  expect_error(as_objective(m, dat), "at least 32 points")
  expect_equal(as_objective(m, dat, points = 64)$env$quad_info$points, 64L)
})

test_that("the psi layer row by row (default) is close to the general way and its gradient is consistent", {
  skip_if_not(torch::torch_is_installed())
  m <- jaba_model({
    la ~ normal(0, 1)
    ls ~ normal(0, 1)
    d ~ normal(0, exp(ls), dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  })
  p <- c(0.2, -0.3)
  mk <- function(rows) {
    withr::local_options(jaba.torch.sead = TRUE, jaba.torch.sead_cells = 500, jaba.torch.sead_rows = rows)
    o <- suppressMessages(as_objective(m, sead_data(), inits = list(la = 0, ls = 0), he_mode = "none"))
    h <- 1e-3
    fd <- vapply(1:2, \(k) {
      e <- replace(c(0, 0), k, h)
      (o$fn(p - 2 * e) - 8 * o$fn(p - e) + 8 * o$fn(p + e) - o$fn(p + 2 * e)) / (12 * h)
    }, numeric(1))
    out <- list(f = o$fn(p), g = o$gr(p), fd = fd)
    expect_identical(o$env$sead_state$engine, "cpp")
    out
  }
  a <- mk(TRUE)
  b <- mk(FALSE)
  # nodes held fixed in the Hessian of psi only: the two objectives differ a little, each has its own exact gradient
  expect_equal(a$f, b$f, tolerance = 1e-5)
  expect_gt(abs(a$f - b$f), 0)
  expect_equal(a$g, a$fd, tolerance = 1e-7)
  expect_equal(b$g, b$fd, tolerance = 1e-7)
})
