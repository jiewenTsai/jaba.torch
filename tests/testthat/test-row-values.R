# A statement means one row at a time: min(x, 1) compares the value of a row with 1. The fit and jaba_simulate()
# evaluate all rows at once where the expression allows it, and must give the same numbers.
row_by_row <- function(e, grid, n, env) {
  v <- lapply(seq_len(n), \(k) as.numeric(eval(e, lapply(grid, `[`, k), env)))
  if (all(lengths(v) == 1L)) unlist(v) else do.call(rbind, v)
}

test_that("row_values() is the row by row value, or says that it does not know", {
  set.seed(1)
  n <- 50L
  env <- list2env(list(x = rnorm(n), v = rep(c(0, 0, 0, 0, 3), length.out = n), X = matrix(rnorm(n * 3), n), w = c(0.5, -1, 2), one = 1,
    id = sample(4L, n, TRUE), A = array(rnorm(4 * 3 * 2), c(4, 3, 2)), pooled = function(x) x - mean(x)), parent = jaba.ir::ir_fun_env())
  grid <- list(i = seq_len(n))
  known <- expression(x[i] + min(v[i], 1), max(x[i], 0, v[i]), min(v[i], x[i], one), ifelse(one == 1, x[i], 0) + 1, ifelse(v[i] > 1, log(v[i]), x[i]),
    sum(X[i, ]), mean(X[i, 1:2]) * x[i], prod(X[i, ]), max(X[i, ], x[i]), min(X[i, ]), X[i, ] %*% w, inprod(X[i, ], w), X[i, ] * x[i], X[i, 2],
    A[id[i], 2, 1], A[id[i], , 2], pmin(X[i, ], x[i]), sum(x) * x[i], mean(x[i]), sum(x[i], use), x[i]^2 / (1 + abs(x[i])), round(x[i], digits = 1),
    sum(X[1:3, 1:3]) * x[i], ilogit(x[i]), sum(X[i, ] * w), max(x) - x[i], x[i] + x, -x[i], !(v[i] > 1), exp(X[i, 1:2]), (x[i] > 0) & (v[i] > 0))
  env$use <- 0
  for (e in as.list(known)) {
    r <- jaba.torch:::row_values(e, grid, n, env)
    if (is.null(r)) expect_true(identical(e, quote(sum(x[i], use))), info = deparse1(e)) else expect_equal(r, row_by_row(e, grid, n, env), info = deparse1(e))
  }
  unknown <- expression(any(X[i, ] > 1), all(x[i] > 0), range(x[i])[1], var(X[i, ]), cumsum(X[i, ]), pooled(x[i]), rev(X[i, ]), x[i - 1], ifelse(i == 1, 0, x[i - 1]),
    x[X[i, 1] > 0], X[i, ] + X[i, 1:2], ifelse(x[i] > 0, X[i, ], 0), ifelse(one == 1, X[i, ], 0), if (x[i] > 0) 1 else 0, sort(X[i, ])[1], X[i:(i + 1), 1:2])
  for (e in as.list(unknown)) expect_null(jaba.torch:::row_values(e, grid, n, env), info = deparse1(e))
  # a function of the user with the name of a known one
  old <- options(jaba.ir.custom_funs = list(tanh = \(x) x - mean(x)))
  on.exit(options(old))
  expect_null(jaba.torch:::row_values(quote(tanh(x[i])), grid, n, env))
})

rare <- function() {
  set.seed(1)
  n <- 400L
  d <- list(N = 40L, R = 10L, person = rep(1:40, 10), rater = sample(10L, n, TRUE), x = rnorm(n), visits = integer(n), X = matrix(rnorm(3 * n), n))
  # 15 rows with visits, none of them the first or the last
  d$visits[c(30, 77, 101, 155, 199, 201, 222, 250, 277, 301, 333, 350, 361, 377, 390)] <- 1:15
  d$eta <- rnorm(40)[d$person] + rnorm(10, 0, 0.5)[d$rater]
  d
}
rare_fit <- function(d, e) {
  m <- eval(bquote(jaba_model({
    g ~ normal(0, 10)
    s_e ~ half_normal(2)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 5)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ normal(g * .(e) + theta[person] + u[rater], s_e, observed = TRUE)
  })))
  jaba_fit(m, d, method = "mml", threads = 1L, checks = FALSE)
}

test_that("a fit and its simulated data agree with the column computed by hand", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  old <- options(jaba.ir.custom_funs = list(up = function(x) if (x > 0) x else 0))
  on.exit(options(old))
  d <- rare()
  cases <- list(
    list(quote(min(visits, 1)), pmin(d$visits, 1)),
    list(quote((x + min(visits, 1))), d$x + pmin(d$visits, 1)),
    list(quote((x * sum(X[1:3, 1:3]))), d$x * sum(d$X[1:3, 1:3])),
    list(quote(up(visits)), d$visits)
  )
  for (k in seq_along(cases)) {
    d$z <- cases[[k]][[2L]]
    set.seed(2)
    d$y <- 1.5 * d$z + d$eta + rnorm(400L, 0, 0.3)
    a <- tryCatch(rare_fit(d, cases[[k]][[1L]]), error = \(e) conditionMessage(e))
    if (is.character(a)) {
      fail(a)
      next
    }
    b <- rare_fit(d, quote(z))
    expect_equal(as.numeric(logLik(a)), as.numeric(logLik(b)), tolerance = 1e-8, info = k)
    expect_equal(coef(a), coef(b), tolerance = 1e-6, info = k)
    # the same seed gives the same data
    expect_equal(jaba_simulate(a)[[1L]]$data$y, jaba_simulate(b)[[1L]]$data$y, tolerance = 1e-5, info = k)
  }
})

test_that("jaba_simulate() finds a function of the workspace that is not registered", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- rare()
  set.seed(2)
  d$y <- pmax(d$x, 0) + d$eta + rnorm(400L, 0, 0.3)
  assign("positive_part", \(x) pmax(x, 0), envir = globalenv())
  on.exit(rm("positive_part", envir = globalenv()))
  a <- rare_fit(d, quote(positive_part(x)))
  b <- rare_fit(d, quote(pmax(x, 0)))
  expect_equal(jaba_simulate(a)[[1L]]$data$y, jaba_simulate(b)[[1L]]$data$y, tolerance = 1e-6)
})

test_that("a function of the user that puts the rows together on a tensor is refused", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  # loops cannot be written out as one expression, so these are called with tensors
  old <- options(jaba.ir.custom_funs = list(
    down = function(x) {
      for (j in 1:2) x <- x + min(x, 0)
      x
    },
    fine = function(x, k) {
      for (j in 1:2) x <- x / k + 1
      x
    }))
  on.exit(options(old))
  d <- rare()
  d$y <- d$x + d$eta + rnorm(400L, 0, 0.3)
  expect_error(rare_fit(d, quote(down(g * x))), "`down\\(\\)` gives other numbers for all rows at once")
  a <- rare_fit(d, quote(fine(k = 2, x = g * x)))
  b <- rare_fit(d, quote((g * x / 4 + 1.5)))
  expect_equal(as.numeric(logLik(a)), as.numeric(logLik(b)), tolerance = 1e-8)
})
