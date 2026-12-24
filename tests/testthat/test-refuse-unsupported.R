# 引擎做不到的模式要在產生之前停下，並說改寫成什麼
ref_dat <- function() {
  set.seed(4)
  n <- 40L
  x <- rnorm(n)
  list(n = n, x = x, yy = 0.8 * x + rnorm(n), y = rbinom(n, 1, 0.5), N = 10L, J = 4L, p = rep(1:10, 4), i = rep(1:4, each = 10))
}

test_that("a vector in a scalar row stops, or gives the hand-computed estimate when the compiler pairs the values", {
  d <- ref_dat()
  exact <- sum(d$x * d$yy) / (sum(d$x^2) + 1)
  m <- jaba_model({ b ~ normal(0, 1); yy ~ normal(b * x, 1, observed = TRUE) })
  expect_equal(unname(coef(jaba_fit(m, d, threads = 1L))), exact, tolerance = 1e-6)
  m <- jaba_model({ b ~ normal(0, 1); yy ~ normal(b * x[1:n], 1, observed = TRUE) })
  r <- tryCatch(unname(coef(jaba_fit(m, d, threads = 1L))), error = conditionMessage)
  if (is.character(r)) expect_match(r, "each value of `yy` has one density.*Write it without the range|range 1:n gives several values") else expect_equal(r, exact, tolerance = 1e-6)
  m <- jaba_model({ a ~ lognormal(0, 1); k ~ normal(0, 1, dim = 2) |> ordered(); y3 ~ ordered_logistic(a * x[1:n], k, observed = TRUE) })
  d$y3 <- rep(1:3, length.out = d$n)
  r <- tryCatch({ jaba_fit(m, d, threads = 1L); "fitted" }, error = conditionMessage)
  expect_true(r == "fitted" || grepl("each value of `y3` has one density|range 1:n gives several values", r))
  # 每列一串數的合法寫法不受影響：內積
  d$X <- cbind(1, d$x)
  m <- jaba_model({ be ~ normal(0, 1, dim = 2); yy ~ normal(X %*% be, 1, observed = TRUE) })
  expect_equal(unname(coef(jaba_fit(m, d, threads = 1L))), as.numeric(solve(crossprod(d$X) + diag(2), crossprod(d$X, d$yy))), tolerance = 1e-5)
})

test_that("unknown integers stop unless they are summed over", {
  d <- ref_dat()
  for (r in list(quote(poisson(3, dim = N)), quote(poisson(3, dim = N) |> quadrature()), quote(poisson(3, dim = N) |> laplace()),
    quote(binomial(5, 0.5, dim = N)), quote(negative_binomial(2, 1, dim = N)))) {
    m <- eval(bquote(jaba_model({ b ~ normal(0, 1); k ~ .(r); yy ~ normal(b * k[p], 1, observed = TRUE) })))
    expect_error(jaba_fit(m, d, threads = 1L), "`k` is an unknown integer|`k`.*enumerate", info = deparse1(r))
  }
  # 有加總的整數變數：和手算的邊際密度的眾數相同
  m <- jaba_model({ b ~ normal(0, 1); k ~ categorical(c(0.3, 0.7), dim = N) |> enumerate(); yy ~ normal(b * k[p], 1, observed = TRUE) })
  nlp <- function(b) {
    L <- sapply(1:2, \(k) rowsum(dnorm(d$yy, b * k, 1, log = TRUE), d$p)) + rep(log(c(0.3, 0.7)), each = d$N)
    b^2 / 2 - sum(log(rowSums(exp(L))))
  }
  expect_equal(unname(coef(jaba_fit(m, d, threads = 1L))), optimize(nlp, c(-3, 3), tol = 1e-9)$minimum, tolerance = 1e-4)
})

test_that("hidden Markov and several class variables stop with what to write", {
  d <- ref_dat()
  m <- jaba_model({ b ~ normal(0, 1, dim = c(2, 2)); z ~ categorical(c(0.5, 0.5), dim = N) |> enumerate()
    w ~ categorical(c(0.5, 0.5), dim = N) |> enumerate(); yy ~ normal(b[z[p], w[p]], 1, observed = TRUE) })
  expect_error(jaba_fit(m, d), "only one enumerate\\(\\) variable.*`z`, `w`.*one class for every combination")
  m <- jaba_model({ b ~ normal(0, 1, dim = 2); p0 ~ dirichlet(c(1, 1)); P ~ dirichlet(c(1, 1), dim = 2)
    z ~ markov(p0, P, dim = c(N, J)) |> enumerate(); yy ~ normal(b[z[p, i]], 1, observed = TRUE) })
  expect_error(jaba_fit(m, d), "markov\\(\\)` \\(hidden Markov.*not supported here")
})

test_that("a density with a kink that depends on an integrated variable stops; quantile regression is fitted", {
  d <- ref_dat()
  for (r in list(quote(asymmetric_laplace(b + u[p], 1, 0.25, observed = TRUE)), quote(double_exponential(b + u[p], 1, observed = TRUE)))) {
    m <- eval(bquote(jaba_model({ b ~ normal(0, 1); u ~ normal(0, 1, dim = N) |> quadrature(); yy ~ .(r) })))
    expect_error(jaba_fit(m, d, threads = 1L), "density of `yy` has a kink.*`u`.*cond_gibbs", info = deparse1(r))
  }
  m <- jaba_model({ b ~ normal(0, 1); u ~ asymmetric_laplace(0, 1, 0.25, dim = N) |> quadrature(); yy ~ normal(b + u[p], 1, observed = TRUE) })
  expect_error(jaba_fit(m, d, threads = 1L), "density of `u` has a kink")
  m <- jaba_model({ b0 ~ normal(0, 100); b1 ~ normal(0, 100); yy ~ asymmetric_laplace(b0 + b1 * x, 0.3, 0.25, observed = TRUE) })
  loss <- function(b) { u <- d$yy - b[1] - b[2] * d$x; sum(u * (0.25 - (u < 0))) }
  fit <- suppressWarnings(coef(jaba_fit(m, d, threads = 1L)))
  best <- optim(c(0, 0), loss, control = list(maxit = 5000, reltol = 1e-14))$value
  expect_lt(loss(fit), best * 1.001)
})
