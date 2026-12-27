# Standard errors of models with laplace() effects: an SD estimated at 0, and parameters that the data do not determine
se_run <- function(expr) {
  said <- character()
  fit <- withCallingHandlers(expr, warning = \(w) {
    said <<- c(said, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(fit = fit, said = said)
}

test_that("an SD that is estimated at 0 does not stop the fit, and the other standard errors are those of lm()", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    m0 ~ normal(0, 9); g ~ normal(0, 9); ta ~ half_normal(5); sr ~ half_normal(5); e ~ half_normal(5)
    u ~ normal(0, ta, dim = 12) |> laplace()
    r ~ normal(0, sr, dim = 6) |> laplace()
    z ~ normal(m0 + g * x + u[sc] + r[rt], e, observed = TRUE)
  })
  # seed 17 stopped with "missing value where TRUE/FALSE needed"
  for (seed in c(1, 17)) {
    set.seed(seed)
    N <- 60
    x <- rnorm(N)
    d <- list(sc = rep(1:12, length.out = N), rt = sample(1:6, N, TRUE), x = x, z = .4 * x + rnorm(N))
    r <- se_run(jaba_fit(m, d, method = "mml", threads = 1L))
    ref <- lm(z ~ x, d)
    expect_lt(max(coef(r$fit)[c("ta", "sr")]), 1e-3)
    expect_equal(unname(coef(r$fit)[c("m0", "g")]), unname(coef(ref)), tolerance = 1e-3)
    expect_equal(unname(r$fit$se[c("m0", "g")]), unname(sqrt(diag(vcov(ref)) * (N - 2) / N)), tolerance = 1e-3)
    expect_match(r$said, "the likelihood is flat at the estimate of `ta`, `sr`", all = FALSE, fixed = TRUE)
  }
})

test_that("two predictors of which one is a function of the other: the fit is kept, without standard errors and with a warning", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    m0 ~ normal(0, 5); g ~ normal(0, 5); h ~ normal(0, 5); ss ~ half_normal(3); ev ~ half_normal(3)
    u ~ normal(0, ss, dim = G) |> laplace()
    y ~ normal(m0 + g * x + h * x2 + u[sc], ev, observed = TRUE)
  })
  one <- jaba_model({
    m0 ~ normal(0, 5); g ~ normal(0, 5); ss ~ half_normal(3); ev ~ half_normal(3)
    u ~ normal(0, ss, dim = G) |> laplace()
    y ~ normal(m0 + g * x + u[sc], ev, observed = TRUE)
  })
  # 2, 9 and 13 had standard errors around 1e11 and no warning
  for (seed in c(2, 9, 13)) {
    set.seed(seed)
    G <- 20
    N <- 200
    sc <- rep(1:G, length.out = N)
    x <- rnorm(N)
    u <- rnorm(G, 0, .7)
    d <- list(G = G, sc = sc, x = x, y = 1 + u[sc] + .3 * x + rnorm(N))
    r <- se_run(jaba_fit(m, c(d, list(x2 = 2 * x + 1)), method = "mml", threads = 1L))
    expect_null(r$fit$se)
    expect_match(r$said, "not positive definite.*The direction involves (h|g)", all = FALSE)
    expect_equal(r$fit$value, jaba_fit(one, d, method = "mml", threads = 1L)$value, tolerance = 1e-7)
  }
  # responses to items: this stopped with "system is computationally singular"
  irt <- jaba_model({
    b ~ normal(0, 9, dim = J) |> cut(); g ~ normal(0, 9); h ~ normal(0, 9); ta ~ half_normal(5); s ~ half_normal(5)
    u ~ normal(0, ta, dim = G) |> laplace()
    th ~ normal(g * x + h * x2 + u[sc], s, dim = N) |> quadrature()
    y ~ bernoulli(logit = th[id] - b[it], observed = TRUE)
  })
  set.seed(1)
  N <- 200
  J <- 4
  id <- rep(1:N, J)
  it <- rep(1:J, each = N)
  sc <- rep(1:G, length.out = N)
  x <- rnorm(N)
  th <- .4 * x + rnorm(G, 0, .6)[sc] + rnorm(N)
  d <- list(N = N, J = J, G = G, id = id, it = it, sc = sc, x = x, x2 = 2 * x, y = rbinom(N * J, 1, plogis(th[id] - seq(-1, 1, length.out = J)[it])))
  r <- se_run(suppressMessages(jaba_cut(irt, d, threads = 1L)))
  expect_identical(r$fit$se_kind, "none")
  expect_match(r$said, "not positive definite", all = FALSE)
  irt$expr[[2]] <- quote(b ~ normal(0, 9, dim = J))
  r <- se_run(jaba_fit(irt, d, method = "mml", threads = 1L))
  expect_null(r$fit$se)
  expect_match(r$said, "not positive definite", all = FALSE)
})

test_that("jaba_cut() with one or two SDs estimated at 0", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    b ~ normal(0, 9, dim = J) |> cut(); g ~ normal(0, 9); ta ~ half_normal(5); sr ~ half_normal(5); s ~ half_normal(5)
    u ~ normal(0, ta, dim = 15) |> laplace()
    r ~ normal(0, sr, dim = 6) |> laplace()
    th ~ normal(g * x + u[sc] + r[cl], s, dim = N) |> quadrature()
    y ~ bernoulli(logit = th[id] - b[it], observed = TRUE)
  })
  # 4 stopped in the standard errors of stage 2; 10 when an SD at 0 was on its lower bound as well
  for (seed in c(4, 10)) {
    set.seed(seed)
    N <- 200
    J <- 5
    id <- rep(1:N, J)
    it <- rep(1:J, each = N)
    x <- rnorm(N)
    th <- .4 * x + rnorm(N)
    d <- list(N = N, J = J, id = id, it = it, x = x, sc = rep(1:15, length.out = N), cl = sample(1:6, N, TRUE),
      y = rbinom(N * J, 1, plogis(th[id] - seq(-1, 1, length.out = J)[it])))
    r <- se_run(suppressMessages(jaba_cut(m, d, threads = 1L)))
    s <- summary(r$fit)
    s <- s[match(c("g", "s", "ta", "sr"), s$par), ]
    expect_true(all(is.finite(s$se)))
    expect_true(all(s$se[1:2] > 0.03 & s$se[1:2] < 0.5))
    expect_true(all(s$se[s$estimate < 1e-3] == 0))
  }
})

test_that("school effects and parameters of which only the product is determined: no standard errors and a warning", {
  skip_if_not_installed("lumos")
  # free slopes with a free SD of the latent variable; these seeds had SEs of s of 0.9, 6.3 and 5.2 and no warning
  m <- jaba_model({
    a ~ normal(0, 9, dim = J); b ~ normal(0, 9, dim = J); s ~ half_normal(9); su ~ half_normal(9); g ~ normal(0, 9)
    u ~ normal(0, su, dim = G) |> laplace()
    th ~ normal(g * x + u[sc], s, dim = P) |> quadrature()
    y ~ bernoulli(logit = a[it] * th[id] - b[it], observed = TRUE)
  })
  for (seed in 1:3) {
    set.seed(seed)
    P <- 300
    J <- 6
    G <- 15
    id <- rep(1:P, J)
    it <- rep(1:J, each = P)
    sc <- rep(1:G, length.out = P)
    x <- rnorm(P)
    th <- .5 * x + rnorm(G, 0, .5)[sc] + rnorm(P)
    d <- list(P = P, J = J, G = G, id = id, it = it, sc = sc, x = x, y = rbinom(P * J, 1, plogis(th[id] - seq(-1, 1, length.out = J)[it])))
    r <- se_run(jaba_fit(m, d, method = "mml", threads = 1L, inits = list(a = rep(1, J))))
    expect_null(r$fit$se)
    expect_match(r$said, "not positive definite.*no standard errors", all = FALSE)
  }
})

test_that("an SD estimated at 0 gives the warning with method = \"laplace\" as well", {
  skip_if_not_installed("lumos")
  m <- jaba_model({
    b ~ normal(0, 9, dim = J); s ~ half_normal(5)
    th ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(th[id] + b[it], 1, observed = TRUE)
  })
  set.seed(11)
  N <- 100
  J <- 10
  rnorm(N)
  d <- list(N = N, J = J, id = rep(1:N, J), it = rep(1:J, each = N), y = rnorm(N * J))
  # its sandwich standard error was 0.34 on the log scale
  for (method in c("laplace", "mml")) expect_warning(jaba_fit(m, d, method = method, threads = 1L), "the likelihood is flat at the estimate of `s`", fixed = TRUE)
  d$y <- d$y + rnorm(N)[d$id]
  expect_silent(jaba_fit(m, d, method = "laplace", threads = 1L))
})
