# The model marks a method for each latent variable. When the fit uses another one, it says so once, and print() repeats it
mk_data <- function() {
  set.seed(11)
  N <- 40L
  J <- 4L
  d <- list(N = N, J = J, S = 6L, R = 6L, person = rep(1:N, J), item = rep(1:J, each = N), school = rep_len(1:6, N), x = rnorm(N))
  d$rater <- sample(6L, N * J, TRUE)
  d$y <- rbinom(N * J, 1, plogis((0.5 * d$x + rnorm(N))[d$person] + rnorm(6, 0, 0.7)[d$school[d$person]] + rnorm(6, 0, 0.7)[d$rater]))
  d
}
# school and rater effects with the given marks; the first one is declared first
mk_model <- function(school, rater, theta = "quadrature(points = 5)", swap = FALSE, cut = FALSE) {
  s <- sprintf("u ~ normal(0, su, dim = S) |> %s", school)
  r <- sprintf("v ~ normal(0, sv, dim = R) |> %s", rater)
  txt <- c("b ~ normal(0, 2, dim = J)", if (cut) "g ~ normal(0, 1)", "su ~ half_normal(1)", "sv ~ half_normal(1)", if (swap) c(r, s) else c(s, r),
    sprintf("theta ~ normal(%s, 1, dim = N) |> %s", if (cut) "g * x + u[school]" else "u[school]", theta),
    "y ~ bernoulli(logit = theta[person] - b[item] - v[rater], observed = TRUE)")
  if (cut) txt[1L] <- paste(txt[1L], "|> cut()")
  eval(parse(text = paste(c("jaba_model({", txt, "})"), collapse = "\n"))[[1L]])
}
# the messages and warnings about marks
mk_said <- function(e) {
  out <- character()
  keep <- function(restart) function(c) {
    if (grepl("marked", conditionMessage(c))) out <<- c(out, stats::setNames(trimws(conditionMessage(c)), class(c)[length(class(c)) - 1L]))
    invokeRestart(restart)
  }
  val <- withCallingHandlers(e, message = keep("muffleMessage"), warning = keep("muffleWarning"))
  list(said = out, fit = val)
}
mk_fit <- function(m, d, ..., se = FALSE, checks = FALSE) mk_said(jaba_fit(m, d, threads = 1L, seed = 1L, se = se, checks = checks, ...))
mk_ready <- function() {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
}

test_that("laplace() and variational() on shared variables: one message, in either order, and the same numbers", {
  mk_ready()
  d <- mk_data()
  both <- mk_fit(mk_model("variational()", "variational()"), d)
  expect_length(both$said, 0L)
  expect_length(mk_fit(mk_model("laplace()", "laplace()"), d)$said, 0L)
  expect_length(mk_fit(mk_model("laplace()", "laplace()"), d, psi = "cvi")$said, 0L)
  for (swap in c(FALSE, TRUE)) {
    a <- mk_fit(mk_model("laplace()", "variational()", swap = swap), d)
    expect_length(a$said, 1L)
    expect_named(a$said, "message")
    expect_match(a$said, "jaba_fit: .*`u` is marked laplace\\(\\)")
    expect_match(a$said, "`v` is marked variational()", fixed = TRUE)
    expect_match(a$said, "collapsed variational inference for `[uv]`, `[uv]`. psi = \"laplace\" uses the Laplace approximation")
    if (!swap) expect_equal(coef(a$fit), coef(both$fit), tolerance = 1e-12)
    if (!swap) expect_equal(a$fit$value, both$fit$value, tolerance = 1e-12)
    out <- gsub(" +", " ", paste(capture.output(print(a$fit)), collapse = " "))
    expect_match(out, "marks: .*`u` is marked laplace\\(\\).*collapsed variational inference for")
  }
  # vi() is quoted as it was written
  expect_match(mk_fit(mk_model("vi()", "laplace()"), d)$said, "`u` is marked vi() and `v` is marked laplace()", fixed = TRUE)
  # the default checks do not repeat it
  expect_length(mk_fit(mk_model("laplace()", "variational()"), d, se = TRUE, checks = TRUE)$said, 1L)
})

test_that("psi = \"laplace\" on a model with variational() gives one warning, and jaba_draws() keeps the method", {
  mk_ready()
  d <- mk_data()
  m <- mk_model("laplace()", "variational()")
  a <- mk_fit(m, d, psi = "laplace", se = TRUE)
  expect_length(a$said, 1L)
  expect_named(a$said, "warning")
  expect_match(a$said, "`v` is marked variational(), but psi = \"laplace\" uses the Laplace approximation for all shared variables (`u`, `v`)", fixed = TRUE)
  expect_equal(coef(a$fit), coef(mk_fit(mk_model("laplace()", "laplace()"), d, se = TRUE)$fit), tolerance = 1e-12)
  expect_true(any(grepl("marks: `v`", a$fit$records$methods, fixed = TRUE)))
  # no points in the model: the default checks may refit with more points, and the warning still comes once
  expect_length(mk_fit(mk_model("laplace()", "variational()", theta = "quadrature()"), d, psi = "laplace", checks = TRUE)$said, 1L)
  dr <- mk_said(jaba_draws(a$fit, sampler = "mala", n_chains = 2L, n_warmup = 5L, n_samples = 5L, seed = 1L, threads = 1L))$fit
  expect_identical(dr$map_fit$spec$psi_method, "laplace")
  # the sampler has only the Laplace approximation for shared variables
  f <- mk_fit(m, d, se = TRUE)$fit
  said <- testthat::capture_messages(jaba_draws(f, sampler = "mala", n_chains = 2L, n_warmup = 5L, n_samples = 5L, seed = 1L, threads = 1L))
  expect_length(grep("the sampler integrates `u`, `v` by the Laplace approximation", said, fixed = TRUE), 1L)
})

test_that("a refit with more points says it once", {
  mk_ready()
  set.seed(1)
  d <- list(N = 30L, J = 6L, person = rep(1:30, 6), item = rep(1:6, each = 30))
  d$y <- rbinom(180, 1, plogis(rnorm(30)[d$person] - seq(-1, 1, length.out = 6)[d$item]))
  m <- jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> variational()
    y ~ bernoulli(logit = theta[person]^2 - b[item], observed = TRUE)
  })
  a <- mk_said(jaba_fit(m, d, method = "map", slope_prior = "model", threads = 1L))
  expect_identical(a$fit$records$refit$to, 61L)
  expect_length(a$said, 1L)
  expect_match(a$said, "`theta` is marked variational(), but method = \"map\" uses adaptive quadrature. method = \"elbo\"", fixed = TRUE)
})

test_that("a variational() variable of the units causes no message about the shared layer", {
  mk_ready()
  d <- mk_data()
  one <- jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> variational()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  # the default for this model is ELBO, the method that is written
  for (f in list(mk_fit(one, d), mk_fit(one, d, method = "elbo"))) {
    expect_length(f$said, 0L)
    expect_false(any(grepl("^marks", f$fit$records$methods)))
  }
  a <- mk_fit(one, d, method = "laplace")
  expect_match(a$said, "method = \"laplace\" uses the Laplace approximation", fixed = TRUE)
  # next to a shared laplace() variable: the shared one keeps its method, and only theta is named
  two <- jaba_model({
    b ~ normal(0, 2, dim = J)
    sv ~ half_normal(1)
    theta ~ normal(0, 1, dim = N) |> variational()
    v ~ normal(0, sv, dim = R) |> laplace()
    y ~ bernoulli(logit = theta[person] - b[item] - v[rater], observed = TRUE)
  })
  a <- mk_fit(two, d, method = "map")
  expect_length(a$said, 1L)
  expect_match(a$said, "`theta` is marked variational(), but method = \"map\" uses adaptive quadrature", fixed = TRUE)
  expect_no_match(a$said, "`v` is marked|One method")
  expect_true(any(grepl("`v`: Laplace approximation", a$fit$records$methods, fixed = TRUE)))
})

test_that("quadrature(points = ) with four latent variables per unit: Halton points are named", {
  mk_ready()
  set.seed(5)
  d <- list(N = 40L, p = rep(1:40, 4), it = rep(1:4, each = 40), z = rnorm(160))
  m <- jaba_model({
    b ~ normal(0, 2, dim = 4)
    w ~ normal(0, 1, dim = c(N, 4)) |> quadrature(points = 3)
    z ~ normal(b[it] + w[p, it] + 0.5 * w[p, 1] + 0.5 * w[p, 2] + 0.5 * w[p, 3] + 0.5 * w[p, 4], 1, observed = TRUE)
  })
  a <- mk_fit(m, d)
  expect_length(a$said, 1L)
  expect_match(a$said, "`w` is marked quadrature(points = ), but with 4 latent variables per unit the integral uses quasi-Monte Carlo", fixed = TRUE)
  b <- mk_fit(m, d, points = 3L)
  expect_length(b$said, 0L)
  expect_match(b$fit$records$methods[1L], "`w`: adaptive quadrature(3) in each of 4 dimensions", fixed = TRUE)
})

test_that("jaba_cut() names the method of both stages in one message", {
  mk_ready()
  d <- mk_data()
  cut <- function(m) mk_said(jaba_cut(m, d, se = "naive", threads = 1L))
  lap <- cut(mk_model("laplace()", "laplace()", cut = TRUE))
  expect_length(lap$said, 0L)
  for (swap in c(FALSE, TRUE)) {
    a <- cut(mk_model("laplace()", "variational()", swap = swap, cut = TRUE))
    expect_length(a$said, 1L)
    expect_match(a$said, "jaba_cut: `v` is marked variational\\(\\), but jaba_cut\\(\\) uses the Laplace approximation for all shared variables \\(`[uv]`, `[uv]`\\)")
    if (!swap) expect_equal(a$fit$par, lap$fit$par, tolerance = 1e-12)
    expect_match(paste(capture.output(print(a$fit)), collapse = " "), "stage 2, marks: `v` is marked", fixed = TRUE)
  }
  # the variable is in stage 2 only
  expect_length(cut(mk_model("variational()", "laplace()", cut = TRUE))$said, 1L)
})

test_that("jaba_score_check() says it once, not for each data set", {
  mk_ready()
  d <- mk_data()
  f <- mk_fit(mk_model("laplace()", "variational()"), d, se = TRUE)$fit
  a <- mk_said(jaba_score_check(f, nsim = 10L, n_draws = 20L, threads = 1L))
  expect_length(a$said, 1L)
  expect_match(a$said, "jaba_score_check: `u` is marked laplace()", fixed = TRUE)
  f <- mk_fit(mk_model("variational()", "variational()"), d, se = TRUE)$fit
  expect_length(mk_said(jaba_score_check(f, nsim = 10L, n_draws = 20L, threads = 1L))$said, 0L)
})
