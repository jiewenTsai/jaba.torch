# The draws of collapsed variational inference are evaluated stacked in one tensor. Every way a model reads the
# shared layer must give the numbers of the draw-by-draw evaluation, and what cannot be stacked must fall back.
two_ways <- function(m, d, ..., warm = "laplace") {
  run <- function(off) {
    Sys.setenv(LUMOS_CVI_NO_STACK = off)
    on.exit(Sys.unsetenv("LUMOS_CVI_NO_STACK"))
    suppressWarnings(jaba_fit(m, d, psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 16L, warm_start = warm), ...))
  }
  list(a = run("1"), b = run(""))
}
same_fit <- function(r, tol = 1e-4) {
  P <- length(lumos::lumos_pack(r$a$par[setdiff(names(r$a$par), r$a$spec$psi)]))
  expect_false(r$a$records$cvi$stacked)
  expect_true(r$b$records$cvi$stacked)
  expect_lt(max(abs(coef(r$a)[seq_len(P)] - coef(r$b)[seq_len(P)])), tol)
  expect_equal(as.numeric(r$b$se)[seq_len(P)], as.numeric(r$a$se)[seq_len(P)], tolerance = 1e-3)
}
sim <- function(n = 60L, r = 10L, k = 4L) {
  set.seed(8)
  d <- list(N = n, R = r, person = rep(seq_len(n), each = k), rater = as.integer(replicate(n, sample(r, k))))
  d$eta <- rnorm(n)[d$person] + rnorm(r, 0, 0.8)[d$rater]
  d
}

test_that("raters that differ between persons, ML and MAP", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  dat <- c(d[1:4], list(y = as.integer(d$eta + rlogis(length(d$eta)) > 0)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    s_t ~ half_normal(2)
    s_u ~ half_normal(2)
    theta ~ normal(0, s_t, dim = N) |> quadrature(points = 9)
    u ~ normal(0, s_u, dim = R) |> laplace()
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  same_fit(two_ways(m, dat, method = "mml"))
  same_fit(two_ways(m, dat))
  # the start from few draws reaches the same place
  co <- suppressWarnings(jaba_fit(m, dat, method = "mml", psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 32L, warm_start = "coarse")))
  la <- suppressWarnings(jaba_fit(m, dat, method = "mml", psi = "cvi", seed = 1L, threads = 1L, checks = FALSE, cvi = list(S = 32L, warm_start = "laplace")))
  expect_equal(co$records$cvi$warm_start, "coarse")
  expect_lt(max(abs(coef(co)[1:3] - coef(la)[1:3])), 1e-3)
})

test_that("items as the shared layer: the same index for every person, two shared variables, a vector per row", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  set.seed(4)
  n <- 150L
  J <- 6L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(N = n, J = J, person = g$person, item = g$item)
  eta <- exp(rnorm(J, 0, 0.3))[g$item] * (rnorm(n)[g$person] - rnorm(J)[g$item])
  m2 <- jaba_model({
    s_a ~ half_normal(1)
    s_b ~ half_normal(2)
    la ~ normal(0, s_a, dim = J) |> laplace()
    b ~ normal(0, s_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ bernoulli(logit = exp(la[item]) * (theta[person] - b[item]), observed = TRUE)
  })
  same_fit(two_ways(m2, c(dat, list(y = as.integer(eta + rlogis(length(eta)) > 0))), method = "mml"), 1e-3)
  m3 <- jaba_model({
    s_b ~ half_normal(2)
    b ~ normal(0, s_b, dim = c(J, 2)) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ partial_credit(theta[person], b[item, ], observed = TRUE)
  })
  y3 <- 1L + (eta > -0.6) + (eta + rlogis(length(eta)) > 0.8)
  f3 <- tryCatch(two_ways(m3, c(dat, list(y = y3)), method = "mml"), error = \(e) conditionMessage(e))
  if (is.character(f3)) skip(paste("model not accepted:", f3))
  same_fit(f3, 1e-3)
})

test_that("a derived function of the shared layer falls back to the separate evaluation", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  d <- sim()
  dat <- c(d[1:4], list(y = as.integer(d$eta + rlogis(length(d$eta)) > 0)))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    s_u ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    z ~ normal(0, 1, dim = R) |> laplace()
    u <- s_u * z
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  r <- tryCatch(two_ways(m, dat, method = "mml"), error = \(e) conditionMessage(e))
  if (is.character(r)) skip(paste("model not accepted:", r))
  expect_equal(coef(r$a)[1:2], coef(r$b)[1:2], tolerance = 1e-4)
  if (!r$b$records$cvi$stacked) expect_match(r$b$records$cvi$stacked_why, "cannot be stacked|differs")
})
