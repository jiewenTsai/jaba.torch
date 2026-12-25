# print() 與 summary() 說明每個潛在變項的方法、生效的先驗與標準誤的意義；Laplace 的效果觀察值太少時提醒
ml_dat <- function(N = 60L, J = 6L) {
  set.seed(3)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  d$y <- rbinom(nrow(d), 1, plogis(rnorm(N)[d$person] - seq(-1, 1, length.out = J)[d$item]))
  c(as.list(d), list(N = N, J = J))
}

test_that("the methods and the active slope prior are printed, also by summary()", {
  skip_if_not_installed("lumos")
  d <- ml_dat()
  m <- jaba_model({ a ~ lognormal(0, 1, dim = J); b ~ normal(0, 2, dim = J); theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) })
  f <- jaba_fit(m, d, threads = 1L)
  flat <- function(x) gsub(" +", " ", paste(capture.output(print(x)), collapse = " "))
  for (out in list(flat(f), flat(summary(f)))) {
    expect_match(out, "`theta`: adaptive quadrature(9)", fixed = TRUE)
    expect_match(out, "slope prior: floating, log `a`", fixed = TRUE)
    expect_match(out, "`a ~ lognormal(0, 1)` in the model is not used", fixed = TRUE)
    expect_match(out, "a Laplace approximation of the posterior", fixed = TRUE)
  }
  expect_s3_class(summary(f), "data.frame")
  g <- jaba_fit(m, d, threads = 1L, slope_prior = "model", se = FALSE)
  expect_match(flat(g), "slope prior: the model's, `a ~ lognormal(0, 1)`", fixed = TRUE)
  h <- jaba_fit(m, d, threads = 1L, method = "mml", se = FALSE, checks = FALSE)
  expect_no_match(flat(h), "slope prior")
})

test_that("boundary lines name the term or the reason for none", {
  d <- ml_dat()
  lines <- function(m, ...) paste(jaba_fit(m, d, threads = 1L, se = FALSE, checks = FALSE, ...)$records$methods, collapse = " ")
  m <- jaba_model({ b ~ normal(0, 2, dim = J); s ~ half_normal(1); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) })
  expect_match(lines(m), "boundary: log SD added to the log density for `s`", fixed = TRUE)
  expect_match(lines(m, boundary = FALSE), "boundary: no term added: boundary = FALSE", fixed = TRUE)
  expect_match(lines(m, jacobian = TRUE), "no term added: the objective includes the Jacobian", fixed = TRUE)
  m <- jaba_model({ b ~ normal(0, 2, dim = J); s ~ gamma(2, 1); theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE) })
  expect_match(lines(m), "no term added: the prior `gamma(2, 1)` of `s` already has density 0", fixed = TRUE)
})

test_that("Laplace effects with few binary observations warn with the count", {
  set.seed(9)
  d <- list(G = 40L, g = rep(1:40, each = 2L), y = rbinom(80, 1, 0.5))
  m <- jaba_model({ mu ~ normal(0, 2); s ~ half_normal(1); u ~ normal(0, s, dim = G) |> laplace(); y ~ bernoulli(logit = mu + u[g], observed = TRUE) })
  expect_warning(f <- jaba_fit(m, d, threads = 1L), "40 effects have a median of 2 binary observations.*quadrature\\(\\)")
  expect_identical(unname(f$records$laplace_counts$u), c(2, 2, 2, 40))
  d10 <- list(G = 8L, g = rep(1:8, each = 10L), y = d$y)
  expect_no_warning(jaba_fit(m, d10, threads = 1L))
  # binomial 的一列算 n 個；常態資料不算
  cnt <- function(m, d, v) jaba.torch:::jaba_binary_counts(m, d, v)
  mb <- jaba_model({ mu ~ normal(0, 2); s ~ half_normal(1); u ~ normal(0, s, dim = G) |> laplace(); r ~ binomial(nn, logit = mu + u, observed = TRUE) })
  expect_equal(cnt(mb, list(G = 3L, r = c(1, 2, 3), nn = c(4, 5, 6)), "u"), c(4, 5, 6))
  mn <- jaba_model({ mu ~ normal(0, 2); s ~ half_normal(1); u ~ normal(0, s, dim = G) |> laplace(); r ~ normal(mu + u, 1, observed = TRUE) })
  expect_null(cnt(mn, list(G = 3L, r = c(1, 2, 3)), "u"))
})
