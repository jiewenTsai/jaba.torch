# laplace() 疊在 integrate() 上（backend torch_laplace_quad）：逐單位對數概似、jaba_log_lik / jaba_cpo、Laplace IS 檢查
# 定義見 R/torch_laplace_quad_ll.R：ll_p(ψ, b) = log ∫ p(y_p | θ_p, b, ψ) p(θ_p) dθ_p，b 是共用的 Laplace 變數

lq_rasch_data <- function(N = 60L, J = 8L, seed = 11L, gaussian = FALSE) {
  set.seed(seed)
  d <- expand.grid(p = seq_len(N), i = seq_len(J))
  th <- rnorm(N)
  b <- rnorm(J)
  eta <- th[d$p] - b[d$i]
  y <- if (gaussian) rnorm(nrow(d), eta, 0.8) else rbinom(nrow(d), 1, plogis(eta))
  list(y = y, p = d$p, i = d$i, N = N, J = J)
}

test_that("torch_laplace_quad unit log-likelihood adds up to the Laplace objective and matches hand quadrature", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  dat <- lq_rasch_data()
  m <- jaba_model({
    mu_b ~ normal(0, 5)
    sd_b ~ half_normal(2)
    b ~ normal(mu_b, sd_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  f <- jaba_fit(m, dat, method = "ml")
  expect_identical(f$backend, "torch_laplace_quad")
  li <- f$objective$laplace_inner
  st <- li$state(f$par)
  b_hat <- as.numeric(li$unpack(st$u)$to(device = "cpu"))
  ll0 <- f$objective$env$unit_ll_draw(f$par, draw = FALSE)
  expect_length(ll0, dat$N)
  # 恆等式：-f(ψ, b̂) = Σ_p ll_p(ψ, b̂) + log p(b̂ | ψ)
  pl <- f$objective$env$program$par_list(f$par)
  lp_b <- sum(dnorm(b_hat, pl$mu_b, pl$sd_b, log = TRUE))
  expect_lt(abs(-as.numeric(st$f$to(device = "cpu")) - (sum(ll0) + lp_b)), 1e-8)
  # 手算：給定 b̂，每人 61 點 Gauss-Hermite
  gh <- statmod::gauss.quad.prob(61, "normal")
  Y <- matrix(NA_real_, dat$N, dat$J)
  Y[cbind(dat$p, dat$i)] <- dat$y
  A <- sapply(gh$nodes, \(t) {
    eta <- t - matrix(b_hat, dat$N, dat$J, byrow = TRUE)
    rowSums(Y * plogis(eta, log.p = TRUE) + (1 - Y) * plogis(eta, log.p = TRUE, lower.tail = FALSE))
  }) + matrix(log(gh$weights), dat$N, 61, byrow = TRUE)
  mx <- apply(A, 1, max)
  expect_lt(max(abs(ll0 - (mx + log(rowSums(exp(A - mx)))))), 1e-4)

  ll <- jaba_log_lik(f, S = 30L, seed = 3L)
  expect_equal(dim(ll), c(30L, dat$N))
  expect_true(all(is.finite(ll)))
  expect_lt(max(abs(ll - jaba_log_lik(f, S = 30L, seed = 3L))), 1e-6)
  cp <- jaba_cpo(f, log_lik = ll)
  expect_true(is.finite(cp$lpml))
  if (requireNamespace("loo", quietly = TRUE)) {
    lo <- suppressWarnings(loo::loo(ll, r_eff = rep(1, ncol(ll))))
    expect_true(is.finite(lo$estimates["elpd_loo", 1]))
  }
  # 逐單位分數不獨立：明確報錯
  expect_error(jaba_scores(f), "share the laplace")
  lc <- jaba_laplace_check(f, S = 60L)
  expect_s3_class(lc, "jaba_laplace_check")
  expect_true(is.finite(lc$delta) && is.finite(lc$delta_se))
})

test_that("jaba_laplace_check on torch_laplace_quad is zero when the inner Laplace is exact (Gaussian outcome)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- lq_rasch_data(gaussian = TRUE)
  m <- jaba_model({
    mu_b ~ normal(0, 5)
    sd_b ~ half_normal(2)
    s ~ half_normal(2)
    b ~ normal(mu_b, sd_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ normal(theta[p] - b[i], s)
  })
  f <- jaba_fit(m, dat, method = "ml")
  lc <- jaba_laplace_check(f, S = 50L, proposal = "gaussian")
  expect_lt(abs(lc$delta), 1e-6)
})

test_that("jaba_log_lik refuses unit-level laplace() effects and observations outside the integrate() units", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- lq_rasch_data()
  m_u <- jaba_model({
    b ~ normal(0, 3, dim = J)
    su ~ half_normal(1)
    u ~ normal(0, su, dim = N) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[p] + u[p] - b[i])
  })
  f_u <- suppressWarnings(jaba_fit(m_u, dat, method = "ml", control = list(iter.max = 30L)))
  expect_error(jaba_log_lik(f_u, S = 3L), "belong to a single integrate\\(\\) unit")
  dat_w <- c(dat, list(w = c(0.1, -0.4, 0.3)))
  m_w <- jaba_model({
    mw ~ normal(0, 5)
    bb ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    w ~ normal(mw, 1)
    y ~ bernoulli(logit = theta[p] - bb[i])
  })
  f_w <- jaba_fit(m_w, dat_w, method = "ml")
  expect_error(jaba_log_lik(f_w, S = 3L), "not inside any integrate\\(\\) unit")
})

test_that("quadrature batch shifts a per-unit index (theta[pid] next to theta[person])", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  set.seed(1)
  N <- 50L
  J <- 3L
  th <- rnorm(N)
  z <- 1 + 0.8 * th + rnorm(N, 0, 0.7)
  Y <- matrix(rbinom(N * J, 1, plogis(outer(th, rep(1, J)))), N, J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, z = z, pid = seq_len(N), person = g$person, y = as.vector(Y))
  m <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s ~ half_normal(3)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 21)
    y ~ bernoulli(logit = theta[person])
    z ~ normal(b0 + b1 * theta[pid], s)
  })
  q <- c(0.9, 0.7, 0.6)
  gh <- statmod::gauss.quad.prob(61, "normal")
  A <- sapply(gh$nodes, \(t) {
    eta <- matrix(t, N, J)
    rowSums(Y * plogis(eta, log.p = TRUE) + (1 - Y) * plogis(eta, log.p = TRUE, lower.tail = FALSE)) +
      dnorm(z, q[1] + q[2] * t, q[3], log = TRUE)
  }) + matrix(log(gh$weights), N, 61, byrow = TRUE)
  mx <- apply(A, 1, max)
  hand <- -sum(mx + log(rowSums(exp(A - mx))))
  ob <- as_objective(m, dat, bayes = FALSE)
  expect_lt(abs(ob$fn(q) - hand), 1e-6)
})
