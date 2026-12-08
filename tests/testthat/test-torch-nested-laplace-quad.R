test_that("Tier-3a: 3-level school-student IRT (laplace + integrate) has exact IFT gradient and converges", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(601)
  S <- 6L
  n_per_s <- 10L
  N <- S * n_per_s
  J <- 5L
  sch_of_p <- rep(seq_len(S), each = n_per_s)
  u_s <- rnorm(S, 0, 0.7)
  th <- rnorm(N, u_s[sch_of_p], 1.0)
  b_true <- seq(-1.0, 1.0, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b_true[g$item]))
  dat <- list(
    y = y, person = g$person, item = g$item,
    sch = sch_of_p, S = S, N = N, J = J
  )

  m_3lvl <- jaba({
    b ~ normal(0, 3, dim = J)
    sd_s ~ pc_sd(2, 0.01)
    school ~ normal(0, sd_s, dim = S) |> laplace()
    theta ~ normal(school[sch], 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  inits <- list(b = rep(0, J), sd_s = 0.6)

  obj <- as_objective(m_3lvl, data = dat, inits = inits, bayes = TRUE)
  p0 <- obj$par
  g_ift <- obj$gr(p0)
  eps <- 1e-5
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj$fn(p0 + dp) - obj$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g_ift - g_fd)), 1e-6)

  f_ml <- suppressWarnings(m_3lvl |> fit(dat, method = "ml", inits = inits))
  expect_equal(f_ml$convergence, 0L)
  expect_true(is.finite(as.numeric(logLik(f_ml))))

  f_elgm <- suppressWarnings(m_3lvl |> fit(dat, method = "elgm", k = 2L, inits = inits))
  expect_equal(f_elgm$convergence, 0L)
  expect_true(is.finite(f_elgm$log_normconst))
})

test_that("Tier-3a: Crossed person-item IRT (laplace on items + integrate on persons) has exact IFT gradient", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(602)
  N <- 40L
  J <- 6L
  th <- rnorm(N, 0, 1)
  b_true <- rnorm(J, 0, 0.8)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)

  m_cross <- jaba({
    mu_b ~ normal(0, 3)
    sd_b ~ pc_sd(2, 0.01)
    b ~ normal(mu_b, sd_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  inits <- list(mu_b = 0, sd_b = 0.8)

  obj <- as_objective(m_cross, data = dat, inits = inits, bayes = FALSE)
  p0 <- obj$par
  g_ift <- obj$gr(p0)
  eps <- 1e-5
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj$fn(p0 + dp) - obj$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g_ift - g_fd)), 1e-6)

  f_ml <- suppressWarnings(m_cross |> fit(dat, method = "ml", inits = inits))
  expect_equal(f_ml$convergence, 0L)
  expect_true(is.finite(as.numeric(logLik(f_ml))))
})

test_that("dinvwish, dwish, and dald match analytical R formulas and exact FD gradients", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(603)
  dat <- list(
    y = rnorm(20, 1.5, 0.7),
    R = diag(2),
    zero = c(0, 0),
    u_obs1 = matrix(rnorm(12), 6, 2),
    u_obs = matrix(rnorm(12), 6, 2)
  )
  m_w <- jaba({
    mu ~ normal(0, 5)
    s ~ pc_sd(2, 0.01)
    S1 ~ wishart(nu = 4, Sigma = R)
    S2 ~ inv_wishart(nu = 5, Sigma = R)
    u_obs1 ~ multi_normal(zero, cov = S1, dim = 6)
    u_obs ~ multi_normal(zero, cov = S2, dim = 6)
    y ~ asymmetric_laplace(mu = mu, sigma = s, p = 0.3)
  })
  inits <- list(mu = 1.2, s = 0.8, S1 = diag(c(1.5, 1.2)), S2 = diag(c(0.8, 1.1)))

  obj_t <- as_objective(m_w, data = dat, inits = inits, bayes = TRUE)
  p0 <- obj_t$par
  p1 <- p0 + rnorm(length(p0), 0, 0.05)

  fd_grad <- function(p) {
    eps <- 1e-6
    vapply(seq_along(p), \(j) {
      dp <- numeric(length(p)); dp[j] <- eps
      (obj_t$fn(p + dp) - obj_t$fn(p - dp)) / (2 * eps)
    }, numeric(1))
  }
  expect_lt(max(abs(obj_t$gr(p0) - fd_grad(p0))), 1e-6)
  expect_lt(max(abs(obj_t$gr(p1) - fd_grad(p1))), 1e-6)

  # Direct density checks on non-diagonal SPD matrices
  td <- make_t_dist(list(n_x = 0L, xcache = list()))
  X <- matrix(c(1.5, 0.3, 0.3, 1.2), 2, 2)
  S <- matrix(c(2.0, -0.2, -0.2, 1.4), 2, 2)
  p <- 2L
  df_w <- 4
  r_dwish <- (df_w - p - 1) / 2 * log(det(X)) - 0.5 * sum(diag(solve(S, X))) -
    df_w * p / 2 * log(2) - df_w / 2 * log(det(S)) -
    (p * (p - 1) / 4 * log(pi) + sum(lgamma(df_w / 2 + (1 - seq_len(p)) / 2)))
  t_dwish <- as.numeric(td$dwish(tt(as.vector(X)), df_w, tt(as.vector(S)))$item())
  expect_lt(abs(t_dwish - r_dwish), 1e-12)

  df_iw <- 5
  r_dinvwish <- df_iw / 2 * log(det(S)) - (df_iw + p + 1) / 2 * log(det(X)) -
    0.5 * sum(diag(S %*% solve(X))) - df_iw * p / 2 * log(2) -
    (p * (p - 1) / 4 * log(pi) + sum(lgamma(df_iw / 2 + (1 - seq_len(p)) / 2)))
  t_dinvwish <- as.numeric(td$dinvwish(tt(as.vector(X)), df_iw, tt(as.vector(S)))$item())
  expect_lt(abs(t_dinvwish - r_dinvwish), 1e-12)

  y_val <- c(0.4, 2.1, -0.5)
  mu_val <- 1.1; sig_val <- 0.7; tau_val <- 0.3
  r_dald <- log(tau_val) + log(1 - tau_val) - log(sig_val) -
    0.5 * (abs((y_val - mu_val) / sig_val) + (2 * tau_val - 1) * ((y_val - mu_val) / sig_val))
  t_dald <- as.numeric(td$dald(tt(y_val), mu_val, sig_val, tau_val))
  expect_lt(max(abs(t_dald - r_dald)), 1e-12)
})
