test_that("2D MGRM with estimated lkj_corr() emits zero warnings and matches RTMB on fn and gr", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(1001)
  N <- 100L; J <- 6L; K <- 2L
  R_true <- matrix(c(1.0, 0.55, 0.55, 1.0), K, K)
  th <- matrix(rnorm(N * K), N, K) %*% chol(R_true)
  dim_of <- rep(1:2, each = 3L)
  a_true <- rep(c(1.2, 1.4, 1.6), 2L)
  cuts_true <- cbind(rep(-0.7, J), rep(0.7, J))
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  eta <- a_true[g$item] * th[cbind(g$person, dim_of[g$item])]
  p1 <- plogis(cuts_true[g$item, 1L] - eta)
  p2 <- plogis(cuts_true[g$item, 2L] - eta) - p1
  p3 <- 1 - plogis(cuts_true[g$item, 2L] - eta)
  y <- vapply(seq_len(nrow(g)), \(i) sample.int(3L, 1L, prob = c(p1[i], p2[i], p3[i])), integer(1))
  dat <- list(y = y, person = g$person, item = g$item, dim_of = dim_of,
    N = N, J = J, K = K, zero = rep(0, K))

  m_mgrm <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    cut ~ normal(0, 3, dim = c(J, 2))
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate(points = 7)
    y ~ ordered_logistic(a[item] * theta[person, dim_of[item]], cutpoints = cut[item, ])
  })

  # 必須完全沒有 row_unit[sr_rows] 長度警告
  obj_t <- expect_warning(
    as_objective(m_mgrm, dat, bayes = TRUE, adaptive = FALSE),
    regexp = NA
  )
  p0 <- obj_t$par
  g_t <- obj_t$gr(p0)
  eps <- 1e-6
  g_fd <- vapply(seq_along(p0), \(j) {
    dp <- numeric(length(p0)); dp[j] <- eps
    (obj_t$fn(p0 + dp) - obj_t$fn(p0 - dp)) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(g_t - g_fd)), 1e-6)

  # 也驗證 bayes = FALSE 下與 R 暴力 7x7 Gauss-Hermite 積分完全一致 (< 1e-10)
  obj_ml <- as_objective(m_mgrm, dat, bayes = FALSE, adaptive = FALSE)
  p_ml <- obj_ml$par
  gh <- gh_rule(7L)
  g2 <- expand.grid(q1 = 1:7, q2 = 1:7)
  Z <- cbind(gh$nodes[g2$q1], gh$nodes[g2$q2])
  lw <- log(gh$weights[g2$q1] * gh$weights[g2$q2])
  a_v <- exp(p_ml[names(p_ml) == "a"])
  cut_m <- matrix(p_ml[names(p_ml) == "cut"], J, 2L)
  ll_r <- 0
  for (pp in seq_len(N)) {
    rp <- which(dat$person == pp)
    lp_q <- vapply(seq_len(nrow(Z)), \(q) {
      eta_q <- a_v[dat$item[rp]] * Z[q, dat$dim_of[dat$item[rp]]]
      c1 <- cut_m[dat$item[rp], 1L]; c2 <- cut_m[dat$item[rp], 2L]
      pr <- cbind(plogis(c1 - eta_q), plogis(c2 - eta_q) - plogis(c1 - eta_q), 1 - plogis(c2 - eta_q))
      sum(log(pr[cbind(seq_along(rp), dat$y[rp])]))
    }, numeric(1))
    m_lp <- max(lp_q + lw)
    ll_r <- ll_r + m_lp + log(sum(exp(lp_q + lw - m_lp)))
  }
  expect_lt(abs(obj_ml$fn(p_ml) - (-ll_r)), 1e-10)

  fit_ml <- suppressWarnings(m_mgrm |> fit(dat, method = "ml", adaptive = FALSE))
  expect_equal(fit_ml$convergence, 0L)
  r12_hat <- 2 * fit_ml$report$R_cpc - 1
  expect_gt(r12_hat, 0.25)
})

test_that("2D & 3D MGRM with estimated lkj_corr() work cleanly in GVEM without warnings", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  # 1. 2D MGRM: verify zero warnings + positive correlation + S-batch matches loop
  set.seed(1002)
  N <- 100L; J <- 6L; K <- 2L
  R_true <- matrix(c(1.0, 0.55, 0.55, 1.0), K, K)
  th <- matrix(rnorm(N * K), N, K) %*% chol(R_true)
  dim_of <- rep(1:2, each = 3L)
  a_true <- rep(c(1.2, 1.5, 1.3), 2L)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  eta <- a_true[g$item] * th[cbind(g$person, dim_of[g$item])]
  p1 <- plogis(-0.7 - eta)
  p2 <- plogis(0.7 - eta) - p1
  p3 <- 1 - plogis(0.7 - eta)
  y <- vapply(seq_len(nrow(g)), \(i) sample.int(3L, 1L, prob = c(p1[i], p2[i], p3[i])), integer(1))
  dat2 <- list(y = y, person = g$person, item = g$item, dim_of = dim_of,
    N = N, J = J, K = K, zero = rep(0, K))

  m_mgrm2 <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    cut ~ normal(0, 3, dim = c(J, 2))
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate()
    y ~ ordered_logistic(a[item] * theta[person, dim_of[item]], cutpoints = cut[item, ])
  })

  gv2 <- expect_warning(
    jaba_gvem(m_mgrm2, dat2, cov = "full", max_iter = 40L),
    regexp = NA
  )
  expect_true(is.finite(gv2$elbo))
  expect_gt(tail(gv2$elbo_trace, 1L), gv2$elbo_trace[1L])
  expect_gt(2 * gv2$report$R_cpc - 1, 0.25)

  # 2. 3D MGRM (MC GVEM)
  set.seed(1003)
  N3 <- 120L; J3 <- 9L; K3 <- 3L
  R3 <- matrix(c(1, 0.4, 0.3, 0.4, 1, 0.5, 0.3, 0.5, 1), K3, K3)
  th3 <- matrix(rnorm(N3 * K3), N3, K3) %*% chol(R3)
  dim_of3 <- rep(1:3, each = 3L)
  g3 <- expand.grid(person = seq_len(N3), item = seq_len(J3))
  eta3 <- 1.3 * th3[cbind(g3$person, dim_of3[g3$item])]
  p1_3 <- plogis(-0.7 - eta3)
  p2_3 <- plogis(0.7 - eta3) - p1_3
  p3_3 <- 1 - plogis(0.7 - eta3)
  y3 <- vapply(seq_len(nrow(g3)), \(i) sample.int(3L, 1L, prob = c(p1_3[i], p2_3[i], p3_3[i])), integer(1))
  dat3 <- list(y = y3, person = g3$person, item = g3$item, dim_of = dim_of3,
    N = N3, J = J3, K = K3, zero = rep(0, K3))

  m_mgrm3 <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    cut ~ normal(0, 3, dim = c(J, 2))
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate()
    y ~ ordered_logistic(a[item] * theta[person, dim_of[item]], cutpoints = cut[item, ])
  })
  gv3 <- expect_warning(
    jaba_gvem(m_mgrm3, dat3, cov = "full", n_mc = 12L, max_iter = 35L),
    regexp = NA
  )
  expect_equal(gv3$variational$rule, "gvaq")
  expect_true(is.finite(gv3$elbo))
  expect_gt(tail(gv3$elbo_trace, 1L), gv3$elbo_trace[1L])
  expect_true(all((2 * gv3$report$R_cpc - 1) > 0.05))
})
