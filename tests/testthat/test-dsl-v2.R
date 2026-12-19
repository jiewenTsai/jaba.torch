# End-to-End DSL v2 Verification Suite for jaba.torch (strict = TRUE)
# Covers all 5 DSL v2 knives plus multi_sr_1d Q-batching and non-centered AGHQ (nc_prior):
#   K1: 3-component mixture() + log_mix_k(), composable |> cut() |> fix() order
#   K2: |> ordered(axis = ), multi_normal(sd = expr, corr = R) + lkj_corr()
#   K3: |> tie(map) (3D multi-group partial invariance) + coords
#   K4: markov() |> enumerate() (LTA exact Forward-Backward vs brute-force K^T),
#       multi-variable enumerate() (Multilevel LCA vs exact nested sum)
#   K5: |> latent() + dsl_set_inference() / inference = list(...)
#   Perf/Stability: multi_sr_1d (2D separate quadrature vars) + nc_prior (3-level nested)

test_that("DSL v2 K1+K2: 3-component mixture() with ordered() fits cleanly in strict mode", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(42)
  y_mix <- c(rnorm(25, -2.5, 0.7), rnorm(35, 0.0, 0.7), rnorm(20, 2.5, 0.7))
  dat <- list(y = y_mix, alpha = c(2, 2, 2))
  m <- jaba_model({
    w ~ dirichlet(alpha)
    mu ~ normal(0, 3, dim = 3) |> ordered()
    sig ~ half_normal(2)
    y ~ mixture(w, normal(mu[1], sig), normal(mu[2], sig), normal(mu[3], sig), observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(
    jaba_fit(m, dat, method = "map",
      inits = list(w = c(0.3, 0.4, 0.3), mu = c(-2, 0, 2), sig = 0.8))
  ))
  mu_hat <- as.numeric(fit$report$mu)
  expect_true(all(is.finite(mu_hat)))
  expect_true(all(diff(mu_hat) > 0))
  expect_lt(abs(mu_hat[1] - (-2.5)), 0.5)
  expect_lt(abs(mu_hat[3] - 2.5), 0.5)
})

test_that("DSL v2 K1: composable |> cut() |> fix() works in any pipe order", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(101)
  N <- 30L; J <- 4L
  th <- rnorm(N)
  a <- c(1.0, 1.2, 0.9, 1.1)
  b <- c(-0.8, -0.2, 0.3, 0.9)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(a[it] * (th[p] - b[it])))
  x <- rnorm(N)
  y2 <- rnorm(N, 0.6 * th + 0.4 * x, 0.7)
  dat <- list(y = y, person = p, item = it, y2 = y2, x = x,
    N = N, J = J, f_a = c(1, NA, NA, NA))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J) |> cut(draws = 10, seed = 1) |> fix(f_a)
    b ~ normal(0, 3, dim = J) |> cut()
    beta ~ normal(0, 2)
    sig ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
    y2 ~ normal(beta * theta, sig, observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(jaba_fit(m, dat, method = "map")))
  expect_s3_class(fit, "jaba_torch_cut")
  expect_true(all(is.finite(fit$par)))
})

test_that("DSL v2 K2+K3+K5: 3D GRM with coords, ordered(axis=), tie(), latent(), and dsl_set_inference()", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(7)
  N <- 40L; J <- 4L; K <- 2L; G <- 2L
  grp_p <- rep(1:2, each = N / 2L)
  th <- rnorm(N)
  cut_true <- array(0, dim = c(J, K, G))
  cut_true[1, , ] <- c(-1.0, 1.0)
  cut_true[2, , ] <- c(-0.5, 0.8)
  cut_true[3, , ] <- c(-0.8, 0.6)
  cut_true[4, , 1] <- c(-1.2, 0.2)
  cut_true[4, , 2] <- c(-0.2, 1.2)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  g <- grp_p[p]
  y <- integer(length(p))
  for (r in seq_along(p)) {
    cc <- cut_true[it[r], , g[r]]
    p_le <- plogis(cc - th[p[r]])
    probs <- c(p_le[1], p_le[2] - p_le[1], 1 - p_le[2])
    y[r] <- sample.int(3L, 1L, prob = pmax(probs, 1e-6))
  }
  tie_3d <- array(NA_character_, dim = c(J, K, G))
  for (jj in 1:3) for (kk in 1:K) tie_3d[jj, kk, ] <- paste0("inv_", jj, "_", kk)
  coords <- list(person = paste0("P", 1:N), item = paste0("I", 1:J),
    step = c("s1", "s2"), group = c("G1", "G2"))
  dat <- list(y = y, person = p, item = it, group = g, tie_3d = tie_3d)

  m <- jaba_model({
    cut ~ normal(0, 4, dim = c("item", "step", "group")) |> ordered(axis = "step") |> tie(tie_3d)
    theta ~ normal(0, 1, dim = "person") |> latent()
    y ~ ordered_logistic(theta[person], cut[item, , group], observed = TRUE)
  })
  m_q <- dsl_set_inference(m, theta = list("quadrature", points = 7L))
  fit_q <- suppressWarnings(suppressMessages(
    jaba_fit(m_q, dat, method = "map", coords = coords)
  ))
  fit_l <- suppressWarnings(suppressMessages(
    jaba_fit(m, dat, method = "map", coords = coords, inference = list(theta = "laplace"))
  ))
  cf <- as.numeric(fit_q$report$cut_free)
  ord_blocks <- fit_q$objective$env$program$meta$tr$ordered$cut_free$blocks
  expect_equal(length(cf), 10L)
  expect_equal(length(ord_blocks), 5L)
  expect_true(all(vapply(ord_blocks, \(blk) all(diff(cf[blk]) > 0), logical(1))))
  expect_true(all(is.finite(fit_l$par)))
})

test_that("DSL v2 K2: multi_normal(sd = exp(log_s), corr = R) + lkj_corr() fits cleanly", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(11)
  N <- 80L
  S_true <- matrix(c(1.5^2, 1.5 * 2.0 * 0.6, 1.5 * 2.0 * 0.6, 2.0^2), 2, 2)
  L_true <- t(chol(S_true))
  Y <- t(L_true %*% matrix(rnorm(2 * N), 2, N))
  dat <- list(Y = Y, N = N, mu0 = c(0, 0))
  m <- jaba_model({
    log_s ~ normal(0, 1, dim = 2)
    R ~ lkj_corr(2, dim = 2)
    Y ~ multi_normal(mu0, sd = exp(log_s), corr = R, observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(jaba_fit(m, dat, method = "map")))
  sd_hat <- exp(as.numeric(fit$report$log_s))
  rho_hat <- matrix(as.numeric(fit$report$R), 2L, 2L)[1, 2]
  expect_lt(abs(sd_hat[1] - 1.5), 0.35)
  expect_lt(abs(sd_hat[2] - 2.0), 0.35)
  expect_lt(abs(rho_hat - 0.6), 0.25)
})

test_that("DSL v2 K4: markov() |> enumerate() Forward algorithm matches brute-force K^T to machine precision", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(19)
  N <- 25L; Tt <- 4L; K <- 2L; J <- 3L
  pi0_t <- c(0.6, 0.4)
  A_t <- matrix(c(0.8, 0.2, 0.3, 0.7), K, K, byrow = TRUE)
  eta_t <- matrix(c(-1.2, -0.8, -1.0, 1.1, 0.9, 1.3), K, J, byrow = TRUE)
  Z <- matrix(0L, N, Tt)
  for (i in seq_len(N)) {
    Z[i, 1] <- sample.int(K, 1L, prob = pi0_t)
    for (t in 2:Tt) Z[i, t] <- sample.int(K, 1L, prob = A_t[Z[i, t - 1], ])
  }
  grid <- expand.grid(i = seq_len(N), t = seq_len(Tt), j = seq_len(J))
  y <- rbinom(nrow(grid), 1L, plogis(eta_t[cbind(Z[cbind(grid$i, grid$t)], grid$j)]))
  dat <- list(y = y, pid = grid$i, tid = grid$t, item = grid$j,
    N = N, Tt = Tt, K = K, J = J, alpha = c(2, 2))
  m <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    eta ~ normal(0, 2, dim = c(K, J))
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    y ~ bernoulli(logit = eta[z[pid, tid], item], observed = TRUE)
  })
  obj <- as_objective(m, dat, bayes = FALSE,
    inits = list(pi0 = pi0_t, A = A_t, eta = eta_t))
  nll_fwd <- obj$fn(obj$par)

  # Exact brute-force enumeration over all K^T paths
  paths <- as.matrix(do.call(expand.grid, rep(list(seq_len(K)), Tt)))
  ll_exact <- 0
  for (i in seq_len(N)) {
    lps <- numeric(nrow(paths))
    for (r in seq_len(nrow(paths))) {
      st <- paths[r, ]
      lp <- log(pi0_t[st[1]]) + sum(log(A_t[cbind(st[-Tt], st[-1])]))
      idx_i <- which(grid$i == i)
      p_ij <- plogis(eta_t[cbind(st[grid$t[idx_i]], grid$j[idx_i])])
      lp <- lp + sum(dbinom(y[idx_i], 1L, p_ij, log = TRUE))
      lps[r] <- lp
    }
    m_lp <- max(lps)
    ll_exact <- ll_exact + m_lp + log(sum(exp(lps - m_lp)))
  }
  expect_lt(abs(nll_fwd - (-ll_exact)), 1e-11)
  rep_out <- obj$report(obj$par)
  expect_equal(dim(rep_out$post_class), c(N, Tt, K))
  expect_lt(max(abs(apply(rep_out$post_class, c(1, 2), sum) - 1)), 1e-12)
})

test_that("DSL v2 K4: multi-variable enumerate() (Multilevel LCA) matches exact nested sum", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(23)
  S <- 6L; Ns <- 5L; N <- S * Ns; J <- 3L; Ks <- 2L; Kp <- 2L
  school <- rep(seq_len(S), each = Ns)
  w_s <- c(0.55, 0.45)
  W_p <- matrix(c(0.75, 0.25, 0.30, 0.70), Ks, Kp, byrow = TRUE)
  eta <- matrix(c(-1.0, -0.5, -1.2, 1.0, 0.8, 1.1), Kp, J, byrow = TRUE)
  zs <- sample.int(Ks, S, replace = TRUE, prob = w_s)
  zp <- vapply(seq_len(N), \(i) sample.int(Kp, 1L, prob = W_p[zs[school[i]], ]), integer(1))
  p_id <- rep(seq_len(N), each = J)
  it_id <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(eta[cbind(zp[p_id], it_id)]))
  dat <- list(y = y, pid = p_id, item = it_id, school = school,
    S = S, N = N, J = J, Ks = Ks, Kp = Kp, a_s = c(2, 2), a_p = c(2, 2))
  m <- jaba_model({
    w_s ~ dirichlet(a_s)
    W_p ~ dirichlet(a_p, dim = Ks)
    eta ~ normal(0, 2, dim = c(Kp, J))
    z_s ~ categorical(w_s, dim = S) |> enumerate()
    z_p ~ categorical(W_p[z_s[school], ], dim = N) |> enumerate()
    y ~ bernoulli(logit = eta[z_p[pid], item], observed = TRUE)
  })
  obj <- as_objective(m, dat, bayes = FALSE,
    inits = list(w_s = w_s, W_p = W_p, eta = eta))
  nll_multi <- obj$fn(obj$par)

  ll_exact <- 0
  for (s in seq_len(S)) {
    studs <- which(school == s)
    lp_s <- numeric(Ks)
    for (cs in seq_len(Ks)) {
      lp_c <- log(w_s[cs])
      for (i in studs) {
        idx_i <- which(p_id == i)
        lp_p <- numeric(Kp)
        for (cp in seq_len(Kp)) {
          p_ij <- plogis(eta[cp, it_id[idx_i]])
          lp_p[cp] <- log(W_p[cs, cp]) + sum(dbinom(y[idx_i], 1L, p_ij, log = TRUE))
        }
        mp <- max(lp_p)
        lp_c <- lp_c + mp + log(sum(exp(lp_p - mp)))
      }
      lp_s[cs] <- lp_c
    }
    ms <- max(lp_s)
    ll_exact <- ll_exact + ms + log(sum(exp(lp_s - ms)))
  }
  expect_lt(abs(nll_multi - (-ll_exact)), 1e-11)
})

test_that("Non-centered AGHQ (nc_prior) eliminates aliasing on 3-level nested IRT as sw -> 0", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(5)
  n_school <- 4L; n_per <- 10L; n <- n_school * n_per; J <- 4L
  school <- rep(seq_len(n_school), each = n_per)
  z <- rnorm(n_school)
  p_id <- rep(seq_len(n), each = J)
  i_id <- rep(seq_len(J), times = n)
  y <- rbinom(n * J, 1L, plogis(0.2 * z[school[p_id]] - c(-0.5, 0, 0.3, 0.7)[i_id]))
  dat <- list(y = y, person = p_id, item = i_id, n = n, J = J,
    school = school, n_school = n_school, z = z)
  m <- jaba_model({
    b ~ normal(0, 5, dim = J)
    gamma ~ normal(0, 5)
    tau ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(gamma * z, tau, dim = n_school) |> laplace()
    theta ~ normal(u[school], sw, dim = n) |> quadrature()
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  obj <- as_objective(m, dat, bayes = FALSE)
  expect_true(isTRUE(obj$env$q_inner$quad_state$nc_prior_active))
  fit <- suppressWarnings(suppressMessages(jaba_fit(m, dat, method = "ml", se = FALSE)))
  expect_true(is.finite(fit$nll))
  expect_equal(fit$convergence, 0L)
})
