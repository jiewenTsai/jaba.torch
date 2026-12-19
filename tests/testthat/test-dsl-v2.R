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

# --- Adversarial Audit Regression Tests (E34) ---

test_that("Audit #2: NA observations in enumerate(), markov(), and multi-var enumerate() do not produce NaN", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # LTA markov() with NA at (pid=2, tid=2)
  set.seed(19)
  N <- 12L; Tt <- 3L; K <- 2L; J <- 3L
  pi0 <- c(0.6, 0.4)
  A <- matrix(c(0.8, 0.2, 0.3, 0.7), K, K, byrow = TRUE)
  eta <- matrix(c(-1.0, -0.5, -0.8, 1.0, 0.7, 1.1), K, J, byrow = TRUE)
  grid <- expand.grid(pid = seq_len(N), tid = seq_len(Tt), item = seq_len(J))
  y <- rbinom(nrow(grid), 1L, 0.5)
  y[grid$pid == 2L & grid$tid == 2L] <- NA_integer_
  dat <- list(y = y, pid = grid$pid, tid = grid$tid, item = grid$item,
    N = N, Tt = Tt, K = K, J = J, alpha = c(2, 2))
  m <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    eta ~ normal(0, 2, dim = c(K, J))
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    y ~ bernoulli(logit = eta[z[pid, tid], item], observed = TRUE)
  })
  obj <- as_objective(m, dat, bayes = FALSE, inits = list(pi0 = pi0, A = A, eta = eta))
  nll <- obj$fn(obj$par)
  expect_true(is.finite(nll))
  rep <- obj$report(obj$par)
  expect_true(all(is.finite(rep$post_class)))
  expect_lt(max(abs(apply(rep$post_class, c(1, 2), sum) - 1)), 1e-12)
})

test_that("Audit #4: nc_prior returns Inf NLL when sd <= 0 instead of finite asymmetric value", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(41)
  N <- 20L; J <- 3L
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, 0.5)
  dat <- list(y = y, p = p, it = it, N = N, J = J)
  m <- jaba_model({
    s ~ uniform(-1, 2)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, s, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = theta[p] - b[it], observed = TRUE)
  })
  obj <- as_objective(m, dat, bayes = FALSE, inits = list(s = 0.5, b = rep(0, J)))
  p_neg <- obj$par
  p_neg["s"] <- -0.5
  expect_true(is.infinite(obj$fn(p_neg)) && obj$fn(p_neg) > 0)
})

test_that("Audit #5, #6, #7: tie() |> cut() with coords, feedback=TRUE, and Stage-2-only inference works", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  set.seed(51)
  G <- 4L; N <- 32L; J <- 4L
  sch <- rep(seq_len(G), each = N / G)
  th <- rnorm(N)
  b <- c(-0.6, -0.6, 0.2, 0.8)
  p <- rep(seq_len(N), each = J)
  it <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(th[p] - b[it]))
  coords <- list(person = paste0("P", 1:N), item = paste0("I", 1:J), group = paste0("G", 1:G))
  dat <- list(y = y, p = p, it = it, sch = sch, tie_b = c(1L, 1L, 2L, 3L))
  m <- jaba_model({
    b ~ normal(0, 3, dim = "item") |> tie(tie_b) |> cut(se = "corrected", feedback = TRUE)
    su ~ half_normal(2)
    sw ~ half_normal(2)
    u ~ normal(0, su, dim = "group") |> latent()
    theta ~ normal(u[sch], sw, dim = "person") |> latent()
    y ~ bernoulli(logit = theta[p] - b[it], observed = TRUE)
  })
  fit <- suppressWarnings(suppressMessages(
    jaba_fit(m, dat, method = "ml", coords = coords,
      inference = list(u = "laplace", theta = list("quadrature", points = 5L)))
  ))
  expect_s3_class(fit, "jaba_torch_cut")
  expect_true(all(is.finite(fit$par)))
  expect_false(is.null(fit$modular$feedback))
})

test_that("Audit #8, #9, #13: 3D ordered(axis=2) k_max check, positive ordered inits, non-ascending inits guard, and wishart symmetry guard", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # #8: 3D cut[item, , group] with Km1 = 3, G = 2, y in 1..4
  dat_3d <- list(y = rep(1:4, 4), it = rep(1:2, 8), grp = rep(1:2, each = 8))
  m_3d <- jaba_model({
    cut ~ normal(0, 5, dim = c(2, 3, 2)) |> ordered(axis = 2)
    y ~ ordered_logistic(0, cut[it, , grp], observed = TRUE)
  })
  chk_3d <- jaba_check(m_3d, dat_3d)
  expect_true(isTRUE(chk_3d$ok))

  # #9: positive prior + ordered() gets positive ascending default inits
  m_pos <- jaba_model({
    cut ~ gamma(2, 1, dim = 3) |> ordered()
    y ~ ordered_logistic(0, cut, observed = TRUE)
  })
  obj_pos <- as_objective(m_pos, list(y = rep(1:4, 5)), bayes = TRUE)
  expect_true(is.finite(obj_pos$fn(obj_pos$par)))

  # #13a: non-ascending user inits for ordered() is rejected by jaba_check()
  expect_error(
    jaba_check(m_pos, list(y = rep(1:4, 5)), inits = list(cut = c(3, 2, 1))),
    "strictly increasing"
  )

  # #13c: wishart in K=2 markov() does not get non-PD symmetry_inits
  set.seed(61)
  N <- 8L; Tt <- 3L; K <- 2L; P <- 2L
  grid <- expand.grid(pid = seq_len(N), tid = seq_len(Tt))
  Y <- matrix(rnorm(nrow(grid) * P), nrow(grid), P)
  m_w <- jaba_model({
    pi0 ~ dirichlet(alpha)
    A ~ dirichlet(alpha, dim = K)
    mu ~ normal(0, 3, dim = c(K, P))
    Sig ~ inv_wishart(P + 2, S0)
    z ~ markov(pi0, A, dim = c(N, Tt)) |> enumerate()
    Y ~ multi_normal(mu[z[pid, tid], ], Sig, observed = TRUE)
  })
  obj_w <- as_objective(m_w, list(Y = Y, pid = grid$pid, tid = grid$tid,
    N = N, Tt = Tt, K = K, P = P, alpha = c(2, 2), S0 = diag(P)), bayes = TRUE)
  expect_true(is.finite(obj_w$fn(obj_w$par)))
})

test_that("Audit #11 & #12: crossed/multi-enum guards, indep multi-enum post_class, and multi_sr_1d jaba_ranef", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # #11: independent 2-var enumerate() exposes post_class and unit_ll_t
  set.seed(71)
  N <- 16L; J <- 2L; K <- 2L
  p <- rep(seq_len(N), each = J); it <- rep(seq_len(J), times = N)
  dat_ind <- list(y1 = rbinom(N * J, 1L, 0.5), y2 = rbinom(N * J, 1L, 0.5),
    p = p, it = it, N = N, J = J, K = K, a = c(2, 2))
  m_ind <- jaba_model({
    w1 ~ dirichlet(a); w2 ~ dirichlet(a)
    e1 ~ normal(0, 2, dim = c(K, J)); e2 ~ normal(0, 2, dim = c(K, J))
    z1 ~ categorical(w1, dim = N) |> enumerate()
    z2 ~ categorical(w2, dim = N) |> enumerate()
    y1 ~ bernoulli(logit = e1[z1[p], it], observed = TRUE)
    y2 ~ bernoulli(logit = e2[z2[p], it], observed = TRUE)
  })
  obj_ind <- as_objective(m_ind, dat_ind, bayes = FALSE)
  rep_ind <- obj_ind$report(obj_ind$par)
  expect_true(is.list(rep_ind$post_class) && all(c("z1", "z2") %in% names(rep_ind$post_class)))
  expect_true(is.function(obj_ind$env$unit_ll_t))

  # #11: crossed 2-var enumerate() throws clear build-time error
  m_cross <- jaba_model({
    w1 ~ dirichlet(a); w2 ~ dirichlet(a)
    e ~ normal(0, 2, dim = c(K, K, J))
    z1 ~ categorical(w1, dim = N) |> enumerate()
    z2 ~ categorical(w2, dim = N) |> enumerate()
    y1 ~ bernoulli(logit = e[z1[p], z2[p], it], observed = TRUE)
  })
  expect_error(as_objective(m_cross, dat_ind, bayes = FALSE), "crossed or shared-likelihood")

  # #12: multi_sr_1d jaba_ranef uses per-variable factor names and prior SDs
  set.seed(72)
  N2 <- 20L; J2 <- 3L
  p2 <- rep(seq_len(N2), each = J2); it2 <- rep(seq_len(J2), times = N2)
  u1_t <- rnorm(N2, 0, 1); u2_t <- rnorm(N2, 0, 3)
  y1_2 <- rnorm(N2 * J2, u1_t[p2], 0.8); y2_2 <- rnorm(N2 * J2, 0.5 * u1_t[p2] + u2_t[p2], 0.8)
  m_ms <- jaba_model({
    s1 ~ half_normal(2); s2 ~ half_normal(2)
    u1 ~ normal(0, 1, dim = N2) |> quadrature(points = 7)
    u2 ~ normal(0, 3, dim = N2) |> quadrature(points = 7)
    y1 ~ normal(u1[p2], s1, observed = TRUE)
    y2 ~ normal(0.5 * u1[p2] + u2[p2], s2, observed = TRUE)
  })
  fit_ms <- suppressWarnings(suppressMessages(
    jaba_fit(m_ms, list(y1 = y1_2, y2 = y2_2, p2 = p2, N2 = N2), method = "map")
  ))
  rf <- jaba_ranef(fit_ms)
  expect_setequal(unique(rf$factor), c("u1", "u2"))
  rf_u2 <- rf[rf$factor == "u2", ]
  expect_gt(mean(rf_u2$shrinkage), 0.95)
})


# --- Carbon Full-Stack Adversarial Audit Regressions (E35) ---

test_that("Carbon P0-2 & P0-5: quadrature() Q-batching handles NA in y without NaN, and coords factor/character indices align", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # P0-2: 1D IRT with NA in y matches non-NA subset to machine precision
  set.seed(201)
  N <- 20L; J <- 4L
  p_id <- rep(seq_len(N), each = J)
  i_id <- rep(seq_len(J), times = N)
  y_full <- rbinom(N * J, 1L, plogis(rnorm(N)[p_id] - c(-0.8, -0.2, 0.3, 0.9)[i_id]))
  y_na <- y_full
  na_idx <- c(2L, 7L, 19L, 44L)
  y_na[na_idx] <- NA_integer_

  m_irt <- jaba_model({
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ bernoulli(logit = theta[p] - b[it], observed = TRUE)
  })
  obj_na <- as_objective(m_irt, list(y = y_na, p = p_id, it = i_id, N = N, J = J), bayes = FALSE)
  keep <- !is.na(y_na)
  obj_sub <- as_objective(m_irt, list(y = y_na[keep], p = p_id[keep], it = i_id[keep], N = N, J = J), bayes = FALSE)
  expect_true(is.finite(obj_na$fn(obj_na$par)))
  expect_equal(obj_na$fn(obj_na$par), obj_sub$fn(obj_sub$par), tolerance = 1e-12)
  expect_equal(obj_na$gr(obj_na$par), obj_sub$gr(obj_sub$par), tolerance = 1e-10)

  # P0-5: non-alphabetical coords with factor vs character indices
  coords <- list(person = c("Bob", "Alice", "Carol"), item = c("Q2", "Q1"))
  grid <- expand.grid(p = coords$person, it = coords$item, stringsAsFactors = FALSE)
  y_c <- c(1L, 1L, 0L, 1L, 0L, 0L)
  m_c <- jaba_model({
    b ~ normal(0, 2, dim = "item")
    theta ~ normal(0, 1, dim = "person") |> quadrature(points = 7)
    y ~ bernoulli(logit = theta[p] - b[it], observed = TRUE)
  })
  o_chr <- as_objective(m_c, list(p = grid$p, it = grid$it, y = y_c), coords = coords, bayes = FALSE)
  o_fac <- as_objective(m_c, list(p = factor(grid$p), it = factor(grid$it), y = y_c), coords = coords, bayes = FALSE)
  expect_equal(o_chr$fn(o_chr$par), o_fac$fn(o_fac$par), tolerance = 1e-13)
})

test_that("Carbon P0-3, P0-4, P1-6: single-parameter tie() (M=1), jaba_score_test on tie() release, and tie() user inits", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # P0-3: M = 1 tie() broadcasts scalar b_free across all J elements
  set.seed(202)
  J <- 4L
  idx <- rep(seq_len(J), each = 12L)
  y_m1 <- rnorm(length(idx), c(0.5, 0.5, 0.5, 1.4)[idx], 0.8)
  m_tie1 <- jaba_model({
    b ~ lognormal(0, 1, dim = J) |> tie(c(1, 1, 1, 1))
    s ~ half_normal(2)
    y ~ normal(b[idx], s, observed = TRUE)
  })
  fit_tie1 <- suppressWarnings(suppressMessages(
    jaba_fit(m_tie1, list(y = y_m1, idx = idx, J = J), method = "ml")
  ))
  expect_equal(fit_tie1$convergence, 0L)
  expect_length(fit_tie1$report$b_free, 1L)

  # P0-4: jaba_score_test on releasing a positive (log-transformed) tie() constraint works without par_map and computes exact df & MI
  m_tie2 <- jaba_model({
    b ~ lognormal(0, 1, dim = J) |> tie(c(1, 1, 2, 3))
    s ~ half_normal(2)
    y ~ normal(b[idx], s, observed = TRUE)
  })
  m_alt <- jaba_model({
    b ~ lognormal(0, 1, dim = J)
    s ~ half_normal(2)
    y ~ normal(b[idx], s, observed = TRUE)
  })
  fit_tie2 <- suppressWarnings(suppressMessages(
    jaba_fit(m_tie2, list(y = y_m1, idx = idx, J = J), method = "ml")
  ))
  sc <- jaba_score_test(fit_tie2, m_alt, list(y = y_m1, idx = idx, J = J))
  expect_s3_class(sc, "jaba_score_test")
  expect_equal(sc$df, 1L)
  expect_true(is.finite(sc$statistic) && sc$statistic >= 0)
  # For a 1-df 2-element equality tie b[1] == b[2], releasing either b[1] or b[2] has 1-df MI == full LM statistic!
  expect_equal(unname(sc$mi[1L]), sc$statistic, tolerance = 1e-6)
  expect_equal(unname(sc$mi[2L]), sc$statistic, tolerance = 1e-6)

  # P1-6: user inits supplied under declared tie() variable name b
  chk_ok <- jaba_check(m_tie2, list(y = y_m1, idx = idx, J = J), inits = list(b = c(0.6, 0.6, 0.8, 1.2)))
  expect_equal(chk_ok$inits$b_free, c(0.6, 0.8, 1.2))
  expect_error(
    jaba_check(m_tie2, list(y = y_m1, idx = idx, J = J), inits = list(b = c(-0.6, -0.6, 0.8, 1.2))),
    "strictly positive"
  )
  expect_error(
    jaba_check(m_tie2, list(y = y_m1, idx = idx, J = J), inits = list(b = c(0.5, 0.7, 0.8, 1.2))),
    "different starting values"
  )
})

test_that("Carbon P1-1, P1-3, P1-5, P2-1: positive ordered() transform + summary_orig, jaba_icc partial determ, mixture NA", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # P1-1 & P2-1: positive prior + ordered() enforces 0 < s[1] < s[2] and populates fit$summary_orig
  y_pull <- c(-3.0, -2.5, -2.0, 0.5, 1.0)
  m_po <- jaba_model({
    s ~ lognormal(0, 1, dim = 2) |> ordered()
    y ~ normal(s[grp], 0.5, observed = TRUE)
  })
  fit_po <- suppressWarnings(suppressMessages(
    jaba_fit(m_po, list(y = y_pull, grp = c(1L, 1L, 1L, 2L, 2L)), method = "ml")
  ))
  expect_gt(fit_po$report$s[1L], 0)
  expect_gt(fit_po$report$s[2L], fit_po$report$s[1L])
  expect_false(is.null(fit_po$summary_orig))
  expect_true(all(fit_po$summary_orig$transform == "positive_ordered"))
  expect_equal(fit_po$summary_orig$mean, as.numeric(fit_po$report$s), tolerance = 1e-10)

  # P1-3: jaba_icc handles partial tie(..., fixed = ...) deterministic assignments without recycling crash
  set.seed(203)
  G <- 8L; J <- 3L; N <- G * 6L
  g_id <- rep(seq_len(G), each = 6L)
  it_id <- rep(seq_len(J), times = N / J)
  u_g <- rnorm(G, 0, 0.9)
  y_icc <- rnorm(N, u_g[g_id] + c(0, 0.5, 0.5)[it_id], 0.6)
  m_icc <- jaba_model({
    b ~ normal(0, 3, dim = J) |> tie(c(NA, 1, 1)) |> fix(c(0, NA, NA))
    su ~ half_normal(2)
    se ~ half_normal(2)
    u ~ normal(0, su, dim = G) |> quadrature(points = 7)
    y ~ normal(u[g] + b[it], se, observed = TRUE)
  })
  fit_icc <- suppressWarnings(suppressMessages(
    jaba_fit(m_icc, list(y = y_icc, g = g_id, it = it_id, G = G, J = J), method = "ml")
  ))
  icc_res <- jaba_icc(fit_icc)
  expect_s3_class(icc_res, "jaba_icc")
  expect_true(is.finite(icc_res$icc_total) && icc_res$var_fixed > 0)

  # P1-5: mixture(..., observed = TRUE) with NA in y
  y_mix <- c(-2.1, -1.8, NA_real_, 2.0, 2.3, NA_real_)
  m_mix <- jaba_model({
    w ~ dirichlet(c(2, 2))
    mu ~ normal(0, 5, dim = 2) |> ordered()
    y ~ mixture(w, normal(mu[1], 1), normal(mu[2], 1), observed = TRUE)
  })
  o_na <- as_objective(m_mix, list(y = y_mix), bayes = FALSE, inits = list(w = c(0.5, 0.5), mu = c(-2, 2)))
  o_ok <- as_objective(m_mix, list(y = y_mix[!is.na(y_mix)]), bayes = FALSE, inits = list(w = c(0.5, 0.5), mu = c(-2, 2)))
  expect_equal(o_na$fn(o_na$par), o_ok$fn(o_ok$par), tolerance = 1e-12)
})

test_that("Carbon P1-7, P1-8, P2-2, P2-4: lkj_corr() |> cut(), tie() |> cut(feedback=TRUE) stage-1 rows, multilevel & markov jaba_lca_classify", {
  skip_if_not_installed("torch")
  old_opt <- options(jaba.ir.strict = TRUE, jaba.torch.fallback = "silent")
  on.exit(options(old_opt), add = TRUE)

  # P1-8 & P2-2: lkj_corr() |> cut() (multi-hop R_cpc -> R_L -> R) + data symbol in cut() arg
  set.seed(204)
  Y2 <- matrix(rnorm(40), ncol = 2L)
  y3 <- 0.5 * Y2[, 1L] + rnorm(20L, 0, 0.5)
  m_lkj_cut <- jaba_model({
    R ~ lkj_corr(2, dim = 2) |> cut(draws = D_cut, se = "naive", feedback = TRUE)
    beta ~ normal(0, 2)
    Y2 ~ multi_normal(c(0, 0), R, observed = TRUE)
    y3 ~ normal(beta * R[1, 2], 1, observed = TRUE)
  })
  fit_lc <- suppressWarnings(suppressMessages(
    jaba_fit(m_lkj_cut, list(Y2 = Y2, y3 = y3, D_cut = 6L), method = "map")
  ))
  expect_s3_class(fit_lc, "jaba_torch_cut")
  expect_true(is.matrix(fit_lc$modular$psi_hat$R))
  expect_equal(dim(fit_lc$modular$psi_hat$R), c(2L, 2L))
  expect_true("stage 1" %in% fit_lc$modular$feedback$table$source)

  # P1-7: tie() |> cut(feedback = TRUE) includes stage-1 b_free rows in feedback$table
  m_tcut <- jaba_model({
    b ~ normal(0, 3, dim = 2) |> tie(c(1, 1)) |> cut(se = "naive", feedback = TRUE)
    g ~ normal(0, 3)
    y1 ~ normal(b[idx], 1, observed = TRUE)
    y2 ~ normal(b[1] + g, 1, observed = TRUE)
  })
  fit_tc <- suppressWarnings(suppressMessages(
    jaba_fit(m_tcut, list(y1 = rnorm(12), idx = rep(1:2, 6), y2 = rnorm(12)), method = "ml")
  ))
  expect_true(any(fit_tc$modular$feedback$table$source == "stage 1"))

  # P2-4: 2-level hierarchical LCA exposes post_class_lower & post_class_all, and jaba_lca_classify works on both levels & markov LTA
  set.seed(205)
  S <- 6L; Ns <- 24L; J <- 3L
  sch <- rep(seq_len(S), each = Ns / S)
  stu <- rep(seq_len(Ns), each = J)
  itm <- rep(seq_len(J), times = Ns)
  y_mlca <- rbinom(Ns * J, 1L, 0.5)
  m_mlca <- jaba_model({
    p_up ~ dirichlet(c(2, 2))
    p_lo ~ dirichlet(c(2, 2), dim = 2)
    eta ~ normal(0, 2, dim = c(2, J))
    zu ~ categorical(p_up, dim = S) |> enumerate()
    zl ~ categorical(p_lo[zu[sch], ], dim = Ns) |> enumerate()
    y ~ bernoulli(logit = eta[zl[stu], itm], observed = TRUE)
  })
  fit_mlca <- suppressWarnings(suppressMessages(
    jaba_fit(m_mlca, list(y = y_mlca, sch = sch, stu = stu, itm = itm, S = S, Ns = Ns, J = J),
      method = "ml", se = FALSE)
  ))
  expect_equal(dim(fit_mlca$report$post_class), c(S, 2L))
  expect_equal(dim(fit_mlca$report$post_class_lower), c(Ns, 2L))
  expect_lt(max(abs(rowSums(fit_mlca$report$post_class_lower) - 1)), 1e-12)
  cl_lo <- jaba_lca_classify(fit_mlca, var = "zl")
  expect_length(cl_lo$W, Ns)

  # markov() LTA jaba_lca_classify returns N x T modal class matrix
  N_m <- 8L; T_m <- 3L
  gr_m <- expand.grid(pid = seq_len(N_m), tid = seq_len(T_m))
  m_lta <- jaba_model({
    pi0 ~ dirichlet(c(2, 2))
    A ~ dirichlet(c(2, 2), dim = 2)
    mu ~ normal(0, 3, dim = 2) |> ordered()
    z ~ markov(pi0, A, dim = c(N_m, T_m)) |> enumerate()
    y ~ normal(mu[z[pid, tid]], 1, observed = TRUE)
  })
  fit_lta <- suppressWarnings(suppressMessages(
    jaba_fit(m_lta, list(y = rnorm(nrow(gr_m)), pid = gr_m$pid, tid = gr_m$tid, N_m = N_m, T_m = T_m),
      method = "ml", se = FALSE)
  ))
  cl_lta <- jaba_lca_classify(fit_lta)
  expect_true(is.matrix(cl_lta$W) && identical(dim(cl_lta$W), c(N_m, T_m)))
})
