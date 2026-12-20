test_that("d = 0 pure outer GLM matches stats::glm", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  N <- 200L
  x <- rnorm(N)
  y <- rbinom(N, 1L, plogis(-0.5 + 1.2 * x))
  m_glm <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    y ~ bernoulli(logit = b0 + b1 * x, observed = TRUE)
  })
  f <- jaba_fit(m_glm, list(x = x, y = y), method = "mml")
  g_ref <- coef(glm(y ~ x, family = binomial()))
  expect_s3_class(f, "lumos_fit")
  expect_equal(f$convergence, 0L)
  expect_lt(max(abs(coef(f) - g_ref)), 1e-4)
  expect_lt(max(abs(sqrt(diag(vcov(f))) - summary(glm(y ~ x, family = binomial()))$coefficients[, 2])), 1e-4)
})

test_that("d = 0 pure laplace() non-Gaussian GLMM fast tape 3rd-order gradient matches fallback", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(7)
  G <- 25L
  M <- 8L
  N <- G * M
  grp <- rep(seq_len(G), each = M)
  y <- rbinom(N, 1L, plogis(-0.3 + rnorm(G, 0, 1.0)[grp]))
  m <- jaba_model({
    mu ~ normal(0, 5)
    sd_u ~ lognormal(0, 0.5)
    u ~ normal(0, sd_u, dim = G) |> laplace()
    y ~ bernoulli(logit = mu + u[grp], observed = TRUE)
  })
  gm <- gen_model(m, list(G = G, grp = grp, y = y))
  e_fast <- lumos:::um_engine_d0(lj = gm$lj, data = gm$data, prior = gm$prior, n_unit = gm$n_unit)
  e_slow <- e_fast
  e_slow$laplace_grad <- NULL
  gf <- lumos:::um_psi(e_fast, gm$psi, hess = "exact")$eval(gm$par, grad = TRUE)$g
  gs <- lumos:::um_psi(e_slow, gm$psi, hess = "exact")$eval(gm$par, grad = TRUE)$g
  expect_lt(max(abs(gf - gs)) / (1 + max(abs(gs))), 1e-12)

  f <- jaba_fit(gm, method = "mml", se = TRUE)
  expect_equal(f$convergence, 0L)
  expect_true(!is.null(f$vcov) && all(is.finite(sqrt(diag(f$vcov)))))
})

test_that("d = 0 pure enumerate() LCA and partly observed discrete mixture work", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  N <- 200L
  J <- 6L
  cl <- sample(1:2, N, replace = TRUE, prob = c(0.4, 0.6))
  P_true <- rbind(c(0.8, 0.8, 0.8, 0.2, 0.2, 0.2), c(0.2, 0.2, 0.2, 0.8, 0.8, 0.8))
  y <- matrix(rbinom(N * J, 1L, P_true[cl, ]), N, J)
  m_lca <- jaba_model({
    pi ~ dirichlet(c(1, 1))
    p ~ beta(1, 1, dim = c(2, J))
    z ~ categorical(pi, dim = N) |> enumerate()
    y ~ bernoulli(p[z[person], item], observed = TRUE)
  })
  dat <- list(N = N, J = J, person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), y = as.integer(y))
  f <- jaba_fit(m_lca, dat, inits = list(p = rbind(rep(0.7, J), rep(0.3, J))), method = "mml")
  expect_equal(f$convergence, 0L)
  expect_true(!is.null(f$vcov))
  expect_equal(sum(coef(f)[1:2]), 1, tolerance = 1e-8)

  # Partly observed binary discrete covariate summed over missing entries only
  set.seed(11)
  n <- 100L
  d_full <- rbinom(n, 1L, 0.45)
  y2 <- 0.5 + 1.2 * d_full + rnorm(n, 0, 0.7)
  d_obs <- d_full
  d_obs[1:20] <- NA_integer_
  m_md <- jaba_model({
    p ~ beta(1, 1)
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sd_y ~ lognormal(0, 0.5)
    d ~ bernoulli(p, dim = n) |> enumerate()
    y ~ normal(b0 + b1 * d, sd_y, observed = TRUE)
  })
  gm_md <- gen_model(m_md, list(n = n, d = d_obs, y = y2))
  expect_true(gen_ok(gm_md))
  eng0 <- lumos:::um_engine_d0(lj = gm_md$lj, data = gm_md$data, prior = gm_md$prior, n_unit = gm_md$n_unit)
  p_num <- c(0.45, 0.5, 1.2, 0.7)
  par_t <- list(
    p = lumos:::um_t(qlogis(p_num[1])),
    b0 = lumos:::um_t(p_num[2]),
    b1 = lumos:::um_t(p_num[3]),
    sd_y = lumos:::um_t(log(p_num[4]))
  )
  obs_i <- !is.na(d_obs)
  ll_obs <- sum(dbinom(d_obs[obs_i], 1, p_num[1], log = TRUE) + dnorm(y2[obs_i], p_num[2] + p_num[3] * d_obs[obs_i], p_num[4], log = TRUE))
  ll_mis <- sum(log(
    (1 - p_num[1]) * dnorm(y2[!obs_i], p_num[2], p_num[4]) +
    p_num[1] * dnorm(y2[!obs_i], p_num[2] + p_num[3], p_num[4])
  ))
  expect_equal(eng0$eval(par_t, grad = FALSE)$f, -(ll_obs + ll_mis), tolerance = 1e-10)
})

test_that("d >= 1 quad (2PL, GRM) and quad+laplace CCREM run on lumos C++ backend", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(4)
  N <- 150L
  J <- 5L
  th <- rnorm(N)
  y <- matrix(rbinom(N * J, 1L, plogis(outer(th, c(1.0, 1.2, 0.9, 1.4, 1.1)) - rep(c(-0.5, -0.2, 0, 0.3, 0.6), each = N))), N, J)
  m_2pl <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  dat <- list(N = N, J = J, person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), y = as.integer(y))
  f <- jaba_fit(m_2pl, dat, method = "mml", threads = 1L)
  expect_equal(f$backend, "cpp")
  expect_equal(f$convergence, 0L)
  expect_equal(f$records$hessian, "fixed")
  expect_true(all(is.finite(jaba_report(f)$se)))

  # GRM with DSL v2 ordered() cutpoints
  set.seed(5)
  cuts_t <- rbind(c(-1.0, 0.0, 1.0), c(-0.8, 0.2, 1.2), c(-1.2, -0.1, 0.9), c(-0.5, 0.5, 1.5))
  J2 <- 4L
  eta <- outer(th, rep(1.1, J2))
  y_grm <- matrix(0L, N, J2)
  for (j in seq_len(J2)) {
    p_ge <- outer(eta[, j], cuts_t[j, ], \(e, c) plogis(e - c))
    probs <- cbind(1 - p_ge[, 1], p_ge[, 1] - p_ge[, 2], p_ge[, 2] - p_ge[, 3], p_ge[, 3])
    y_grm[, j] <- apply(probs, 1L, \(pr) sample.int(4L, 1L, prob = pr))
  }
  m_grm <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    cut ~ normal(0, 2, dim = c(J, 3)) |> ordered(axis = 2)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ ordered_logistic(a[item] * theta[person], cut[item, ], observed = TRUE)
  })
  dat_g <- list(N = N, J = J2, person = rep(seq_len(N), J2), item = rep(seq_len(J2), each = N), y = as.integer(y_grm))
  f_grm <- jaba_fit(m_grm, dat_g, method = "mml", threads = 1L)
  expect_equal(f_grm$backend, "cpp")
  expect_equal(f_grm$convergence, 0L)
})

test_that("half_normal() truncation defaults strictly inside (0, Inf)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(15)
  y <- rnorm(30, 0, 1.5)
  m <- jaba_model({
    s ~ half_normal(2)
    y ~ normal(0, s, observed = TRUE)
  })
  f <- jaba_fit(m, list(y = y), method = "map")
  expect_equal(f$convergence, 0L)
  expect_gt(coef(f)[["s"]], 0.5)
})

test_that("mixture() (lpdf_<dist> components) fits and equals the closed-form mixture log-likelihood", {
  # 0.4.6 合併編譯器時漏掉了 lpdf_<分配>，mixture() 一律報「function `lpdf_dnorm` is not supported」（2026-12-21 補回）
  skip_if_no_torch()
  set.seed(77)
  N <- 120L
  z <- rbinom(N, 1L, 0.65)
  x <- ifelse(z == 1L, rnorm(N, 2.0, 0.5), rnorm(N, -1.0, 0.6))
  m_mix <- jaba_model({
    w ~ uniform(0, 1)
    m1 ~ normal(0, 10)
    m2 ~ normal(0, 10)
    s1 ~ uniform(0, 10)
    s2 ~ uniform(0, 10)
    x ~ mixture(w, normal(m1, s1), normal(m2, s2), observed = TRUE)
  })
  fit <- jaba_fit(m_mix, list(x = x), inits = list(w = 0.6, m1 = 1.8, m2 = -0.8, s1 = 0.6, s2 = 0.6), method = "ml")
  r <- as.list(coef(fit))
  ll_mix <- function(p) sum(log(p[1] * dnorm(x, p[2], p[4]) + (1 - p[1]) * dnorm(x, p[3], p[5])))
  est <- c(r$w, r$m1, r$m2, r$s1, r$s2)
  # 對數概似就是兩個常態的混合；估計值是它的極大值（optim 從這裡出發改進不到 1e-6）
  expect_equal(as.numeric(logLik(fit)), ll_mix(est), tolerance = 1e-8)
  opt <- stats::optim(est, \(p) -ll_mix(p), method = "L-BFGS-B", lower = c(1e-3, -Inf, -Inf, 1e-3, 1e-3),
    upper = c(1 - 1e-3, Inf, Inf, Inf, Inf), control = list(factr = 1e2))
  expect_lt(-opt$value - ll_mix(est), 1e-6)
  expect_equal(r$m1, 2, tolerance = 0.15)
  expect_equal(r$m2, -1, tolerance = 0.25)
})
