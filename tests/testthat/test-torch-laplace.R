test_that("M3 generic Laplace (as_objective) matches RTMB and lme4 on Gaussian LMM (sleepstudy, d_u = 2)", {
  skip_if_no_torch()
  skip_if_not_installed("lme4")
  torch::torch_set_num_threads(1L)

  ss <- lme4::sleepstudy
  dat <- list(
    y = ss$Reaction,
    days = ss$Days,
    subj = as.integer(factor(ss$Subject)),
    N_obs = nrow(ss),
    S = length(unique(ss$Subject))
  )
  dsl <- jaba_model({
    b0 ~ normal(250, 100)
    b1 ~ normal(10, 50)
    sd_0 ~ pc_sd(50, 0.01)
    sd_1 ~ pc_sd(20, 0.01)
    sd_e ~ pc_sd(50, 0.01)
    u0 ~ normal(0, sd_0, dim = S) |> laplace()
    u1 ~ normal(0, sd_1, dim = S) |> laplace()
    y ~ normal((b0 + u0[subj]) + (b1 + u1[subj]) * days, sd_e)
  })
  inits <- list(b0 = 250, b1 = 10, sd_0 = 25, sd_1 = 6, sd_e = 25)

  m_rtmb <- rtmb_proxy("laplace_lmm", jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = FALSE))
  obj_t <- as_objective(dsl, data = dat, inits = inits, bayes = FALSE)

  p0 <- m_rtmb$obj$par
  p1 <- p0 + c(2, -1, 0.1, -0.1, 0.15)
  expect_lt(abs(obj_t$fn(p0) - m_rtmb$obj$fn(p0)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p0) - as.numeric(m_rtmb$obj$gr(p0)))), 1e-6)
  expect_lt(abs(obj_t$fn(p1) - m_rtmb$obj$fn(p1)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-6)

  fit_ml <- suppressWarnings(jaba_fit(dsl, data = dat, method = "ml", inits = inits))
  fit_lmer <- lme4::lmer(Reaction ~ Days + (Days || Subject), data = ss, REML = FALSE)
  expect_lt(abs(as.numeric(logLik(fit_ml)) - as.numeric(logLik(fit_lmer))), 1e-3)
  expect_lt(max(abs(fit_ml$par[c("b0", "b1")] - lme4::fixef(fit_lmer))), 1e-2)

  fit_elgm <- suppressWarnings(jaba_fit(dsl, data = dat, method = "elgm", k = 2L, inits = inits))
  expect_true(is.finite(fit_elgm$log_normconst))
  expect_equal(fit_elgm$convergence, 0L)
})

test_that("M3 generic Laplace (as_objective) matches RTMB on Poisson GLMM (non-Gaussian IFT 3rd-order term)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(301)
  n_grp <- 25L
  n_rep <- 6L
  grp <- rep(seq_len(n_grp), each = n_rep)
  x <- rnorm(n_grp * n_rep)
  u_true <- rnorm(n_grp, 0, 0.7)
  y <- rpois(n_grp * n_rep, lambda = exp(0.5 + 0.8 * x + u_true[grp]))
  dat <- list(y = y, x = x, grp = grp, G = n_grp)

  dsl <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sd_u ~ pc_sd(2, 0.01)
    u ~ normal(0, sd_u, dim = G) |> laplace()
    y ~ poisson(log = b0 + b1 * x + u[grp])
  })
  inits <- list(b0 = 0.4, b1 = 0.7, sd_u = 0.6)

  for (bayes_flag in c(FALSE, TRUE)) {
    m_rtmb <- rtmb_proxy(paste0("laplace_pois_b", bayes_flag), jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = bayes_flag))
    obj_t <- as_objective(dsl, data = dat, inits = inits, bayes = bayes_flag)
    p0 <- m_rtmb$obj$par
    p1 <- p0 + c(0.2, -0.15, 0.25)

    expect_lt(abs(obj_t$fn(p0) - m_rtmb$obj$fn(p0)), 1e-5)
    expect_lt(max(abs(obj_t$gr(p0) - as.numeric(m_rtmb$obj$gr(p0)))), 1e-6)
    expect_lt(abs(obj_t$fn(p1) - m_rtmb$obj$fn(p1)), 1e-5)
    expect_lt(max(abs(obj_t$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-6)
  }

  opt_rtmb <- rtmb_ref("laplace_pois_ml", local({
    m <- jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = FALSE)
    o <- stats::nlminb(m$obj$par, m$obj$fn, m$obj$gr)
    list(objective = o$objective, par = o$par)
  }))
  fit_t <- suppressWarnings(jaba_fit(dsl, data = dat, method = "ml", inits = inits))
  expect_lt(abs(as.numeric(logLik(fit_t)) - (-opt_rtmb$objective)), 1e-5)
  expect_lt(max(abs(coef(fit_t) - opt_rtmb$par)), 1e-4)
})

test_that("M3 generic Laplace (as_objective) matches RTMB on Bernoulli Rasch GLMM (d_u = 1)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(302)
  n_p <- 30L
  J <- 20L
  g <- expand.grid(person = seq_len(n_p), item = seq_len(J))
  th <- rnorm(n_p, 0, 0.9)
  b <- seq(-1.5, 1.5, length.out = J)
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, n = n_p, J = J)

  dsl <- jaba_model({
    b ~ normal(0, 3, dim = J)
    sd_th ~ pc_sd(2, 0.01)
    theta ~ normal(0, sd_th, dim = n) |> laplace()
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  inits <- list(b = rep(0, J), sd_th = 1)

  m_rtmb <- rtmb_proxy("laplace_rasch", jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = FALSE))
  obj_t <- suppressWarnings(as_objective(dsl, data = dat, inits = inits, bayes = FALSE))
  p0 <- m_rtmb$obj$par
  p1 <- p0 + rnorm(length(p0), 0, 0.1)

  expect_lt(abs(obj_t$fn(p0) - m_rtmb$obj$fn(p0)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p0) - as.numeric(m_rtmb$obj$gr(p0)))), 1e-6)
  expect_lt(abs(obj_t$fn(p1) - m_rtmb$obj$fn(p1)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-6)

  rep_t <- obj_t$report(p0)
  expect_equal(length(rep_t$mode$theta), n_p)
  expect_true(all(rep_t$sd$theta > 0))
})

test_that("M3 generic Laplace (as_objective) matches RTMB on Crossed Random Effects (dense K x K path)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(303)
  n_p <- 12L
  n_i <- 8L
  g <- expand.grid(person = seq_len(n_p), item = seq_len(n_i))
  up <- rnorm(n_p, 0, 0.6)
  ui <- rnorm(n_i, 0, 0.5)
  y <- rnorm(nrow(g), 1.0 + up[g$person] + ui[g$item], 0.8)
  dat <- list(y = y, person = g$person, item = g$item, P = n_p, I = n_i)

  dsl <- jaba_model({
    mu ~ normal(0, 5)
    sd_p ~ pc_sd(2, 0.01)
    sd_i ~ pc_sd(2, 0.01)
    sd_e ~ pc_sd(2, 0.01)
    u_p ~ normal(0, sd_p, dim = P) |> laplace()
    u_i ~ normal(0, sd_i, dim = I) |> laplace()
    y ~ normal(mu + u_p[person] + u_i[item], sd_e)
  })
  inits <- list(mu = 0.8, sd_p = 0.5, sd_i = 0.4, sd_e = 0.7)

  m_rtmb <- rtmb_proxy("laplace_crossed", jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = TRUE))
  obj_t <- as_objective(dsl, data = dat, inits = inits, bayes = TRUE)
  p0 <- m_rtmb$obj$par
  p1 <- p0 + c(0.2, -0.1, 0.15, -0.12)

  expect_lt(abs(obj_t$fn(p0) - m_rtmb$obj$fn(p0)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p0) - as.numeric(m_rtmb$obj$gr(p0)))), 1e-6)
  expect_lt(abs(obj_t$fn(p1) - m_rtmb$obj$fn(p1)), 1e-5)
  expect_lt(max(abs(obj_t$gr(p1) - as.numeric(m_rtmb$obj$gr(p1)))), 1e-6)
})

# TE141：內層從模式的起始值出發。ordered_logistic 的 cut 進 ψ 時，全 0 的 cut 讓 f 不是有限值；
# 給了有序 inits 就能配適，沒給時錯誤訊息要說清楚
test_that("the inner Newton starts at the inits of |> laplace() variables (ordered_logistic cutpoints in psi)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(141)
  N <- 120L; J <- 4L
  th <- rnorm(N)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  cum <- cbind(1, plogis(th[g$person] - matrix(c(-1, 0, 1), nrow(g), 3, byrow = TRUE)))
  pr <- cbind(cum[, 1:3] - cum[, 2:4], cum[, 4])
  y <- apply(pr, 1, \(p) sample.int(4L, 1L, prob = p))
  dat <- list(y = y, person = g$person, item = g$item, N = N, J = J)
  m <- jaba({
    a ~ lognormal(0, 0.5, dim = J)
    cut ~ normal(0, 3, dim = c(J, 3)) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate(points = 10)
    y ~ ordered_logistic(a[item] * theta[person], cutpoints = cut[item, ])
  })
  expect_error(suppressWarnings(as_objective(m, dat, bayes = TRUE))$fn(rep(0, J)), "give inits")
  ini <- list(cut = matrix(c(-1, 0, 1), J, 3, byrow = TRUE))
  o <- as_objective(m, dat, bayes = TRUE, inits = ini)
  expect_true(is.finite(o$fn(o$par)))
  g_ad <- o$gr(o$par)
  eps <- 1e-5
  g_fd <- vapply(seq_along(o$par), \(j) { d <- numeric(length(o$par)); d[j] <- eps; (o$fn(o$par + d) - o$fn(o$par - d)) / (2 * eps) }, numeric(1))
  expect_lt(max(abs(g_ad - g_fd)), 1e-4)
})
