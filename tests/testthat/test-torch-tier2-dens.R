test_that("Tier-2 densities match RTMB on fn and gr", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(501)
  n <- 30L
  x <- rnorm(n)

  # 1. poisson(log =), bernoulli(probit =), binomial(probit =), negative_binomial(log =),
  #    student_t(), weibull(), logistic(), zero_inflated_poisson(log =), loglik()
  m_all <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s_t ~ pc_sd(2, 0.01)
    sh_w ~ lognormal(0, 1)
    phi_nb ~ lognormal(0, 1)
    zi ~ beta(2, 2)
    y_pois ~ poisson(log = b0 + b1 * x)
    y_bern_p ~ bernoulli(probit = b0 + b1 * x)
    y_bin_p ~ binomial(n = 5, probit = b0 + b1 * x)
    y_nb ~ negative_binomial(log = b0 + b1 * x, phi = phi_nb)
    y_t ~ student_t(nu = 4, mu = b0 + b1 * x, sigma = s_t)
    y_w ~ weibull(shape = sh_w, scale = exp(b0 + b1 * x))
    y_lg ~ logistic(mu = b0 + b1 * x, s = s_t)
    y_zip ~ zero_inflated_poisson(log = b0 + b1 * x, zi = zi)
    y_ll ~ loglik(ll = -0.5 * ((y_t - (b0 + b1 * x)) / s_t)^2 - log(s_t))
  })
  eta <- 0.2 + 0.4 * x
  dat <- list(
    x = x,
    y_pois = rpois(n, exp(eta)),
    y_bern_p = rbinom(n, 1L, pnorm(eta)),
    y_bin_p = rbinom(n, 5L, pnorm(eta)),
    y_nb = rnbinom(n, size = 2, mu = exp(eta)),
    y_t = 0.2 + 0.4 * x + rt(n, 4) * 0.8,
    y_w = rweibull(n, shape = 1.5, scale = exp(eta)),
    y_lg = 0.2 + 0.4 * x + rlogis(n, 0, 0.8),
    y_zip = ifelse(runif(n) < 0.2, 0L, rpois(n, exp(eta))),
    y_ll = rep(0, n)
  )
  inits <- list(b0 = 0.1, b1 = 0.3, s_t = 0.9, sh_w = 1.4, phi_nb = 1.8, zi = 0.25)

  # P4b：RTMB 的值凍結在 fixtures/rtmb_ref.rds（helper-rtmb-ref.R）
  delayedAssign("m_rtmb", jaba_rtmb_build(m_all, data = dat, inits = inits, bayes = TRUE))
  obj_t <- as_objective(m_all, data = dat, inits = inits, bayes = TRUE)
  p0 <- rtmb_ref("tier2_all_p0", m_rtmb$obj$par)
  p1 <- rtmb_ref("tier2_all_p1", p0 + rnorm(length(p0), 0, 0.1))
  ref <- rtmb_ref("tier2_all_fg", list(f0 = m_rtmb$obj$fn(p0), g0 = as.numeric(m_rtmb$obj$gr(p0)),
    f1 = m_rtmb$obj$fn(p1), g1 = as.numeric(m_rtmb$obj$gr(p1))))

  expect_lt(abs(obj_t$fn(p0) - ref$f0), 1e-8)
  expect_lt(max(abs(obj_t$gr(p0) - ref$g0)), 1e-7)
  expect_lt(abs(obj_t$fn(p1) - ref$f1), 1e-8)
  expect_lt(max(abs(obj_t$gr(p1) - ref$g1)), 1e-7)
})

test_that("Tier-2 ordered_probit() matches RTMB with |> integrate(points = 11)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(502)
  n <- 120L; J <- 3L; K <- 4L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  ct <- matrix(rep(c(-1.0, 0.0, 1.0), each = J), J, K - 1L)
  yo <- vapply(seq_len(nrow(g)), \(r) {
    sample.int(K, 1L, prob = diff(c(0, pnorm(ct[g$item[r], ] - th[g$person[r]]), 1)))
  }, integer(1L))
  dat <- list(y = (K + 1L) - yo, person = g$person, item = g$item, n = n, J = J)

  m_op <- jaba({
    cut ~ normal(0, 3, dim = c(J, 3))
    theta ~ normal(0, 1, dim = n) |> integrate(points = 11)
    y ~ ordered_probit(theta[person], cut[item, ])
  })
  inits <- list(cut = ct)

  ref <- rtmb_ref("tier2_op_fit", local({
    fit_rtmb <- suppressMessages(jaba_ml(jaba_rtmb_build(m_op, data = dat, inits = inits)))
    list(ll = as.numeric(logLik(fit_rtmb)), coef = coef(fit_rtmb))
  }))
  fit_t <- suppressWarnings(m_op |> fit(dat, method = "ml", inits = inits))
  expect_lt(abs(as.numeric(logLik(fit_t)) - ref$ll), 1e-4)
  expect_lt(max(abs(coef(fit_t) - ref$coef)), 1e-3)
})

test_that("Tier-2 multi_normal (dmnorm_rows) matches RTMB and lme4 on correlated sleepstudy LMM", {
  skip_if_no_torch()
  skip_if_not_installed("lme4")
  torch::torch_set_num_threads(1L)

  ss <- lme4::sleepstudy
  dat <- list(
    y = ss$Reaction,
    days = ss$Days,
    subj = as.integer(factor(ss$Subject)),
    S = length(unique(ss$Subject)),
    zero = c(0, 0),
    R_cov = diag(2)
  )
  m_mvn <- jaba({
    b0 ~ normal(250, 100)
    b1 ~ normal(10, 50)
    sd_e ~ pc_sd(50, 0.01)
    Sigma ~ inv_wishart(nu = 4, Sigma = R_cov)
    u ~ multi_normal(zero, cov = Sigma, dim = S) |> laplace()
    y ~ normal((b0 + u[subj, 1]) + (b1 + u[subj, 2]) * days, sd_e)
  })
  inits <- list(b0 = 250, b1 = 10, sd_e = 25, Sigma = diag(c(400, 30)))

  delayedAssign("m_rtmb", jaba_rtmb_build(m_mvn, data = dat, inits = inits, bayes = FALSE))
  obj_t <- as_objective(m_mvn, data = dat, inits = inits, bayes = FALSE)
  p0 <- rtmb_ref("tier2_mvn_p0", m_rtmb$obj$par)
  p1 <- p0 + c(1, -0.5, 0.1, 0.05, 0.05, -0.05)
  ref <- rtmb_ref("tier2_mvn_fg", list(f0 = m_rtmb$obj$fn(p0), g0 = as.numeric(m_rtmb$obj$gr(p0)),
    f1 = m_rtmb$obj$fn(p1), g1 = as.numeric(m_rtmb$obj$gr(p1))))

  expect_lt(abs(obj_t$fn(p0) - ref$f0), 1e-5)
  expect_lt(max(abs(obj_t$gr(p0) - ref$g0)), 1e-5)
  expect_lt(abs(obj_t$fn(p1) - ref$f1), 1e-5)
  expect_lt(max(abs(obj_t$gr(p1) - ref$g1)), 1e-5)

  fit_ml <- suppressWarnings(m_mvn |> fit(dat, method = "ml", inits = inits))
  fit_lmer <- lme4::lmer(Reaction ~ Days + (Days | Subject), data = ss, REML = FALSE)
  expect_lt(abs(as.numeric(logLik(fit_ml)) - as.numeric(logLik(fit_lmer))), 1e-3)
  expect_lt(max(abs(fit_ml$par[c("b0", "b1")] - lme4::fixef(fit_lmer))), 1e-2)
})
