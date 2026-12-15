test_that("jaba_check() fails fast on typos, missing priors, support mismatch, bad indices, and warns on binary Laplace", {
  # 1. Typo / undefined data variable
  m1 <- jaba_model({
    b0 ~ normal(0, 5)
    s ~ pc_sd(1, 0.01)
    y ~ normal(b0 + day, s)
  })
  expect_error(jaba_check(m1, data = list(y = rnorm(10), days = 1:10)), "days")

  # 2. Missing prior
  m2 <- jaba_model({
    s ~ pc_sd(1, 0.01)
    y ~ normal(mu, s)
  })
  expect_error(jaba_check(m2, data = list(y = rnorm(10))), "used before it is defined|no prior distribution")

  # 3. Support mismatch: normal() sd or unbounded bernoulli(p = )
  m3a <- jaba_model({
    s ~ normal(0, 5)
    y ~ normal(0, s)
  })
  expect_error(jaba_check(m3a, data = list(y = rnorm(10))), "pc_sd\\(\\)")

  m3b <- jaba_model({
    p ~ normal(0, 2)
    y ~ bernoulli(p = p)
  })
  expect_error(jaba_check(m3b, data = list(y = rbinom(10, 1L, 0.5))), "bernoulli\\(logit =")

  # 4. Index out of bounds & NA
  m4 <- jaba_model({
    a ~ normal(0, 2, dim = J)
    s ~ pc_sd(1, 0.01)
    y ~ normal(a[item], s)
  })
  expect_error(jaba_check(m4, data = list(y = rnorm(4), item = c(1L, 2L, 4L, 1L), J = 3L)), "out of bounds")
  expect_error(jaba_check(m4, data = list(y = rnorm(4), item = c(1L, NA_integer_, 2L, 1L), J = 3L)), "contains NA")

  # 5. Mixture symmetry auto-break
  m5 <- jaba_model({
    p ~ dirichlet(alpha_p)
    lp ~ normal(0, 2, dim = c(J, 2))
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ bernoulli(logit = lp[item, cls[person]])
  })
  chk5 <- jaba_check(m5, data = list(y = rbinom(12, 1L, 0.5),
    person = rep(1:4, 3), item = rep(1:3, each = 4), n = 4L, J = 3L, alpha_p = c(1, 1)))
  expect_true(is.matrix(chk5$symmetry_inits$lp))
  expect_false(identical(chk5$symmetry_inits$lp[, 1], chk5$symmetry_inits$lp[, 2]))

  # 6. Short-test binary Laplace warning
  m6 <- jaba_model({
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = n) |> laplace()
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  expect_warning(jaba_check(m6, data = list(y = rbinom(20, 1L, 0.5),
    person = rep(1:5, 4), item = rep(1:4, each = 5), n = 5L, J = 4L)), "integrate\\(\\)")
})

test_that("M2 torch_quad_obj matches RTMB and mirt on real LSAT7 2PL with |> integrate(points = 15)", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)

  Y <- mirt::expand.table(mirt::LSAT7)
  n <- nrow(Y)
  J <- ncol(Y)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(
    y = as.integer(Y[cbind(g$person, g$item)]),
    person = g$person,
    item = g$item,
    n = n,
    J = J
  )
  dsl <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = n) |> integrate(points = 15)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  inits <- list(a = rep(1, J), d = rep(0, J))

  fit_rtmb <- rtmb_ref("quad_lsat7_ml", local({
    f <- suppressMessages(jaba_ml(jaba_rtmb_build(dsl, data = dat, inits = inits)))
    list(ll = as.numeric(logLik(f)), coef = coef(f))
  }))
  fit_j <- suppressWarnings(jaba_fit(dsl, data = dat, method = "ml", inits = inits))
  fit_mirt <- mirt::mirt(Y, 1, verbose = FALSE)

  expect_lt(abs(as.numeric(logLik(fit_j)) - fit_rtmb$ll), 1e-4)
  expect_lt(abs(as.numeric(logLik(fit_j)) - mirt::extract.mirt(fit_mirt, "logLik")), 1e-3)
  expect_lt(max(abs(coef(fit_j) - fit_rtmb$coef)), 1e-3)
  fs <- as.numeric(mirt::fscores(fit_mirt, verbose = FALSE))
  expect_gt(cor(fit_j$report$eap, fs), 0.999)
})

test_that("M2 torch_quad_obj matches RTMB on GRM (ordered_logistic)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(707)
  n <- 50L
  J <- 3L
  K <- 4L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  ct <- t(apply(matrix(rnorm(J * (K - 1L)), J), 1L, sort))
  yo <- vapply(seq_len(nrow(g)), \(r) {
    sample.int(K, 1L, prob = diff(c(0, plogis(ct[g$item[r], ] - th[g$person[r]]), 1)))
  }, integer(1L))
  dat <- list(y = (K + 1L) - yo, person = g$person, item = g$item, n = n, J = J)

  dsl <- jaba_model({
    cut ~ normal(0, 3, dim = c(J, 3))
    theta ~ normal(0, 1, dim = n) |> integrate(points = 11)
    y ~ ordered_logistic(theta[person], cut[item, ])
  })
  inits <- list(cut = ct)

  fit_rtmb <- rtmb_ref("quad_grm_ml", local({
    f <- suppressMessages(jaba_ml(jaba_rtmb_build(dsl, data = dat, inits = inits)))
    list(ll = as.numeric(logLik(f)), coef = coef(f))
  }))
  fit_j <- suppressWarnings(jaba_fit(dsl, data = dat, method = "ml", inits = inits))
  expect_lt(abs(as.numeric(logLik(fit_j)) - fit_rtmb$ll), 1e-3)
  expect_lt(max(abs(coef(fit_j) - fit_rtmb$coef)), 1e-3)
})

test_that("M2 torch_quad_obj handles hybrid enumerate() + integrate() (Mixture 2PL)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(808)
  n <- 60L
  J <- 4L
  cls_t <- sample(1:2, n, replace = TRUE, prob = c(0.4, 0.6))
  th_t <- rnorm(n, mean = c(-0.8, 0.8)[cls_t], sd = 1)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(1.2 * th_t[g$person] - 0.3))
  dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, alpha_p = c(1, 1))

  dsl <- jaba_model({
    p ~ dirichlet(alpha_p)
    mu ~ normal(0, 3, dim = 2)
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    cls ~ categorical(p, dim = n) |> enumerate()
    theta ~ normal(mu[cls], 1, dim = n) |> integrate(points = 9)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  inits <- list(p = c(0.4, 0.6), mu = c(-0.5, 0.5), a = rep(1, J), d = rep(0, J))

  fit_rtmb <- rtmb_ref("quad_mix2pl_map", local({
    f <- suppressMessages(jaba_ml(jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = TRUE)))
    list(nll = f$nll, coef = coef(f))
  }))
  fit_j <- jaba_fit(dsl, data = dat, method = "map", inits = inits)
  expect_lt(abs(-fit_j$nll - (-fit_rtmb$nll)), 1e-2)
  expect_lt(max(abs(coef(fit_j) - fit_rtmb$coef)), 1e-2)
  pc_adapt <- fit_j$report$post_class
  expect_equal(dim(pc_adapt), c(n, 2L))
  expect_lt(max(abs(rowSums(pc_adapt) - 1)), 1e-12)
})

test_that("jaba_fit(method = 'elgm') matches jaba_elgm() on GMM (enumerate) and 1D random intercept (integrate)", {
  skip_if_no_torch()
  skip_if_not_installed("aghq")
  skip_if_not_installed("mvQuad")
  torch::torch_set_num_threads(1L)

  # 1. GMM ELGM
  set.seed(606)
  n <- 150L
  z <- sample(1:2, n, replace = TRUE, prob = c(0.4, 0.6))
  y <- rnorm(n, mean = c(-1.5, 2.0)[z], sd = c(0.7, 0.9)[z])
  dat_gmm <- list(y = y, n = n, alpha_p = c(1, 1))
  dsl_gmm <- jaba_model({
    p ~ dirichlet(alpha_p)
    mu ~ normal(0, 5, dim = 2)
    sd ~ pc_sd(1, 0.01, dim = 2)
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ normal(mu[cls], sd[cls])
  })
  inits_gmm <- list(p = c(0.5, 0.5), mu = c(-1, 1), sd = c(1, 1))

  lnc_rtmb_gmm <- rtmb_ref("quad_gmm_elgm_lnc", aghq::get_log_normconst(suppressMessages(
    jaba_elgm(dsl_gmm, data = dat_gmm, inits = inits_gmm, k = 3, grid = "sparse"))$quad))
  fit_torch_gmm <- jaba_fit(dsl_gmm, data = dat_gmm, method = "elgm", inits = inits_gmm, k = 3, grid = "sparse")
  expect_lt(abs(fit_torch_gmm$log_normconst - lnc_rtmb_gmm), 0.05)

  # 2. 1D random intercept ELGM
  set.seed(909)
  ng <- 20L
  grp <- rep(seq_len(ng), each = 6L)
  u_t <- rnorm(ng, 0, 0.7)
  y_ri <- 1.0 + u_t[grp] + rnorm(length(grp), 0, 0.5)
  dat_ri <- list(y = y_ri, grp = grp, ng = ng)
  dsl_ri <- jaba_model({
    mu ~ normal(0, 5)
    s_u ~ pc_sd(1, 0.01)
    s_e ~ pc_sd(1, 0.01)
    u ~ normal(0, s_u, dim = ng) |> integrate(points = 11)
    y ~ normal(mu + u[grp], s_e)
  })
  fit_rtmb_ri <- rtmb_ref("quad_ri_elgm", local({
    f <- suppressMessages(jaba_elgm(dsl_ri, data = dat_ri, k = 3, grid = "sparse"))
    list(lnc = aghq::get_log_normconst(f$quad), mean = f$summary[, "mean"])
  }))
  fit_torch_ri <- jaba_fit(dsl_ri, data = dat_ri, method = "elgm", k = 3, grid = "sparse")
  expect_lt(abs(fit_torch_ri$log_normconst - fit_rtmb_ri$lnc), 0.05)
  expect_lt(max(abs(fit_torch_ri$summary$mean - fit_rtmb_ri$mean)), 1e-2)
})
