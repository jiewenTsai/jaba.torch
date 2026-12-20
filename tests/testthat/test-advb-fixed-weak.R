test_that("retained fit$hessian, records$H_source, and advb_weak work on identified and non-identified 2PL", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  set.seed(5)
  n <- 800L
  j <- 8L
  y <- matrix(rbinom(n * j, 1L, plogis(outer(rnorm(n), runif(j, 0.8, 1.8)) - rep(rnorm(j), each = n))), n)
  mod <- list(
    d = 1L,
    par = list(a = jaba.torch:::advb_t(rep(0, j)), b = jaba.torch:::advb_t(rep(0, j))),
    data = list(y = jaba.torch:::advb_t(y)),
    lj = function(par, u, dat) {
      eta <- u * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
    }
  )

  fit_with <- function(..., be = "auto") {
    mod |> advb_setup(points = 21L, backend = be) |> advb_fit(se = TRUE, ...)
  }

  ref <- fit_with()
  x <- jaba.torch:::advb_pack(ref$par)
  expect_lt(max(abs(ref$hessian %*% ref$vcov - diag(2L * j))), 1e-8)
  expect_identical(rownames(ref$hessian)[c(1L, j + 1L)], c("a[1]", "b[1]"))
  expect_equal(ref$records$H_source, "mml")
  expect_equal(ref$records$hessian, "fixed")

  w <- jaba_weak(ref)
  expect_s3_class(w, "advb_weak")
  expect_equal(w$n_nonpositive, 0L)
  expect_true(is.finite(w$condition))
  expect_output(print(w), "eigenvalues of the outer Hessian")

  # Fix b[3] at its MLE: other params unchanged, fixed SE = 0, vcov full size, H shrinks by 1, logLik df drops by 1
  v <- rep(NA_real_, j)
  v[3L] <- x[j + 3L]
  f1 <- fit_with(fixed = list(b = v))
  d1 <- max(abs(jaba.torch:::advb_pack(f1$par) - x)[-(j + 3L)] / ref$se[-(j + 3L)])
  expect_lt(d1, 0.01)
  expect_lt(abs(f1$value - ref$value), 1e-6)
  expect_equal(unname(f1$se[j + 3L]), 0)
  expect_equal(dim(f1$vcov), c(2L * j, 2L * j))
  expect_equal(dim(f1$hessian), c(2L * j - 1L, 2L * j - 1L))
  expect_identical(f1$records$fixed, "b[3]")
  expect_equal(attr(logLik(f1), "df"), attr(logLik(ref), "df") - 1L)

  # R backend matches C++ backend
  f1r <- fit_with(fixed = list(b = v), be = "r")
  expect_lt(max(abs(jaba.torch:::advb_pack(f1r$par) - jaba.torch:::advb_pack(f1$par))), 1e-5)
  expect_lt(max(abs(f1r$se - f1$se)), 1e-5)

  # Non-identified model: b[1] + c only identified as sum
  mod_bad <- list(
    d = 1L,
    par = list(a = jaba.torch:::advb_t(rep(0, j)), b = jaba.torch:::advb_t(rep(0, j)), c = jaba.torch:::advb_t(0)),
    data = list(y = jaba.torch:::advb_t(y)),
    lj = function(par, u, dat) {
      eta <- u * par$a$exp() - par$b - torch::torch_cat(list(par$c$reshape(1L), torch::torch_zeros(j - 1L, dtype = par$c$dtype)))
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
    }
  )
  fb <- suppressWarnings(mod_bad |> advb_setup(points = 21L) |> advb_fit(se = TRUE))
  expect_null(fb$vcov)
  expect_true(!is.null(fb$hessian))
  wb <- advb_weak(fb)
  top <- wb$directions[[1L]]
  expect_setequal(top$par[1:2], c("b[1]", "c"))
  expect_true(all(abs(abs(top$loading[1:2]) - sqrt(0.5)) < 0.01))
  expect_lt(abs(wb$values[1L]), 1e-6 * max(wb$values))

  # Fixing c at 0 restores identifiability and matches 2PL
  fbf <- mod_bad |> advb_setup(points = 21L) |> advb_fit(se = TRUE, fixed = list(c = 0))
  expect_true(!is.null(fbf$vcov))
  expect_lt(max(abs(jaba.torch:::advb_pack(fbf$par[c("a", "b")]) - x)), 1e-4)
  expect_equal(unname(fbf$se[length(fbf$se)]), 0)

  # Profile check on a[1]: +-1 SE gives delta ~ 1
  pr <- advb_profile(ref, par = "a", index = 1L, grid = x[1L] + c(-1, 0, 1) * ref$se[1L], threads = 1L)
  expect_s3_class(pr, "advb_profile")
  expect_true(all(pr$table$delta[c(1L, 3L)] > 0.85 & pr$table$delta[c(1L, 3L)] < 1.15))
  expect_output(print(pr), "advb_profile for a\\[1\\]")
})

test_that("fixed works on psi layer and rejects unsupported combinations", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  set.seed(11)
  n <- 240L
  j <- 6L
  y <- matrix(rbinom(n * j, 1L, plogis(outer(rnorm(n), runif(j, 0.8, 1.8)) - rep(rnorm(j), each = n))), n)
  mod_p <- list(
    d = 1L,
    par = list(
      a = jaba.torch:::advb_t(rep(0, j)),
      mu = jaba.torch:::advb_t(0),
      ls = jaba.torch:::advb_t(0),
      b = jaba.torch:::advb_t(rep(0, j))
    ),
    data = list(y = jaba.torch:::advb_t(y)),
    lj = function(par, u, dat) {
      eta <- u * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
    },
    prior = function(par) -((-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls)$sum())
  )
  p0 <- mod_p |> advb_setup(points = 15L, psi = "b") |> advb_fit(se = TRUE, threads = 1L)
  xp <- jaba.torch:::advb_pack(p0$par[c("a", "mu", "ls")])
  vp <- rep(NA_real_, j)
  vp[2L] <- xp[2L]
  p1 <- mod_p |> advb_setup(points = 15L, psi = "b") |> advb_fit(se = TRUE, threads = 1L, fixed = list(a = vp))
  dp <- max(abs(jaba.torch:::advb_pack(p1$par[c("a", "mu", "ls")]) - xp)[-2L] / p0$se[seq_along(xp)][-2L])
  expect_lt(dp, 0.01)
  expect_equal(unname(p1$se[2L]), 0)
  expect_equal(nrow(p1$vcov), nrow(p0$vcov))
  expect_equal(nrow(p1$hessian), length(xp) - 1L)

  expect_error(mod_p |> advb_setup(points = 15L, psi = "b") |> advb_fit(fixed = list(b = rep(0, j))), "psi cannot be fixed")
  expect_error(mod_p |> advb_setup(points = 15L, psi = "b") |> advb_fit(fixed = list(a = 1)), "must have 6 values")
  expect_error(mod_p |> advb_setup(embedding = "learned", objective = "elbo", K = 4L) |> advb_fit(fixed = list(mu = 0)), "solved embeddings only")
  expect_error(mod_p |> advb_setup(objective = "laplace") |> advb_fit(se = TRUE, fixed = list(mu = 0)), "sandwich")
})

test_that("jaba_fit uses natural-scale fixed, enforces bounds, supports d=0, jaba_profile, and jaba_draws", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  # 1. Natural-scale fixed on 2PL (lognormal a)
  set.seed(21)
  N <- 250L
  J <- 4L
  th <- rnorm(N)
  y <- matrix(rbinom(N * J, 1L, plogis(outer(th, c(1.5, 1.1, 0.9, 1.3)) - rep(c(-0.4, -0.1, 0.2, 0.5), each = N))), N, J)
  dat <- list(N = N, J = J, person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), y = as.integer(y))
  m_2pl <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 11)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  f_fix <- jaba_fit(m_2pl, dat, method = "mml", fixed = list(a = c(1.5, NA, NA, NA)), se = TRUE, threads = 1L)
  expect_equal(unname(coef(f_fix)[["a[1]"]]), 1.5, tolerance = 1e-10)
  expect_equal(unname(f_fix$se[1L]), 0)
  expect_error(jaba_fit(m_2pl, dat, method = "mml", fixed = list(a = c(-0.5, NA, NA, NA))), "must be > 0")

  # jaba_profile on natural scale (difficulty b[2]: well-behaved two-sided profile vs Wald CI)
  f_free <- jaba_fit(m_2pl, dat, method = "mml", se = TRUE, threads = 1L)
  pr_nat <- jaba_profile(f_free, par = "b", index = 2L, n_points = 9L, span = 2.8, threads = 1L)
  expect_true(is.finite(pr_nat$lower) && is.finite(pr_nat$upper))
  rep_f <- jaba_report(f_free)
  row_b2 <- rep_f[rep_f$par == "b[2]", ]
  expect_lt(abs(pr_nat$lower - row_b2$lower) / row_b2$se, 0.5)
  expect_lt(abs(pr_nat$upper - row_b2$upper) / row_b2$se, 0.5)
  # Natural-scale explicit grid on lognormal parameter a[1]
  a1_hat <- rep_f[rep_f$par == "a[1]", "estimate"]
  pr_a1 <- jaba_profile(f_free, par = "a", index = 1L, grid = c(a1_hat * 0.7, a1_hat, a1_hat * 1.4), threads = 1L)
  expect_equal(pr_a1$table$par_value, c(a1_hat * 0.7, a1_hat, a1_hat * 1.4), tolerance = 1e-10)
  expect_lt(abs(pr_a1$table$delta[2L]), 1e-4)

  # jaba_draws works on fixed-constrained fit (q = 0)
  f_map_fx <- jaba_fit(m_2pl, dat, method = "map", fixed = list(a = c(1.5, NA, NA, NA)), se = TRUE, threads = 1L)
  dr0 <- jaba_draws(f_map_fx, n_chains = 4L, n_warmup = 8L, n_samples = 10L, seed = 3L, threads = 2L)
  expect_equal(dim(dr0$draws)[3L], 2L * J - 1L)
  a1_row <- dr0$natural$summary[dr0$natural$summary$par == "a[1]", ]
  expect_equal(a1_row$mean, 1.5, tolerance = 1e-10)
  expect_equal(a1_row$sd, 0, tolerance = 1e-10)

  # jaba_draws works on fixed-constrained fit (q > 0 psi layer)
  m_psi <- jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    b ~ normal(0, 2, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE)
  })
  fp_fx <- jaba_fit(m_psi, dat, method = "map", fixed = list(a = c(1.2, NA, NA, NA)), se = TRUE, threads = 1L)
  dr1 <- jaba_draws(fp_fx, n_chains = 4L, n_warmup = 6L, n_samples = 8L, seed = 3L, threads = 2L)
  expect_equal(dim(dr1$draws)[3L], J - 1L)
  expect_equal(dr1$natural$summary$mean[dr1$natural$summary$par == "a[1]"], 1.2, tolerance = 1e-10)

  # 2. d = 0 GLM and truncated bound check
  set.seed(22)
  x <- rnorm(120)
  yb <- rbinom(120, 1L, plogis(-0.2 + 1.1 * x))
  m_glm <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    y ~ bernoulli(logit = b0 + b1 * x, observed = TRUE)
  })
  fg <- jaba_fit(m_glm, list(x = x, y = yb), method = "mml", fixed = list(b1 = 0), se = TRUE)
  expect_equal(unname(coef(fg)[["b1"]]), 0, tolerance = 1e-10)
  expect_equal(unname(coef(fg)[["b0"]]), qlogis(mean(yb)), tolerance = 1e-4)
  expect_true(is.finite(jaba_weak(fg)$condition))

  m_tr <- jaba_model({
    mu ~ normal(0, 5, lower = 0)
    s ~ lognormal(0, 0.5)
    y ~ normal(mu, s, observed = TRUE)
  })
  expect_error(jaba_fit(m_tr, list(y = rnorm(20)), method = "mml", fixed = list(mu = -1)), "outside the parameter bounds|must be > 0")
})

test_that("d = 0 + laplace() supports fixed and IWVI one-step retains fit$hessian", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)

  set.seed(31)
  G <- 20L
  grp <- rep(seq_len(G), each = 6L)
  y <- rbinom(G * 6L, 1L, plogis(-0.2 + rnorm(G, 0, 0.8)[grp]))
  m_glmm <- jaba_model({
    mu ~ normal(0, 5)
    sd_u ~ lognormal(0, 0.5)
    u ~ normal(0, sd_u, dim = G) |> laplace()
    y ~ bernoulli(logit = mu + u[grp], observed = TRUE)
  })
  fl <- jaba_fit(m_glmm, list(G = G, grp = grp, y = y), method = "mml", fixed = list(sd_u = 0.8), se = TRUE)
  expect_equal(unname(fl$se[2L]), 0)
  expect_equal(dim(fl$hessian), c(1L, 1L))
  expect_true(is.finite(jaba_weak(fl)$condition))

  # IWVI one-step retains fit$hessian
  set.seed(2)
  d <- 2L
  n <- 300L
  j <- 8L
  dim_of <- rep(seq_len(d), each = 4L)
  y2 <- matrix(rbinom(n * j, 1L, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.8)), 2L, rnorm(j)))), n, j)
  load_t <- jaba.torch:::advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  mod_iw <- list(
    d = d,
    par = list(a = jaba.torch:::advb_t(rep(0, j)), b = jaba.torch:::advb_t(rep(0, j))),
    data = list(y = jaba.torch:::advb_t(y2)),
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, load_t$t()) * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
    }
  )
  fi <- mod_iw |> advb_setup(embedding = "learned", objective = "iwae", K = 16L, points = 11L,
    iwvi = list(batch = 150L, steps = 400L, lr = 0.05)) |> advb_fit(se = TRUE, threads = 1L)
  expect_equal(fi$records$se_kind, "one step to the MLE")
  expect_equal(fi$records$H_source, "one step to the MLE")
  expect_true(!is.null(fi$hessian))
  expect_equal(jaba_weak(fi)$n_nonpositive, 0L)
})
