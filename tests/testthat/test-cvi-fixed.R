# fix() with collapsed variational inference, simulated data and the score check. The normal crossed model has an exact
# marginal likelihood, and there the variational bound with many draws equals it.

cf_data <- local({
  set.seed(3)
  N <- 40L; J <- 12L
  d <- expand.grid(id = seq_len(N), r = seq_len(J))
  d <- d[sample(nrow(d), 300L), ]
  y <- 0.5 + rnorm(N, 0, 1.1)[d$id] + rnorm(J, 0, 0.8)[d$r] + rnorm(300L, 0, 0.7)
  vb <- replace(rep(NA_real_, J), c(2L, 5L, 9L, 11L), c(1.5, -1, 0.3, 2))
  vt <- replace(rep(NA_real_, N), 1:8, seq(-3, 3, length.out = 8L))
  list(y = y, id = d$id, r = d$r, N = N, J = J, vb = vb, vt = vt)
})
# theta: persons, b: raters. th, b: what follows the prior, for example "|> fix(vb)"
cf_model <- function(th, b) {
  eval(parse(text = sprintf("jaba_model({
    m ~ normal(0, 100)
    s ~ half_normal(100)
    sb ~ half_normal(100)
    e ~ half_normal(100)
    theta ~ normal(0, s, dim = N) %s
    b ~ normal(0, sb, dim = J) %s
    y ~ normal(m + theta[id] + b[r], e, observed = TRUE)
  })", th, b)))
}
# by hand: y is multivariate normal with the fixed values in its mean. as_data adds their density
cf_hand <- function(vb = NULL, vt = NULL, as_data = FALSE) {
  d <- cf_data
  vb <- vb %||% rep(NA_real_, d$J)
  vt <- vt %||% rep(NA_real_, d$N)
  A <- outer(d$id, seq_len(d$N), `==`) + 0
  B <- outer(d$r, seq_len(d$J), `==`) + 0
  fb <- !is.na(vb)
  ft <- !is.na(vt)
  known <- drop(A[, ft, drop = FALSE] %*% vt[ft] + B[, fb, drop = FALSE] %*% vb[fb])
  VA <- tcrossprod(A[, !ft, drop = FALSE])
  VB <- tcrossprod(B[, !fb, drop = FALSE])
  nll <- function(p) {
    L <- chol(exp(2 * p[2L]) * VA + exp(2 * p[3L]) * VB + diag(exp(2 * p[4L]), length(d$y)))
    out <- sum(log(diag(L))) + 0.5 * length(d$y) * log(2 * pi) + 0.5 * sum(backsolve(L, d$y - known - p[1L], transpose = TRUE)^2)
    if (as_data) out <- out - sum(dnorm(vb[fb], 0, exp(p[3L]), log = TRUE)) - sum(dnorm(vt[ft], 0, exp(p[2L]), log = TRUE))
    out
  }
  o <- optim(c(0.5, 0, 0, 0), nll, method = "L-BFGS-B", lower = -3, upper = 3, control = list(factr = 10), hessian = TRUE)
  list(est = c(m = o$par[1L], s = exp(o$par[2L]), sb = exp(o$par[3L]), e = exp(o$par[4L])), value = o$value,
    se = sqrt(diag(solve(o$hessian))) * c(1, exp(o$par[2:4])))
}
cf_fit <- function(th, b, psi = "cvi", ...) {
  suppressMessages(jaba_fit(cf_model(th, b), cf_data, method = "mml", psi = psi, threads = 1L, ...))
}

test_that("CVI with fix() on the raters, the persons or both equals the exact answer under both rules", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  for (rule in c(FALSE, TRUE)) {
    fix <- \(v) sprintf("|> fix(%s%s)", v, if (rule) ", as_data = TRUE" else "")
    cases <- list(
      list(th = "|> quadrature()", b = fix("vb"), vb = cf_data$vb),
      list(th = fix("vt"), b = "|> variational()", vt = cf_data$vt, psi = "auto"),
      list(th = fix("vt"), b = fix("vb"), vb = cf_data$vb, vt = cf_data$vt)
    )
    for (z in cases) {
      h <- cf_hand(z$vb, z$vt, rule)
      f <- cf_fit(z$th, z$b, z$psi %||% "cvi", cvi = list(S = 64L))
      info <- paste(z$th, z$b)
      expect_identical(f$spec$psi_method, "cvi", info = info)
      expect_equal(f$convergence, 0L, info = info)
      expect_lt(max(abs(coef(f)[names(h$est)] - h$est) / h$se), 0.01)
      expect_equal(f$value, h$value, tolerance = 1e-5, info = info)
      expect_equal(unname(sqrt(diag(vcov(f, natural = TRUE)))[1:4]), h$se, tolerance = 0.01, info = info)
      # the draws are evaluated in one pass, with the fixed elements at their values in every draw
      expect_true(f$records$cvi$stacked, info = info)
      if (!is.null(z$vb)) {
        at <- which(!is.na(z$vb))
        expect_equal(f$records$cvi$psi_mean[at], z$vb[at], tolerance = 1e-6)
        expect_equal(f$records$cvi$psi_sd[at], rep(0, length(at)))
      }
    }
  }
})

test_that("the stacked prior and log density equal the sum over the draws when elements are fixed", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  for (rule in c("", ", as_data = TRUE")) for (bayes in c(FALSE, TRUE)) {
    gm <- jaba.torch:::gen_model(cf_model("|> quadrature()", sprintf("|> fix(vb%s)", rule)), cf_data, bayes = bayes)
    set.seed(9)
    S <- 3L
    x <- matrix(rnorm(cf_data$J * S), cf_data$J)
    big <- gm$par
    big$b <- lumos::lumos_tensor(as.vector(x))
    dat <- lapply(gm$data, \(t) t$`repeat`(c(S, rep(1L, t$ndim - 1L))))
    dat$draw__ <- lumos::lumos_tensor(matrix(rep(seq_len(S) - 1, each = gm$n_unit), ncol = 1L))
    u <- lumos::lumos_tensor(array(0.3, c(gm$n_unit, 1L, 1L)))
    big_u <- lumos::lumos_tensor(array(0.3, c(S * gm$n_unit, 1L, 1L)))
    one <- lapply(seq_len(S), \(s) {
      p <- replace(gm$par, "b", list(lumos::lumos_tensor(x[, s])))
      list(prior = as.numeric(gm$prior(p)), lj = as.numeric(gm$lj(p, u, gm$data)))
    })
    expect_equal(as.numeric(gm$prior_stacked(S)(big)), sum(vapply(one, `[[`, 0, "prior")), tolerance = 1e-12)
    expect_equal(as.numeric(gm$lj(big, big_u, dat)), unlist(lapply(one, `[[`, "lj")), tolerance = 1e-12)
  }
})

test_that("simulated data keep the fixed elements at their values under both rules", {
  skip_if_no_torch()
  d <- cf_data
  for (rule in c("", ", as_data = TRUE")) for (psi in c("laplace", if (lumos::lumos_ad_available()) "cvi")) {
    f <- cf_fit(sprintf("|> fix(vt%s)", rule), sprintf("|> fix(vb%s)", rule), psi)
    s <- jaba_simulate(f, nsim = 40L, seed = 4L)
    expect_setequal(names(s[[1L]]$data), names(d))
    expect_setequal(names(s[[1L]]$latent), c("theta", "b"))
    for (z in s[1:3]) {
      expect_identical(z$latent$b[!is.na(d$vb)], d$vb[!is.na(d$vb)])
      expect_identical(z$latent$theta[!is.na(d$vt)], d$vt[!is.na(d$vt)])
    }
    p <- as.list(coef(f)[c("m", "s", "sb", "e")])
    free <- function(v, x) unlist(lapply(s, \(z) z$latent[[v]][is.na(x)]))
    expect_equal(sd(free("b", d$vb)), p$sb, tolerance = 0.15)
    expect_equal(sd(free("theta", d$vt)), p$s, tolerance = 0.1)
    e <- unlist(lapply(s, \(z) z$data$y - p$m - z$latent$theta[d$id] - z$latent$b[d$r]))
    expect_equal(c(mean(e), sd(e)), c(0, p$e), tolerance = 0.05)
  }
})

test_that("jaba_simulate() with fix() on a parameter whose prior is estimated, and with tie()", {
  skip_if_no_torch()
  set.seed(8)
  g <- expand.grid(id = 1:50, k = 1:5)
  d <- list(y = rnorm(250, rnorm(50)[g$id] - seq(-1, 1, length.out = 5)[g$k], 0.6), id = g$id, k = factor(paste0("q", g$k)), N = 50, K = 5,
    v = c(NA, -0.5, NA, 0.5, NA))
  f <- suppressMessages(jaba_fit(jaba_model({
    sd0 ~ half_normal(2)
    d ~ normal(0, sd0, dim = K) |> fix(v, as_data = TRUE)
    e ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ normal(theta[id] - d[k], e, observed = TRUE)
  }), d, method = "mml", threads = 1L))
  s <- jaba_simulate(f, 2L)
  expect_setequal(names(s[[1L]]$data), names(d))
  expect_identical(s[[1L]]$latent$d[c(2L, 4L)], c(-0.5, 0.5))
  # tied raters 1 and 3 share one draw; rater 2 stays at its value
  f <- suppressMessages(jaba_fit(cf_model("|> quadrature()", "|> tie(lab) |> fix(v)"),
    c(cf_data, list(lab = c("a", NA, "a", rep(NA, 9)), v = replace(rep(NA_real_, 12), 2, 1.5))), method = "mml", threads = 1L))
  b <- jaba_simulate(f, 1L)[[1L]]$latent$b
  expect_length(b, 12L)
  expect_identical(b[2L], 1.5)
  expect_identical(b[1L], b[3L])
  expect_identical(anyDuplicated(b[-3L]), 0L)
})

test_that("jaba_score_check() of a normal model with fixed elements finds no bias, and names the free elements", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  for (rule in c("", ", as_data = TRUE")) for (psi in c("laplace", "cvi")) {
    f <- cf_fit("|> quadrature()", sprintf("|> fix(vb%s)", rule), psi, cvi = if (psi == "cvi") list(S = 64L))
    t <- jaba_score_check(f, nsim = 20L, n_draws = 50L)$table
    expect_identical(t$parameter, c("m", "s", "sb", "e"))
    expect_true(all(abs(t$bias) < 4 * t$mcse + 0.02))
    expect_true(all(abs(t$unit) < 1e-8))
  }
  d <- cf_data
  d$k <- factor(rep(c("easy", "mid", "hard"), 100L), levels = c("easy", "mid", "hard"))
  f <- suppressMessages(jaba_fit(jaba_model({
    d ~ normal(0, 5, dim = 3) |> fix(c(0, NA, NA))
    s ~ half_normal(5)
    sb ~ half_normal(5)
    e ~ half_normal(5)
    theta ~ normal(0, s, dim = N) |> quadrature()
    b ~ normal(0, sb, dim = J) |> laplace()
    y ~ normal(d[k] + theta[id] + b[r], e, observed = TRUE)
  }), d, method = "map", threads = 1L))
  expect_identical(jaba_score_check(f, nsim = 10L, n_draws = 20L)$table$parameter, c("d[mid]", "d[hard]", "s", "sb", "e"))
})
