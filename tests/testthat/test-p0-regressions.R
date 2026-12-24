# 2026-12-20 對抗審查的 6 項 P0 回歸測試（HANDOFF_REFACTOR_2026-12-20.md Step 1.2）

p0_2pl <- function(N = 200L, J = 10L, seed = 1L) {
  set.seed(seed)
  th <- rnorm(N)
  a <- runif(J, 0.8, 1.6)
  b <- seq(-1, 1, length.out = J)
  Y <- matrix(rbinom(N * J, 1L, plogis(outer(th, a) - matrix(a * b, N, J, byrow = TRUE))), N)
  list(
    model = jaba_model({
      a ~ lognormal(0, 1, dim = J)
      b ~ normal(0, 5, dim = J)
      theta ~ normal(0, 1, dim = N) |> quadrature()
      y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
    }),
    data = list(y = as.vector(Y), person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), N = N, J = J)
  )
}

test_that("P0-1: jaba_draws(units = TRUE) draws psi from N(psi_hat, H^-1); psi_sd matches the report SE", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(11)
  G <- 15L
  n_per <- 8L
  J <- 5L
  N <- G * n_per
  grp <- rep(seq_len(G), each = n_per)
  u <- rnorm(G, 0, 0.8)
  th <- rnorm(N)
  b <- seq(-1, 1, length.out = J)
  Y <- matrix(rbinom(N * J, 1L, plogis(outer(th + u[grp], rep(1, J)) - matrix(b, N, J, byrow = TRUE))), N)
  dat <- list(y = as.vector(Y), person = rep(seq_len(N), J), item = rep(seq_len(J), each = N), gp = grp, N = N, J = J, G = G)
  m <- jaba_model({
    b ~ normal(0, 2, dim = J)
    u ~ normal(0, 0.8, dim = G) |> laplace()
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 9)
    y ~ bernoulli(logit = theta[person] + u[gp[person]] - b[item], observed = TRUE)
  })
  f <- jaba_fit(m, dat, method = "map", se = TRUE, threads = 1L)
  rp <- jaba_report(f)
  se_u <- rp$se[rp$layer == "psi"]
  d <- jaba_draws(f, n_chains = 4L, n_warmup = 20L, n_samples = 30L, seed = 3L, threads = 1L, units = TRUE, unit_draws = 120L)
  expect_false(anyNA(d$units$psi_draws))
  ratio <- d$units$psi_sd / se_u
  expect_true(all(ratio > 0.75 & ratio < 1.30))
  # 摘要表欄位統一
  expect_identical(names(d$summary), c("par", "mean", "sd", "q025", "q500", "q975", "rhat", "ess"))
  expect_identical(names(d$natural$summary), names(d$summary))
})

test_that("P0-2: coef(natural = TRUE) and summary() do not depend on vcov", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  x <- p0_2pl(N = 150L, J = 6L)
  f_se <- jaba_fit(x$model, x$data, se = TRUE, threads = 1L)
  f_no <- jaba_fit(x$model, x$data, se = FALSE, threads = 1L)
  c1 <- coef(f_se, natural = TRUE)
  c2 <- coef(f_no, natural = TRUE)
  expect_identical(names(c1), names(c2))
  expect_lt(max(abs(c1 - c2)), 1e-12)
  expect_true(all(c2[grepl("^a\\[", names(c2))] > 0))
  s_no <- summary(f_no)
  expect_identical(names(s_no), c("par", "layer", "estimate", "se", "lower", "upper"))
  expect_equal(s_no$estimate, unname(c2))
  expect_true(all(is.na(s_no$se)))
})

test_that("P0-3: half_normal() scale uses the log transform; profile, units and intervals stay in support", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  G <- 30L
  grp <- rep(seq_len(G), each = 8L)
  mk <- function(su) list(y = 1 + rnorm(G, 0, su)[grp] + rnorm(G * 8L), grp = grp, G = G)
  m <- jaba_model({
    mu ~ normal(0, 5)
    su ~ half_normal(2)
    se ~ lognormal(0, 1)
    u ~ normal(0, su, dim = G) |> quadrature()
    y ~ normal(mu + u[grp], se, observed = TRUE)
  })
  f <- jaba_fit(m, mk(0.7), se = TRUE, threads = 1L)
  expect_identical(f$spec$module$fixed_meta$su$kind, "log")
  pr <- jaba_profile(f, "su", span = 3)
  expect_true(is.finite(pr$lower) && pr$lower > 0)
  f0 <- jaba_fit(m, mk(0), se = TRUE, units = TRUE, threads = 1L)
  expect_true(all(is.finite(as.numeric(f0$units$sd))))
  rp <- jaba_report(f0)
  expect_gt(rp$lower[rp$par == "su"], 0)
})

test_that("P0-4: the fitted model does not carry the IR or a second copy of the long data", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  x <- p0_2pl(N = 200L, J = 10L)
  f <- jaba_fit(x$model, x$data, se = TRUE, threads = 1L)
  # 產生的函數（lj、prior、natural）搬到只裝它們用到的變數的小環境：走遍它們碰得到的環境，不該有 IR、
  # 產生器的框架，也不該有長度隨 N x J 成長的 R 向量（資料只在 module$data 的張量裡有一份）
  found <- character()
  seen <- new.env()
  walk <- function(e, depth = 0L) {
    if (depth > 200L || is.null(e) || isNamespace(e) || identical(e, globalenv()) || identical(e, emptyenv()) ||
      identical(e, baseenv())) return(invisible())
    key <- format(e)
    if (exists(key, envir = seen, inherits = FALSE)) return(invisible())
    assign(key, TRUE, envir = seen)
    look <- function(v, nm) {
      if (inherits(v, "torch_tensor")) return(invisible())
      if (is.list(v) && !is.null(v$reads) && !is.null(v$edges)) found <<- c(found, paste0("ir:", nm))
      if (is.atomic(v) && length(v) >= 500L) found <<- c(found, paste0("long:", nm))
      if (is.function(v)) walk(environment(v), depth + 1L)
      if (is.environment(v)) walk(v, depth + 1L)
      if (is.list(v)) for (z in v) look(z, nm)
    }
    for (nm in ls(e, all.names = TRUE)) {
      if (nm %in% c("build_decl", "static_env")) found <<- c(found, paste0("frame:", nm))
      look(get(nm, envir = e), nm)
    }
    walk(parent.env(e), depth + 1L)
  }
  md <- f$spec$module
  for (fn in c(list(md$lj, md$prior, md$transform$to_natural, md$transform$to_unconstrained))) if (is.function(fn)) walk(environment(fn))
  expect_identical(found, character())
  expect_lt(length(serialize(f, NULL)), 1.5 * 2^20)
})

test_that("P0-5: nobs(), BIC() for MML and MAP", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  x <- p0_2pl(N = 120L, J = 5L)
  f <- jaba_fit(x$model, x$data, method = "mml", se = FALSE, threads = 1L)
  # 有單位層潛在變項：觀測數是人數（和 mirt、lavaan 的 BIC 一致），列數另外給
  expect_identical(nobs(f), 120L)
  expect_identical(nobs(f, type = "rows"), 600L)
  expect_identical(attr(logLik(f), "nobs"), 120L)
  expect_equal(stats::BIC(f), -2 * as.numeric(logLik(f)) + attr(logLik(f), "df") * log(120))
  expect_true(is.finite(stats::BIC(f)))
  fm <- jaba_fit(x$model, x$data, method = "map", se = FALSE, threads = 1L)
  # MAP：眾數上不含先驗的對數概似，和逐人算的總和相同
  expect_no_warning(ll <- logLik(fm))
  expect_equal(as.numeric(ll), jaba_casewise(fm)$loglik_total, tolerance = 1e-8)
  expect_lt(as.numeric(ll), as.numeric(logLik(f)))
  expect_equal(attr(ll, "df"), 10L)
  expect_equal(stats::AIC(fm), -2 * as.numeric(ll) + 20)
})

test_that("logLik() of a MAP fit with a laplace() layer is the exact normal log-likelihood at the mode", {
  skip_if_no_torch()
  set.seed(1)
  g <- rep(1:20, each = 8)
  d <- list(y = 1 + rnorm(20)[g] + rnorm(160), g = g, G = 20)
  m <- jaba.ir::jaba_model({
    mu ~ normal(0, 2)
    tau ~ half_normal(1)
    s ~ half_normal(1)
    u ~ normal(0, tau, dim = G) |> laplace()
    y ~ normal(mu + u[g], s, observed = TRUE)
  })
  f <- jaba_fit(m, d, threads = 1L)
  k <- unlist(coef(f, natural = TRUE))
  V <- diag(k[["s"]]^2, 160) + k[["tau"]]^2 * outer(g, g, "==")
  r <- d$y - k[["mu"]]
  exact <- -0.5 * (160 * log(2 * pi) + as.numeric(determinant(V)$modulus) + sum(r * solve(V, r)))
  expect_equal(as.numeric(logLik(f)), exact, tolerance = 1e-8)
})

test_that("P0-6: markov() |> enumerate() and two enumerate() variables are refused; constrained laplace() starts inside", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(6)
  Tn <- 6L
  m_hmm <- jaba_model({
    p0 ~ dirichlet(c(1, 1))
    P ~ dirichlet(c(1, 1), dim = 2)
    z ~ markov(init = p0, trans = P, dim = Tn) |> enumerate()
    mu ~ normal(0, 3, dim = 2)
    y ~ normal(mu[z], 1, observed = TRUE)
  })
  expect_error(jaba_fit(m_hmm, list(y = rnorm(Tn), Tn = Tn)), "markov")
  N <- 40L
  m_two <- jaba_model({
    p1 ~ beta(1, 1)
    p2 ~ beta(1, 1)
    z1 ~ bernoulli(p1, dim = N) |> enumerate()
    z2 ~ bernoulli(p2, dim = N) |> enumerate()
    y ~ normal(z1 + z2, 1, observed = TRUE)
  })
  expect_error(jaba_fit(m_two, list(y = rnorm(N), N = N)), "multiple enumerate")
  m_pos <- jaba_model({
    mu ~ normal(0, 2)
    s ~ lognormal(0, 1) |> laplace()
    y ~ normal(mu, s, observed = TRUE)
  })
  f <- jaba_fit(m_pos, list(y = rnorm(40, 1, 2)), se = TRUE, threads = 1L)
  expect_true(all(is.finite(coef(f))))
  expect_gt(unname(coef(f)[["s[1]"]]), 0)
})
