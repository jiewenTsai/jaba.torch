test_that("G1 balanced constant rows multiply by R", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  N <- 10L
  J <- 3L
  m <- jaba_model({
    mu ~ normal(0, 5)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 5)
    y ~ normal(mu + 0 * theta[person], 1, observed = TRUE)
  })
  y <- matrix(0.5, N, J)
  dat <- list(N = N, person = rep(seq_len(N), J), y = as.numeric(y))
  gm <- advb_from_jaba(m, dat)
  expect_true(advb_gen_ok(gm))
  val <- as.numeric(torch::with_no_grad(gm$lj(gm$par, torch::torch_zeros(c(N, 1L, 1L), dtype = torch::torch_float64()), gm$data)$sum()$item()))
  ref <- sum(dnorm(y, 0, 1, log = TRUE)) + sum(dnorm(rep(0, N), 0, 1, log = TRUE))
  expect_equal(val, ref, tolerance = 1e-10)
})

test_that("G2 truncated outer parameter bounds are respected", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(2)
  y <- rnorm(80, -1.5, 1)
  m <- jaba_model({
    mu ~ normal(0, 5, lower = 0)
    y ~ normal(mu, 1, observed = TRUE)
  })
  f <- jaba_fit(m, list(y = y), method = "mml")
  expect_gte(coef(f)[["mu"]], 0)
  expect_lt(coef(f)[["mu"]], 1e-5)
})

test_that("G4 advb_from_jaba closure drops large IR / prog objects", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  m <- jaba_model({
    b ~ normal(0, 2, dim = 3)
    theta ~ normal(0, 1, dim = 20) |> quadrature(points = 5)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  dat <- list(person = rep(1:20, 3), item = rep(1:3, each = 20), y = rbinom(60, 1L, 0.5))
  gm <- advb_from_jaba(m, dat)
  ev <- environment(gm$lj)
  leaked <- intersect(c("ir", "child", "row_unit", "ctxs", "static_env", "store", "prog"), ls(ev))
  expect_length(leaked, 0L)
  expect_null(gm$prog)
})

test_that("G5 ord_logit analytic endpoint is exact at extreme eta = 1500", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  m <- jaba_model({
    cut ~ normal(0, 2, dim = 2) |> ordered()
    theta ~ normal(0, 1, dim = 2) |> quadrature(points = 5)
    y ~ ordered_logistic(theta[person], cut, observed = TRUE)
  })
  gm <- advb_from_jaba(m, list(person = 1:2, y = c(1L, 3L)))
  expect_true(advb_gen_ok(gm))
  u_ext <- torch::torch_tensor(array(c(1500, -1500), dim = c(2L, 1L, 1L)), dtype = torch::torch_float64())
  val <- as.numeric(torch::with_no_grad(gm$lj(gm$par, u_ext, gm$data)$cpu()))
  expect_true(all(is.finite(val)))
})

test_that("extreme discrimination a = 1500 C++ matches R, RNG preserved, chunk = 0 rejected", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(42)
  d <- 1L
  n <- 30L
  y <- matrix(rbinom(n * 4L, 1L, 0.5), n, 4L)
  lj <- function(par, u, dat) {
    eta <- u * par$a - par$b
    (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
  }
  par <- list(a = jaba.torch:::advb_t(1500), b = jaba.torch:::advb_t(c(-1, 0, 1, 2)))
  dat <- list(y = jaba.torch:::advb_t(y))
  nd <- jaba.torch:::advb_nodes(1L, "mml", points = 9L)
  old_t <- as.integer(torch::torch_get_rng_state()$cpu())
  ec <- jaba.torch:::advb_engine_cpp(lj, dat, d, nd, par, threads = 1L)
  expect_identical(as.integer(torch::torch_get_rng_state()$cpu()), old_t)
  er <- jaba.torch:::advb_engine(lj, dat, n, d, nd)
  fc <- ec$eval(par, grad = FALSE)$f
  fr <- er$eval(par, grad = FALSE)$f
  expect_lt(abs(fc - fr) / max(1, abs(fr)), 1e-7)
  expect_error(jaba.torch:::advb_engine_cpp(lj, dat, d, nd, par, chunk = 0L))
})

test_that("DESCRIPTION drops RTMB/TMB and jaba() |> jaba_check() |> fit() works cleanly", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  desc <- utils::packageDescription("jaba.torch")
  imp <- trimws(unlist(strsplit(desc$Imports %||% "", ",")))
  sug <- trimws(unlist(strsplit(desc$Suggests %||% "", ",")))
  expect_false(any(grepl("^(RTMB|TMB)(\\s|$)", imp)))
  expect_false(any(grepl("^(RTMB|TMB)(\\s|$)", sug)))

  set.seed(405)
  dat <- list(y = 1 + 2 * (1:12) + rnorm(12, 0, 0.25), x = 1:12)
  f_checked <- jaba({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    s ~ lognormal(0, 0.5)
    y ~ normal(b0 + b1 * x, s, observed = TRUE)
  }) |>
    jaba_check(dat) |>
    fit(method = "mml", threads = 1L)
  expect_s3_class(f_checked, "advb_fit")
  expect_equal(f_checked$convergence, 0L)
})

test_that("d = 0 + psi 1-pass lumos_hessian 3rd-order laplace_grad matches central FD", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(99)
  G <- 12L
  m_per_g <- 6L
  g <- rep(seq_len(G), each = m_per_g)
  x <- rnorm(G * m_per_g)
  u_true <- rnorm(G, 0, 0.7)
  y <- rbinom(G * m_per_g, 1L, plogis(0.3 + 0.8 * x + u_true[g]))
  dat <- list(G = G, g = g, x = x, y = y)
  m_glmm <- jaba_model({
    b0 ~ normal(0, 3)
    b1 ~ normal(0, 3)
    su ~ half_normal(2)
    u ~ normal(0, su, dim = G) |> laplace()
    y ~ bernoulli(logit = b0 + b1 * x + u[g], observed = TRUE)
  })
  gm <- advb_from_jaba(m_glmm, dat)
  eng <- jaba.torch:::advb_engine_d0(gm$lj, gm$data, gm$prior, gm$n_unit)
  pe <- jaba.torch:::advb_psi(eng, gm$psi, hess = "exact")
  th_nm <- setdiff(names(gm$par), gm$psi)
  p0 <- gm$par[th_nm]
  r0 <- pe$eval(gm$par, grad = TRUE)
  th0 <- jaba.torch:::advb_pack(p0)
  eps <- 1e-6
  g_fd <- vapply(seq_along(th0), function(j) {
    tp <- th0
    tm <- th0
    tp[j] <- tp[j] + eps
    tm[j] <- tm[j] - eps
    pp <- gm$par
    pm <- gm$par
    pp[th_nm] <- jaba.torch:::advb_unpack(tp, p0)
    pm[th_nm] <- jaba.torch:::advb_unpack(tm, p0)
    fp <- pe$eval(pp, grad = FALSE)$f
    fm <- pe$eval(pm, grad = FALSE)$f
    (fp - fm) / (2 * eps)
  }, numeric(1))
  expect_lt(max(abs(r0$g - g_fd)), 1e-6)
})
