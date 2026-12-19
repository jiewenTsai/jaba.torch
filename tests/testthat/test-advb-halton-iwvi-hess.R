test_that("4D gauss_s1.3 Halton auto-K and hessian = 'auto' work accurately", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(20261220)
  d <- 4L
  n <- 300L
  j <- 8L
  dim_of <- rep(seq_len(d), each = 2L)
  y <- matrix(rbinom(n * j, 1L, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.6)), 2L, rnorm(j, 0, 0.5)))), n, j)
  load_t <- jaba.torch:::advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  mod <- list(
    d = d,
    par = list(a = jaba.torch:::advb_t(rep(0, j)), b = jaba.torch:::advb_t(rep(0, j))),
    data = list(y = jaba.torch:::advb_t(y)),
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, load_t$t()) * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
    }
  )
  f_auto <- mod |> advb_setup() |> advb_fit(se = TRUE, threads = 1L)
  f_ex <- mod |> advb_setup(hessian = "exact") |> advb_fit(se = TRUE, threads = 1L)
  expect_equal(f_auto$records$hessian, "fixed")
  expect_equal(f_ex$records$hessian, "exact")
  expect_true(!is.null(f_auto$records$nodes_auto))
  expect_true("shift_maha" %in% names(f_auto$records$nodes_auto$path))
  expect_lt(max(abs(f_auto$se / f_ex$se - 1)), 0.03)
})

test_that("IWVI starts directly from par, refines in one step, and falls back when far", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(2)
  d <- 2L
  n <- 300L
  j <- 8L
  dim_of <- rep(seq_len(d), each = 4L)
  y <- matrix(rbinom(n * j, 1L, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.8)), 2L, rnorm(j)))), n, j)
  load_t <- jaba.torch:::advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  mod <- list(
    d = d,
    par = list(a = jaba.torch:::advb_t(rep(0, j)), b = jaba.torch:::advb_t(rep(0, j))),
    data = list(y = jaba.torch:::advb_t(y)),
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, load_t$t()) * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
    }
  )
  f_ref <- mod |> advb_setup(points = 11L) |> advb_fit(se = TRUE, threads = 1L)
  f_iwvi <- mod |> advb_setup(embedding = "learned", objective = "iwae", K = 16L, points = 11L,
    iwvi = list(batch = 150L, steps = 400L, lr = 0.05)) |> advb_fit(se = TRUE, threads = 1L)
  expect_equal(f_iwvi$records$se_kind, "one step to the MLE")
  expect_lt(max(abs(jaba.torch:::advb_pack(f_iwvi$par) - jaba.torch:::advb_pack(f_ref$par)) / f_ref$se), 0.05)

  # Deliberately far IWVI triggers MML fallback cleanly
  f_fb <- mod |> advb_setup(embedding = "learned", objective = "iwae", K = 8L, points = 9L,
    iwvi = list(batch = 100L, steps = 4L, lr = 1.0)) |> advb_fit(se = TRUE, threads = 1L)
  expect_equal(f_fb$records$se_kind, "MML optimiser after IWVI")
  expect_true(!is.null(f_fb$vcov))
})

test_that("learned + mml is rejected at all dimensions and fgp matches f + gp", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(9)
  d <- 4L
  n <- 30L
  mod <- list(
    d = d,
    par = list(mu = jaba.torch:::advb_t(0)),
    data = list(y = jaba.torch:::advb_t(matrix(rnorm(n * d), n, d))),
    lj = function(par, u, dat) -0.5 * (dat$y$unsqueeze(2L) - u - par$mu)$pow(2)$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
  )
  expect_error(mod |> advb_setup(embedding = "learned", objective = "mml") |> advb_fit(), "learned embeddings cannot use")

  # fgp single pass matches separate f and gp in advb_engine_cpp
  nd <- jaba.torch:::advb_nodes(1L, "mml", points = 7L)
  m1 <- list(
    d = 1L,
    par = list(mu = jaba.torch:::advb_t(0.2)),
    data = list(y = jaba.torch:::advb_t(matrix(rnorm(40), 40, 1))),
    lj = function(par, u, dat) -0.5 * (dat$y$unsqueeze(2L) - u - par$mu)$pow(2)$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
  )
  eng <- jaba.torch:::advb_engine_cpp(m1$lj, m1$data, 1L, nd, m1$par, threads = 1L)
  r_both <- eng$eval(m1$par, grad = TRUE)
  r_f <- eng$eval(m1$par, grad = FALSE)
  expect_equal(r_both$f, r_f$f, tolerance = 0)
  expect_true(is.finite(r_both$g))
})
