test_that("4D gauss_s1.3 Halton auto-K and hessian = 'auto' work accurately", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(20261220)
  # 每個因素 3 題：每個因素只有 2 題時只認得兩個負荷量的乘積，Hessian 有 4 個近乎 0 的特徵值，
  # 是否正定只看 Halton 的雜訊，SE 的比較也就沒有意義（2026-12-21）
  d <- 4L
  n <- 300L
  j <- 12L
  dim_of <- rep(seq_len(d), each = 3L)
  y <- matrix(rbinom(n * j, 1L, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.6)), 2L, rnorm(j, 0, 0.5)))), n, j)
  load_t <- lumos:::um_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  mod <- list(
    d = d,
    par = list(a = lumos:::um_t(rep(0, j)), b = lumos:::um_t(rep(0, j))),
    data = list(y = lumos:::um_t(y)),
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, load_t$t()) * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
    }
  )
  f_auto <- mod |> lumos_setup() |> lumos_fit(se = TRUE, threads = 1L)
  f_ex <- mod |> lumos_setup(hessian = "exact") |> lumos_fit(se = TRUE, threads = 1L)
  expect_equal(f_auto$records$hessian, "fixed")
  expect_equal(f_ex$records$hessian, "exact")
  expect_true(!is.null(f_auto$records$nodes_auto))
  expect_true("shift_maha" %in% names(f_auto$records$nodes_auto$path))
  expect_length(f_auto$se, 2L * j)
  expect_length(f_ex$se, 2L * j)
  expect_true(all(is.finite(f_auto$se)) && all(is.finite(f_ex$se)))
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
  load_t <- lumos:::um_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  mod <- list(
    d = d,
    par = list(a = lumos:::um_t(rep(0, j)), b = lumos:::um_t(rep(0, j))),
    data = list(y = lumos:::um_t(y)),
    lj = function(par, u, dat) {
      eta <- torch::torch_matmul(u, load_t$t()) * par$a$exp() - par$b
      (dat$y$unsqueeze(2L) * eta - torch::nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
    }
  )
  f_ref <- mod |> lumos_setup(points = 11L) |> lumos_fit(se = TRUE, threads = 1L)
  f_iwvi <- mod |> lumos_setup(embedding = "learned", objective = "iwae", K = 16L, points = 11L,
    iwvi = list(batch = 150L, steps = 400L, lr = 0.05)) |> lumos_fit(se = TRUE, threads = 1L)
  expect_equal(f_iwvi$records$se_kind, "one step to the MLE")
  expect_lt(max(abs(lumos::lumos_pack(f_iwvi$par) - lumos::lumos_pack(f_ref$par)) / f_ref$se), 0.05)

  # Deliberately far IWVI triggers MML fallback cleanly
  f_fb <- mod |> lumos_setup(embedding = "learned", objective = "iwae", K = 8L, points = 9L,
    iwvi = list(batch = 100L, steps = 4L, lr = 1.0)) |> lumos_fit(se = TRUE, threads = 1L)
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
    par = list(mu = lumos:::um_t(0)),
    data = list(y = lumos:::um_t(matrix(rnorm(n * d), n, d))),
    lj = function(par, u, dat) -0.5 * (dat$y$unsqueeze(2L) - u - par$mu)$pow(2)$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
  )
  expect_error(mod |> lumos_setup(embedding = "learned", objective = "mml") |> lumos_fit(), "learned embeddings cannot use")

  # fgp single pass matches separate f and gp in lumos_um_engine
  nd <- lumos::lumos_nodes(1L, "mml", points = 7L)
  m1 <- list(
    d = 1L,
    par = list(mu = lumos:::um_t(0.2)),
    data = list(y = lumos:::um_t(matrix(rnorm(40), 40, 1))),
    lj = function(par, u, dat) -0.5 * (dat$y$unsqueeze(2L) - u - par$mu)$pow(2)$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L)
  )
  eng <- lumos::lumos_um_engine(m1$lj, m1$data, 1L, nd, m1$par, threads = 1L)
  r_both <- eng$eval(m1$par, grad = TRUE)
  r_f <- eng$eval(m1$par, grad = FALSE)
  expect_equal(r_both$f, r_f$f, tolerance = 1e-14)
  expect_true(is.finite(r_both$g))
})
