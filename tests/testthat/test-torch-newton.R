# L2：內層 Newton。阻尼的退路（TD09，同 jaba 58f9b7d 之後的 newton_step()）與浮點極限停止不寫 memo（TE06）
newton_env <- function() {
  m <- jaba(tppcm_model(), tppcm_data(100, 5))
  dispatch_obj(m, "torch", torch = list(chunks = 2))
}

test_that("damping: per-element scale, common-scale fallback, plain Newton", {
  skip_if_no_torch()
  o <- newton_env()
  nd <- environment(o$fn)$newton_dir
  environment(nd) <- list2env(list(k = 2L), parent = environment(nd))
  # H1 不正定，對角一大一小、非對角大：逐元素 12 次到不了 τ ≥ 1e3，共同尺度 τ = 1 就正定
  h1 <- matrix(c(1e6, 1e6, 1e6, 1), 2)
  g1 <- c(1, 1)
  withr::with_options(list(jaba.torch_ridge = "diag_only"), expect_null(nd(h1, g1)))
  r <- nd(h1, g1)
  expect_identical(r$scale, "max")
  expect_gt(sum(r$step * g1), 0)
  r_m <- withr::with_options(list(jaba.torch_ridge = "max"), nd(h1, g1))
  expect_equal(r_m$step, r$step)
  expect_equal(r_m$tau, r$tau)
  # SD 在下界的型態（H_11 ≈ 1e16、不正定）：逐元素一次就成功
  r2 <- nd(matrix(c(1e16, 0.5, 0.5, -2), 2), c(10, 1))
  expect_identical(r2$scale, "diag")
  r3 <- nd(diag(c(2, 3)), c(1, 1))
  expect_equal(r3$tau, 0)
  expect_equal(r3$step, c(0.5, 1 / 3))
})

test_that("a floating-point stop is a solution but not the next warm start", {
  skip_if_no_torch()
  o <- newton_env()
  ev <- environment(o$fn)
  p <- o$par
  psi_before <- ev$memo$psi
  n_stop <- o$torch_stats$n_stall_stop
  # inner_tol = 0：|g| 永遠到不了，只能在浮點極限停止
  withr::local_options(jaba.torch_inner_tol = 0)
  f <- o$fn(p + 0.01)
  expect_true(is.finite(f))
  expect_gt(o$torch_stats$n_stall_stop, n_stop)
  expect_identical(ev$memo$psi, psi_before)
  withr::local_options(jaba.torch_memo_floor = TRUE)
  o$fn(p + 0.02)
  expect_false(identical(ev$memo$psi, psi_before))
})
