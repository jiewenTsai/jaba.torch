# Layer 2 (lumos) zero-coupling isolation test:
# Verifies that the installed `lumos` package operates independently
# with ZERO dependency on `jaba.torch` internals.

test_that("Layer 2 (lumos) operates independently of jaba.torch", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  expect_true(requireNamespace("lumos", quietly = TRUE))
  expect_false("jaba.torch" %in% unlist(utils::packageDescription("lumos", fields = c("Depends", "Imports"))))

  caps <- lumos::torch_internal_check(test_inherit = FALSE)
  expect_true(is.list(caps) && isTRUE(caps$ok))
  expect_true(lumos::td_as_f64(c(1, 2))$dtype == torch::torch_float64())
  expect_true(lumos::td_scalar(0.5)$dtype == torch::torch_float64())

  x <- lumos::td_as_f64(c(0.2, -0.4))$requires_grad_(TRUE)
  ll_norm <- lumos::td_norm_core(x, lumos::td_scalar(0), lumos::td_scalar(1))
  expect_true(ll_norm$dtype == torch::torch_float64())
  g_norm <- torch::autograd_grad(ll_norm$sum(), list(x))[[1L]]
  expect_true(all(is.finite(torch::as_array(g_norm))))

  # 0.6.4 起 lumos 只留基本運算：bijector、求積與單位邊際引擎（封存的 Laplace 常態／事後分布類別不再測）
  th <- lumos::td_as_f64(c(-1, 0, 2))
  b <- lumos::lumos_bijector_bounds(th, -1, 3)
  expect_true(all(torch::as_array(b$x) > -1 & torch::as_array(b$x) < 3))
  expect_true(is.finite(as.numeric(b$jac$item())))
  q <- lumos::lumos_ghq_nd(2L, 5L)
  expect_equal(sum(q$weights), 1, tolerance = 1e-10)
  expect_equal(sum(q$weights * q$nodes[, 1L]^2), 1, tolerance = 1e-10)
})
