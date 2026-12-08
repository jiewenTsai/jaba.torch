# Layer 2 (torchkit) zero-coupling isolation test:
# Verifies that the installed `torchkit` package operates independently
# with ZERO dependency on `jaba.torch` internals.

test_that("Layer 2 (torchkit) operates independently of jaba.torch", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  expect_true(requireNamespace("torchkit", quietly = TRUE))
  expect_false("jaba.torch" %in% unlist(utils::packageDescription("torchkit", fields = c("Depends", "Imports"))))

  caps <- torchkit::torch_internal_check(test_inherit = FALSE)
  expect_true(is.list(caps) && isTRUE(caps$ok))
  expect_true(torchkit::td_as_f64(c(1, 2))$dtype == torch::torch_float64())
  expect_true(torchkit::td_scalar(0.5)$dtype == torch::torch_float64())

  x <- torchkit::td_as_f64(c(0.2, -0.4))$requires_grad_(TRUE)
  ll_norm <- torchkit::td_norm_core(x, torchkit::td_scalar(0), torchkit::td_scalar(1))
  expect_true(ll_norm$dtype == torch::torch_float64())
  g_norm <- torch::autograd_grad(ll_norm$sum(), list(x))[[1L]]
  expect_true(all(is.finite(torch::as_array(g_norm))))

  nlj <- function(z, phi) {
    (z - phi[1L])^2 * torchkit::td_scalar(0.5) + z^4 * torchkit::td_scalar(0.05)
  }
  phi_t <- torchkit::td_as_f64(0.3)$requires_grad_(TRUE)
  lap <- torchkit::jaba_laplace_normal(phi = phi_t, neg_log_joint = nlj, z_hat = c(0, 0), solve_mode = TRUE, tmc = TRUE)
  expect_true(inherits(lap, "jaba_laplace_normal"))
  rs <- lap$rsample(4L)
  expect_true(rs$dtype == torch::torch_float64())
  g_rs <- torch::autograd_grad(rs$sum(), list(phi_t))[[1L]]
  expect_true(is.finite(as.numeric(g_rs$item())))

  sm <- torchkit::jaba_signed_mixture(weights = c(0.6, 0.6, -0.2), locs = c(-0.5, 0.4, 1.2), scales = c(0.5, 0.6, 0.4))
  expect_lt(max(abs(torch::as_array(sm$cdf(sm$icdf(c(0.1, 0.5, 0.9)))) - c(0.1, 0.5, 0.9))), 1e-10)

  post <- torchkit::jaba_posterior(
    phi_nodes = matrix(c(-0.2, 0.2), ncol = 1L),
    phi_weights = c(0.5, 0.5),
    phi_names = "mu",
    phi_scales = list(c(0.3, 0.3))
  )
  expect_true(inherits(post, "jaba_posterior"))
  expect_length(torchkit::jaba_rpost(post, n = 10L), 10L)
})
