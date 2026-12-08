# Layer 2 zero-coupling isolation test:
# Verifies that R/torch_internal.R, R/torch_densities.R, and R/torch_post.R
# run in an isolated environment with ZERO jaba symbols (only base/stats/utils/R6/torch).

test_that("Layer 2 (torch_internal + torch_densities + torch_post) has zero coupling to jaba", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  root <- if (file.exists("R/torch_internal.R")) "." else "../.."
  iso_env <- new.env(parent = globalenv())

  sys.source(file.path(root, "R/torch_internal.R"), envir = iso_env)
  sys.source(file.path(root, "R/torch_densities.R"), envir = iso_env)
  sys.source(file.path(root, "R/torch_post.R"), envir = iso_env)

  # 1. torch_internal primitives
  caps <- iso_env$torch_internal_check(test_inherit = FALSE)
  expect_true(is.list(caps) && isTRUE(caps$ok))
  expect_true(iso_env$td_as_f64(c(1, 2))$dtype == torch::torch_float64())
  expect_true(iso_env$td_scalar(0.5)$dtype == torch::torch_float64())

  # 2. torch_densities primitives (float64 + finite autograd)
  x <- iso_env$td_as_f64(c(0.2, -0.4))$requires_grad_(TRUE)
  ll_norm <- iso_env$td_norm_core(x, iso_env$td_scalar(0), iso_env$td_scalar(1))
  expect_true(ll_norm$dtype == torch::torch_float64())
  g_norm <- torch::autograd_grad(ll_norm$sum(), list(x))[[1L]]
  expect_true(all(is.finite(torch::as_array(g_norm))))

  eta <- iso_env$td_as_f64(c(-1.0, 0.5))$requires_grad_(TRUE)
  expect_true(iso_env$td_bern_probit(iso_env$td_as_f64(c(0, 1)), eta)$dtype == torch::torch_float64())
  expect_true(iso_env$td_bern_cloglog(iso_env$td_as_f64(c(0, 1)), eta)$dtype == torch::torch_float64())
  expect_true(iso_env$td_pois_log(iso_env$td_as_f64(c(1, 2)), eta)$dtype == torch::torch_float64())
  expect_true(iso_env$td_norm_trunc(x, iso_env$td_scalar(0), iso_env$td_scalar(1),
    iso_env$td_scalar(-2), iso_env$td_scalar(2))$dtype == torch::torch_float64())
  expect_true(iso_env$td_norm_cens(
    iso_env$td_as_f64(c(0.1, 1.0)),
    iso_env$td_scalar(0), iso_env$td_scalar(1),
    iso_env$td_as_f64(c(-Inf, 1.0)), iso_env$td_as_f64(c(Inf, Inf)),
    iso_env$td_as_long(c(0L, 1L))
  )$dtype == torch::torch_float64())

  # 3. torch_post R6 classes + TMC + signed mixture + S3 wrappers
  nlj <- function(z, phi) {
    (z - phi[1L])^2 * iso_env$td_scalar(0.5) + z^4 * iso_env$td_scalar(0.05)
  }
  phi_t <- iso_env$td_as_f64(0.3)$requires_grad_(TRUE)
  lap <- iso_env$jaba_laplace_normal(phi = phi_t, neg_log_joint = nlj, z_hat = c(0, 0), solve_mode = TRUE, tmc = TRUE)
  expect_true(inherits(lap, "jaba_laplace_normal"))
  rs <- lap$rsample(4L)
  expect_true(rs$dtype == torch::torch_float64())
  g_rs <- torch::autograd_grad(rs$sum(), list(phi_t))[[1L]]
  expect_true(is.finite(as.numeric(g_rs$item())))

  sm <- iso_env$jaba_signed_mixture(weights = c(0.6, 0.6, -0.2), locs = c(-0.5, 0.4, 1.2), scales = c(0.5, 0.6, 0.4))
  expect_lt(max(abs(torch::as_array(sm$cdf(sm$icdf(c(0.1, 0.5, 0.9)))) - c(0.1, 0.5, 0.9))), 1e-10)

  post <- iso_env$jaba_posterior(
    phi_nodes = matrix(c(-0.2, 0.2), ncol = 1L),
    phi_weights = c(0.5, 0.5),
    phi_names = "mu",
    phi_scales = list(c(0.3, 0.3))
  )
  expect_true(inherits(post, "jaba_posterior"))
  expect_length(iso_env$jaba_rpost(post, n = 10L), 10L)
  expect_length(iso_env$jaba_dpost(post, 0.0, log = TRUE), 1L)
  expect_length(iso_env$jaba_ppost(post, 0.0), 1L)
  expect_length(iso_env$jaba_qpost(post, 0.5), 1L)
})
