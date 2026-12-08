# Layer 1 (jaba.ir) dual-backend contract tests: ir_validate(), ir_to_rtmb(), ir_to_torch()

test_that("Layer 1 contract: ir_validate, ir_to_rtmb, and ir_to_torch work on pure-Laplace and log-transform models", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(707L)
  n <- 20L
  J <- 3L
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th <- rnorm(n)
  y <- 0.8 * th[g$person] + rnorm(nrow(g), 0, 0.5)

  m <- jaba_model({
    mu ~ normal(0, 5)
    tau ~ half_normal(2)
    sigma ~ half_normal(2)
    theta ~ laplace(normal(mu, tau, dim = n))
    y ~ normal(theta[person], sigma)
  })
  built <- jaba(m, list(y = y, person = g$person, n = n), bayes = TRUE)

  expect_true(ir_validate(built$ir))

  rt <- ir_to_rtmb(built)
  expect_identical(rt$backend, "rtmb")
  expect_true(is.function(rt$obj$fn))
  expect_true(is.list(rt$ir$layer$transform))

  tc <- ir_to_torch(built)
  expect_identical(tc$backend, "torch")
  expect_true(isTRUE(tc$ir_spec$bayes))
  expect_identical(length(tc$ir_spec$phi_idx), 3L)
  expect_true(is.function(tc$lower$linear))
  expect_true(is.function(tc$lower$scale))
  expect_true(is.function(tc$lower$x))
})

test_that("Layer 1 contract: ir_to_torch rejects unsupported transforms cleanly", {
  skip_if_no_torch()
  fake_model <- list(
    ir = list(
      values = list(),
      layer = list(transform = list(w = list(kind = "simplex"), S = list(kind = "pd")))
    ),
    layers = list(random = "u", sr = character(), marginalize = character())
  )
  expect_true(ir_validate(fake_model$ir))
  expect_error(ir_to_torch(fake_model), "simplex")
})
