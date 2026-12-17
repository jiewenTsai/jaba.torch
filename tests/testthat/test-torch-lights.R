# jaba_lights()：四個近似各一個燈（design/lights.md）

mock_fit <- function(...) {
  x <- list(method = "map", convergence = 0L, pd_hess = TRUE, boundary_reason = "", objective = list(env = list(quad_info = list(rule = "product"))),
    quad_check = list(diff_q_fit = 0, tol = 0.1, shift_se = 0.01, q2 = 20L, loglik_ok = TRUE, diff_2q_q = 0))
  structure(utils::modifyList(x, list(...)), class = "jaba_torch_fit")
}
light <- function(f, part, ...) { x <- jaba_lights(f, level = "quick", ...); x$light[x$part == part] }

test_that("the colours follow the shift in SE units", {
  expect_identical(light(mock_fit(), "integrate()"), "green")
  expect_identical(light(mock_fit(quad_check = list(shift_se = 0.2)), "integrate()"), "yellow")
  expect_identical(light(mock_fit(quad_check = list(shift_se = 0.4)), "integrate()"), "red")
  expect_identical(light(mock_fit(quad_check = list(shift_se = 0.2)), "integrate()", tol = c(0.3, 0.5)), "green")
  expect_identical(light(mock_fit(mc_error = list(max_ratio = 0.2)), "integrate()"), "yellow")
  expect_identical(light(mock_fit(quad_check = list(diff_q_fit = 1)), "integrate()"), "red")
})

test_that("convergence, boundaries and the Hessian reach the optimizer light", {
  expect_identical(light(mock_fit(), "optimizer"), "green")
  expect_identical(light(mock_fit(convergence = 1L), "optimizer"), "red")
  expect_identical(light(mock_fit(boundary_reason = "near parameter-space boundary: R"), "optimizer"), "red")
  expect_identical(light(mock_fit(boundary_reason = "unstable integrate() quadrature"), "optimizer"), "green")
  expect_identical(light(mock_fit(pd_hess = NA), "optimizer"), "yellow")
})

test_that("an unreliable check of the normal approximation is yellow, a reliable difference is red", {
  o <- list(pareto_k = 0.9, k_threshold = 0.57, verdict = "inconclusive", z_diff = 2, sd_ratio = 1)
  expect_identical(light(mock_fit(elgm_diag = list(outer_is = o)), "normal approximation"), "yellow")
  o <- utils::modifyList(o, list(verdict = "elgm_off", ess = 1e4, M = 1e4))
  expect_identical(light(mock_fit(elgm_diag = list(outer_is = o)), "normal approximation"), "red")
  # 差 0.2 SD 但雜訊就有這麼大：不能判斷
  o <- utils::modifyList(o, list(z_diff = 0.2, ess = 100, M = 200))
  expect_identical(light(mock_fit(elgm_diag = list(outer_is = o)), "normal approximation"), "grey")
})

test_that("jaba_lights flags the Laplace error of sparse binary data and passes a Gaussian model", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(77)
  g <- rep(1:150, each = 4)
  u <- rnorm(150, 0, 1.5)
  dat <- list(y = rbinom(600, 1, plogis(0.2 + u[g])), g = g)
  f <- suppressWarnings(jaba_fit(jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> laplace()
    y ~ bernoulli(logit = b0 + u[g])
  }), dat))
  expect_output(print(f), "Lights: optimizer green \\| laplace\\(\\) not checked")
  x <- jaba_lights(f)
  expect_identical(x$light[x$part == "laplace()"], "yellow")
  x <- jaba_lights(f, level = "full")
  expect_true(x$light[x$part == "laplace()"] %in% c("yellow", "red"))
  expect_match(x$why[x$part == "normal approximation"], "posterior means differ")
  p <- f$par
  expect_equal(f$objective$fn(p), f$nll, tolerance = 1e-8)

  dat$y <- rnorm(600, u[g])
  f2 <- suppressWarnings(jaba_fit(jaba({
    s ~ half_normal(2)
    e ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> laplace()
    y ~ normal(b0 + u[g], e)
  }), dat))
  expect_identical(jaba_lights(f2, level = "full")$light[2], "green")
})
