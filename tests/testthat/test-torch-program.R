test_that("M0 torch_program + torch_outer_obj matches RTMB on linear regression with pc_sd", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(101)
  n <- 80L
  x <- rnorm(n)
  y <- 1.2 - 0.8 * x + rnorm(n, 0, 0.6)
  dat <- list(y = y, x = x)

  dsl <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    sigma ~ pc_sd(1, 0.01)
    y ~ normal(b0 + b1 * x, sigma)
  })

  for (bayes in c(FALSE, TRUE)) {
    # P4b：RTMB 的值凍結在 fixtures/rtmb_ref.rds（helper-rtmb-ref.R）
    delayedAssign("m_rtmb", jaba_rtmb_build(dsl, data = dat, bayes = bayes))
    prog <- jaba_torch_program(dsl, data = dat, bayes = bayes)
    obj <- torch_outer_obj(prog)

    ref <- rtmb_eval_ref(paste0("program_lm_b", bayes), m_rtmb, at = function(p0) list(p0 + c(0.15, -0.2, 0.1)), he = TRUE)
    expect_equal(length(obj$par), length(ref$par))
    p1 <- ref$pts[[1]]

    expect_lt(abs(obj$fn(p1) - ref$fn[[1]]), 1e-10)
    expect_lt(max(abs(obj$gr(p1) - ref$gr[[1]])), 1e-10)
    expect_lt(max(abs(obj$he(p1) - ref$he[[1]])), 1e-7)

    if (!bayes) {
      opt <- nlminb(obj$par, obj$fn, obj$gr, obj$he, lower = -15, upper = 15)
      ml_par <- rtmb_ref("program_lm_ml_par", jaba_ml(m_rtmb)$par)
      expect_lt(max(abs(opt$par - ml_par)), 1e-6)
    }
  }
})

test_that("M0 torch_outer_obj matches RTMB and stats::glm on logistic regression", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(202)
  n <- 120L
  x <- rnorm(n)
  y <- rbinom(n, 1L, plogis(-0.4 + 1.1 * x))
  dat <- list(y = y, x = x)

  dsl <- jaba_model({
    b0 ~ normal(0, 5)
    b1 ~ normal(0, 5)
    y ~ bernoulli(logit = b0 + b1 * x)
  })

  delayedAssign("m_rtmb", jaba_rtmb_build(dsl, data = dat))
  prog <- jaba_torch_program(dsl, data = dat)
  obj <- torch_outer_obj(prog)

  ref <- rtmb_eval_ref("program_logit", m_rtmb, at = function(p0) list(p0 + c(0.2, -0.15)), he = TRUE)
  p1 <- ref$pts[[1]]
  expect_lt(abs(obj$fn(p1) - ref$fn[[1]]), 1e-10)
  expect_lt(max(abs(obj$gr(p1) - ref$gr[[1]])), 1e-10)
  expect_lt(max(abs(obj$he(p1) - ref$he[[1]])), 1e-7)

  opt <- nlminb(obj$par, obj$fn, obj$gr, obj$he, lower = -15, upper = 15)
  fit_glm <- stats::glm(y ~ x, family = stats::binomial())
  expect_lt(max(abs(opt$par - unname(coef(fit_glm)))), 1e-6)
})

test_that("M0 torch_program matches RTMB on simplex (dirichlet), beta, and pc_sd with bayes = TRUE", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(303)
  cls <- sample(1:3, 60, replace = TRUE, prob = c(0.2, 0.5, 0.3))
  y_b <- rbinom(30, 1L, 0.7)
  y_n <- rnorm(40, 0, 0.5)
  dat <- list(cls = cls, y_b = y_b, y_n = y_n, alpha_p = c(2, 2, 2))

  dsl <- jaba_model({
    p ~ dirichlet(alpha_p)
    q ~ beta(2, 3)
    s ~ pc_sd(1, 0.01)
    cls ~ categorical(p)
    y_b ~ bernoulli(p = q)
    y_n ~ normal(0, s)
  })

  inits <- list(p = c(0.3, 0.4, 0.3), q = 0.5, s = 0.8)
  delayedAssign("m_rtmb", jaba_rtmb_build(dsl, data = dat, inits = inits, bayes = TRUE))
  prog <- jaba_torch_program(dsl, data = dat, inits = inits, bayes = TRUE)
  obj <- torch_outer_obj(prog)

  ref <- rtmb_eval_ref("program_simplex", m_rtmb, at = function(p0) list(p0 + c(0.1, -0.1, 0.15, -0.05)))
  p1 <- ref$pts[[1]]
  expect_lt(abs(obj$fn(p1) - ref$fn[[1]]), 1e-10)
  expect_lt(max(abs(obj$gr(p1) - ref$gr[[1]])), 1e-10)
})

test_that("M0 torch_program handles fix() map masking and he_mode options", {
  skip_if_no_torch()
  skip_if_not_installed("numDeriv")
  torch::torch_set_num_threads(1L)
  set.seed(404)
  n <- 50L
  X <- matrix(rnorm(n * 3L), n, 3L)
  y <- as.numeric(X %*% c(1, -0.5, 0.7) + rnorm(n, 0, 0.4))
  dat <- list(y = y, x1 = X[, 1L], x2 = X[, 2L], x3 = X[, 3L])

  dsl <- jaba_model({
    beta ~ normal(0, 5, dim = 3) |> fix(c(1, NA, NA))
    s ~ half_normal(2)
    mu <- beta[1] * x1 + beta[2] * x2 + beta[3] * x3
    y ~ normal(mu, s)
  })

  delayedAssign("m_rtmb", jaba_rtmb_build(dsl, data = dat))
  prog <- jaba_torch_program(dsl, data = dat)
  obj_none <- torch_outer_obj(prog, he_mode = "none")
  obj_ex <- torch_outer_obj(prog, he_mode = "exact")

  ref <- rtmb_eval_ref("program_fix", m_rtmb, at = function(p0) list(p0 + c(-0.1, 0.2, 0.05)))
  expect_null(obj_none$he)
  expect_identical(length(obj_ex$par), length(ref$par))
  p1 <- ref$pts[[1]]
  expect_equal(obj_ex$env$parList(p1)$beta[1L], 1)
  expect_lt(abs(obj_ex$fn(p1) - ref$fn[[1]]), 1e-10)
  expect_lt(max(abs(obj_ex$gr(p1) - ref$gr[[1]])), 1e-10)
  expect_lt(max(abs(obj_ex$he(p1) - numDeriv::jacobian(obj_ex$gr, p1))), 1e-7)
})
