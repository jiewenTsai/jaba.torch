# D1（lab/jaba_torch/eng_D1.md）：純 Laplace 的模式走 torch 的區塊批次 Laplace（R/torch_laplace.R）。
# L2：固定 φ 的 fn、gr 對 TMB；L4：jaba_ml() 的入口、cut、報錯、從 fit$model 重估
test_that("fixed phi: fn and gr of the block Laplace match TMB (normal and logit SEM)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  for (binary in c(FALSE, TRUE)) {
    m <- jaba(sem_model(binary), sem_data(60, binary))
    o <- torch_laplace_obj(m, n_chunk = 3)
    expect_s3_class(o, "jaba_torch_laplace")
    for (p in list(m$obj$par, 1.01 * m$obj$par + 0.01)) {
      expect_lt(abs(o$fn(p) - m$obj$fn(p)) / abs(m$obj$fn(p)), 1e-12)
      expect_lt(max(abs(as.vector(o$gr(p)) - as.vector(m$obj$gr(p)))), 1e-7)
    }
  }
})

test_that("jaba_ml with laplace_engine = \"torch\" on a pure Laplace SEM matches TMB at the same mode", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- sem_data(80)
  ft <- jaba_ml(jaba(sem_model(), dat), control = list(laplace_engine = "torch", torch = list(chunks = 2)))
  fr <- jaba_ml(jaba(sem_model(), dat), control = list(laplace_engine = "tmb"))
  expect_identical(ft$laplace_engine, "torch")
  expect_identical(fr$laplace_engine, "tmb")
  expect_true(is_torch_laplace(ft$model$obj))
  expect_false(is.null(ft$model$tmb_obj))
  expect_lt(abs(ft$nll - fr$nll) / abs(fr$nll), 1e-9)
  # 同一個眾數：torch 物件在 TMB 的估計值
  expect_lt(abs(ft$model$obj$fn(fr$par) - fr$nll) / abs(fr$nll), 1e-12)
  se_t <- sqrt(diag(vcov(ft)))
  se_r <- sqrt(diag(vcov(fr)))
  expect_lt(max(abs(se_t / se_r - 1)), 1e-4)
  expect_output(print(ft), "block-diagonal Laplace")
})

test_that("refitting fit$model of a pure-Laplace torch fit with \"tmb\" builds no torch object", {
  skip_if_no_torch()
  withr::local_options(jaba.torch_trace = TRUE)
  dat <- sem_data(50)
  ft <- jaba_ml(jaba(sem_model(), dat), control = list(laplace_engine = "torch"))
  n0 <- length(torch_state$stats)
  fa <- jaba_ml(ft$model, control = list(laplace_engine = "tmb"))
  fb <- jaba_ml(jaba(sem_model(), dat), control = list(laplace_engine = "tmb"))
  expect_identical(length(torch_state$stats), n0)
  expect_identical(fa$laplace_engine, "tmb")
  expect_false(is_torch_laplace(fa$model$obj))
  expect_identical(fa$par, fb$par)
  expect_identical(fa$nll, fb$nll)
  # 沒給 control：沿用模式上記的 torch
  expect_identical(jaba_ml(ft$model)$laplace_engine, "torch")
})

test_that("\"torch\" on pure Laplace models stops with a reason where it is not available", {
  skip_if_no_torch()
  dat <- sem_data(40)
  m <- jaba(sem_model(), dat)
  ft <- jaba_ml(m, control = list(laplace_engine = "torch"))
  expect_error(jaba_ml(m, weights = rep(1, 40), control = list(laplace_engine = "torch")), "weights")
  expect_error(suppressMessages(jaba_mcmc(m, control = list(laplace_engine = "torch"))), "jaba_ml\\(\\) and jaba_elgm\\(\\) only")
  expect_error(suppressMessages(jaba_mcmc(ft$model)), "jaba_ml\\(\\) and jaba_elgm\\(\\) only")
  expect_error(jaba_casewise(ft), "per-unit scores")
  expect_error(simulate(ft), "not available")
})

# 任務 Y：binomial(logit =)、矩陣常數的 cbind 索引（inprod(Q[item, ], eta)）、沒有 torch 版的分配
test_that("binomial logit and a Q-matrix inprod match TMB; a distribution without a torch version stops", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  n_g <- 30
  x <- rnorm(n_g)
  size <- rep(c(5, 8, 12), 10)
  r <- rbinom(n_g, size, plogis(-0.3 + 0.5 * x + rnorm(n_g, 0, 0.6)))
  m_bin <- jaba(jaba_model({
    a0 ~ normal(0, 10)
    a1 ~ normal(0, 10)
    sigma ~ half_normal(1)
    b ~ laplace(normal(0, sigma, dim = n_g))
    r ~ binomial(size, logit = a0 + a1 * x + b)
  }), list(r = r, size = size, x = x, n_g = n_g))
  n <- 40
  n_item <- 6
  Q <- matrix(c(1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1), n_item, 2, byrow = TRUE)
  person <- rep(seq_len(n), times = n_item)
  item <- rep(seq_len(n_item), each = n)
  y <- rbinom(n * n_item, 1, plogis(rnorm(n)[person] + Q[item, ] %*% c(-0.5, 0.8)))
  m_q <- jaba(jaba_model({
    eta ~ normal(0, 5, dim = 2)
    sigma ~ half_normal(2)
    theta ~ laplace(normal(0, sigma, dim = n))
    y ~ bernoulli(logit = theta[person] + inprod(Q[item, ], eta))
  }), list(y = as.vector(y), person = person, item = item, Q = Q, n = n))
  for (m in list(m_bin, m_q)) {
    o <- torch_laplace_obj(m, n_chunk = 2)
    for (p in list(m$obj$par, 1.01 * m$obj$par + 0.01)) {
      expect_lt(abs(o$fn(p) - m$obj$fn(p)) / abs(m$obj$fn(p)), 1e-12)
      expect_lt(max(abs(as.vector(o$gr(p)) - as.vector(m$obj$gr(p)))), 1e-6)
    }
  }
  m_probit <- jaba(jaba_model({
    a0 ~ normal(0, 10)
    sigma ~ half_normal(1)
    b ~ laplace(normal(0, sigma, dim = n_g))
    r ~ binomial(size, probit = a0 + b)
  }), list(r = r, size = size, n_g = n_g))
  expect_error(jaba_ml(m_probit, control = list(laplace_engine = "torch")), "has no torch version yet")
})

# 任務 Y：torch 物件在 φ₀ 求值出錯時，engage 照實報出原因（不是「起點是 NaN」）
test_that("an evaluation error of the torch object at the start is reported as a torch limitation", {
  skip_if_no_torch()
  m <- jaba(sem_model(), sem_data(30))
  testthat::local_mocked_bindings(torch_laplace_obj = function(...) {
    structure(list(fn = function(p) stop("boom inside torch"), gr = function(p) p, par = m$obj$par),
      class = "jaba_torch_laplace")
  })
  expect_error(jaba_ml(m, control = list(laplace_engine = "torch")),
    "cannot evaluate this model at the starting values \\(boom inside torch\\)")
})
