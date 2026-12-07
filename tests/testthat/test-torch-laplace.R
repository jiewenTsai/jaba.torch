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
  expect_error(suppressMessages(jaba_elgm(m, control = list(laplace_engine = "torch"))), "jaba_ml\\(\\) only")
  expect_error(suppressMessages(jaba_elgm(ft$model)), "jaba_ml\\(\\) only")
  expect_error(jaba_casewise(ft), "per-unit scores")
  expect_error(simulate(ft), "not available")
})
