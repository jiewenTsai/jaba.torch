# L1：laplace_engine = "torch" 的分派與拒絕（工程組 TD05 第 2、3 條，plan_R_migration §2）
test_that("control$torch is validated", {
  expect_equal(louis_control(list(laplace_engine = "torch"))$engine, "torch")
  expect_equal(louis_control(list(torch = list(chunks = 4, threads = 2)))$torch, list(chunks = 4L, threads = 2L, elgm = FALSE))
  expect_null(louis_control(list())$torch$threads)
  # 任務 Z1：chunks 沒寫時是 NULL（建物件時依記憶體估計自動決定）
  expect_null(louis_control(list())$torch$chunks)
  expect_error(louis_control(list(laplace_engine = "gpu")), "\"torch\"")
  expect_error(louis_control(list(torch = list(chunk = 4))), "unknown element chunk")
  expect_error(louis_control(list(torch = list(chunks = 0))), "chunks must be a positive integer")
  expect_error(louis_control(list(torch = 4)), "named list")
  expect_true("torch" %in% jaba_control_names)
})

test_that("\"torch\" builds the torch object; \"auto\" never does", {
  skip_if_no_torch()
  m <- jaba(tppcm_model(), tppcm_data(100, 5))
  o <- dispatch_obj(m, "torch", torch = list(chunks = 3))
  expect_identical(o$jaba_louis$backend, "torch")
  expect_equal(o$jaba_louis$n_chunk, 3L)
  expect_false(o$caps$laplace_is)
  o_auto <- dispatch_obj(m, "auto")
  expect_false(identical(o_auto$jaba_louis$backend, "torch"))
  # 同一個固定中心，torch 和 jaba 的 louis 函數值相同到捨入
  o_louis <- dispatch_obj(m, "louis")
  p <- m$obj$par
  expect_equal(o$fn(p), as.numeric(o_louis$fn(p)), tolerance = 1e-10)
})

test_that("\"torch\" is an error on block-diagonal (C1) Laplace layers and with louis_shared", {
  skip_if_no_torch()
  m <- jaba(c1_model(), c1_data(50))
  expect_error(dispatch_obj(m, "torch"), "block-diagonal")
  m2 <- jaba(tppcm_model(), tppcm_data(100, 5))
  withr::local_options(jaba.louis_shared = TRUE)
  expect_error(dispatch_obj(m2, "torch"), "louis_shared")
})

# D1（eng_D1.md）：純 Laplace 的模式在 jaba_ml() 走 torch 的區塊批次 Laplace；其他入口照舊報錯，不默默用 TMB
test_that("\"torch\" without a quadrature layer: block Laplace in jaba_ml(), an error elsewhere", {
  set.seed(1)
  dat <- list(y = rnorm(60), g = rep(1:12, 5), n_g = 12)
  m <- jaba(jaba_model({
    mu ~ normal(0, 5)
    sigma ~ half_normal(2)
    tau ~ half_normal(2)
    u ~ normal(0, tau, dim = n_g) |> laplace()
    y ~ normal(mu + u[g], sigma)
  }), dat)
  skip_if_no_torch()
  ft <- jaba_ml(m, control = list(laplace_engine = "torch"))
  fr <- jaba_ml(m, control = list(laplace_engine = "tmb"))
  expect_identical(ft$laplace_engine, "torch")
  expect_lt(abs(ft$nll - fr$nll), 1e-8)
  expect_error(suppressMessages(jaba_mcmc(m, control = list(laplace_engine = "torch"))), "jaba_ml\\(\\) and jaba_elgm\\(\\) only")
})

test_that("laplace_is with a torch layer is an error before any draw", {
  rc <- list(louis = TRUE, k = 30, caps = list(laplace_is = FALSE))
  expect_error(laplace_is_correction(list(recentred = rc), 0, matrix(1), NULL, 20), "not available with")
})

test_that("per-unit scores refuse a torch fit (P-M2)", {
  expect_error(unit_score_hessian(list(laplace_engine = "torch"), 0), "not available with")
})

test_that("\"torch\" leaves models without a Laplace layer alone", {
  set.seed(3)
  dat <- list(y = rnorm(8, 5, 10), s = runif(8, 5, 15), n = 8)
  # 每次用新建的模式：同一個模式物件連續配適兩次，TMB 的狀態會讓 nll 差 1 ulp
  mk <- function() {
    jaba(jaba_model({
      mu ~ normal(0, 10)
      tau ~ half_normal(10)
      th ~ normal(mu, tau, dim = n)
      y ~ normal(th, s)
    }), dat)
  }
  f1 <- jaba_ml(mk())
  f2 <- jaba_ml(mk(), control = list(laplace_engine = "torch"))
  expect_identical(f2$par, f1$par)
  expect_identical(f2$nll, f1$nll)
})

# 任務 Z1（eng_Z1 §2.2）：自動批數。小問題 1 批；預算調小時批數變多；明寫的值照用
test_that("torch chunks default to an estimate from memory, one batch for small problems", {
  skip_if_no_torch()
  m <- jaba(tppcm_model(), tppcm_data(100, 5))
  o <- dispatch_obj(m, "torch")
  expect_equal(o$jaba_louis$n_chunk, 1L)
  withr::local_options(jaba.torch_chunk_bytes = 1e6)
  o_small <- dispatch_obj(m, "torch")
  expect_gt(o_small$jaba_louis$n_chunk, 1L)
  expect_equal(dispatch_obj(m, "torch", torch = list(chunks = 3))$jaba_louis$n_chunk, 3L)
})
