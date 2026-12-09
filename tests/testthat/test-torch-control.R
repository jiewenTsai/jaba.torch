# 研究組 TE15 的三個小問題（TD-P）：threads 不改全域設定；laplace_is 在找眾數之前就停；沒有 Laplace 層時照原路走
test_that("control$torch$threads applies inside the torch layer and restores the session's setting", {
  skip_if_no_torch()
  old <- torch::torch_get_num_threads()
  withr::defer(torch::torch_set_num_threads(old))
  torch::torch_set_num_threads(2L)
  torch::torch_set_num_threads(1L)
  can_reconfigure <- identical(as.integer(torch::torch_get_num_threads()), 1L)
  if (!can_reconfigure) {
    skip("installed libtorch ParallelNative backend locks intraop threads after first set_num_threads() call")
  }
  torch::torch_set_num_threads(2L)
  m <- jaba(tppcm_model(), tppcm_data(100, 5))
  o <- dispatch_obj(m, "torch", torch = list(chunks = 2, threads = 1))
  expect_equal(torch::torch_get_num_threads(), 2)
  expect_equal(o$torch_stats$threads_in, 1)
  o$fn(o$par + 0.01)
  o$gr(o$par + 0.01)
  o$moment_centre(o$par)
  expect_equal(torch::torch_get_num_threads(), 2)
  expect_equal(o$torch_stats$threads_in, 1)
  o2 <- dispatch_obj(m, "torch", torch = list(chunks = 2))
  o2$fn(o2$par + 0.01)
  expect_equal(o2$torch_stats$threads_in, 2)
  expect_error(suppressWarnings(o$fn("not a number")))
  expect_equal(torch::torch_get_num_threads(), 2)
})

test_that("laplace_is with \"torch\" stops before the mode is searched", {
  expect_error(louis_control(list(laplace_engine = "torch", laplace_is = 400)), "not available with")
  expect_silent(louis_control(list(laplace_engine = "louis", laplace_is = 400)))
  skip_if_no_torch()
  m <- jaba(tppcm_model(), tppcm_data(100, 5), bayes = TRUE)
  t0 <- proc.time()[["elapsed"]]
  expect_error(jaba_elgm(m, control = list(laplace_engine = "torch", laplace_is = 400)), "not available with")
  expect_lt(proc.time()[["elapsed"]] - t0, 2)
})

test_that("\"torch\" on a quadrature-only model gives the same fit, bit for bit", {
  mk <- function() {
    set.seed(5)
    n <- 150
    j <- 5
    th <- rnorm(n)
    b <- seq(-1, 1, length.out = j)
    y <- rbinom(n * j, 1, plogis(rep(th, j) - rep(b, each = n)))
    jaba(jaba_model({
      b ~ normal(0, 5, dim = n_item)
      theta ~ normal(0, 1, dim = n) |> quadrature()
      y ~ bernoulli(logit = theta[person] - b[item])
    }), data = list(y = y, person = rep(seq_len(n), j), item = rep(seq_len(j), each = n), n = n, n_item = j))
  }
  f1 <- jaba_ml(mk())
  f2 <- jaba_ml(mk(), control = list(laplace_engine = "torch"))
  expect_identical(f2$par, f1$par)
  expect_identical(f2$nll, f1$nll)
  expect_null(f2$laplace_engine)
})

# 研究組 TE18 B 點（taskN/weights_torch.R）：weights 與 blavaan 的兩步起點在 ml_one() 裡提早 return，
# torch 的檢查排在後面就跑不到，結果默默用 TMB 算完。檢查移到 ml_one() 最前面
test_that("\"torch\" with weights stops instead of fitting with TMB", {
  skip_if_no_torch()
  dat <- c1_data(150)
  m <- jaba(c1_model(), dat)
  w <- rep(c(0.5, 1.5), length.out = 150)
  expect_error(jaba_ml(m, weights = w, control = list(laplace_engine = "torch")), "does not support `weights`")
  # 單位權重也一樣（weighted_ml() 的路徑）；不指定 torch 時照常配適
  expect_error(jaba_ml(m, weights = rep(1, 150), control = list(laplace_engine = "torch")), "does not support `weights`")
  # 沒有 Laplace 層的模式沒有 torch 可用，weights 照原路走（同 TD-P 第 3 項）
  m0 <- jaba(jaba_model({
    b ~ normal(0, 3, dim = n_item)
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ bernoulli(logit = theta[person] - b[item])
  }), dat)
  f1 <- jaba_ml(m0, weights = w)
  f2 <- jaba_ml(m0, weights = w, control = list(laplace_engine = "torch"))
  expect_identical(f2$par, f1$par)
})

test_that("\"torch\" on a blavaan model stops before the two-stage start", {
  skip_if_not_installed("blavaan")
  skip_if_no_torch()
  model <- "
    visual =~ x1 + x2 + x3
    textual =~ x4 + x5 + x6
    x1 ~~ x4
  "
  m <- jaba_build_code(blavaan2bugs(model, data = lavaan::HolzingerSwineford1939, fun = "bcfa"))
  expect_gt(NROW(m$source$rho_tab), 0)
  t0 <- proc.time()[["elapsed"]]
  expect_error(jaba_ml(m, control = list(laplace_engine = "torch")), "does not support blavaan models")
  expect_lt(proc.time()[["elapsed"]] - t0, 2)
})

# 研究組 TE18 C 點：從 torch 配適的 fit$model 改用 tmb 或 louis 重新估計，不能默默用到 torch。
# fit$model$obj 是 torch 物件；adaptive_ml() 先換回建模時的 Laplace 物件（laplace_obj），再依 control 選引擎
test_that("refitting fit$model of a torch fit with another engine does not use torch", {
  skip_if_no_torch()
  withr::local_options(jaba.torch_trace = TRUE)
  dat <- tppcm_data(80, 5)
  ft <- suppressMessages(jaba_ml(jaba(tppcm_model(), dat), control = list(laplace_engine = "torch", torch = list(chunks = 2))))
  expect_identical(ft$model$obj$jaba_louis$backend, "torch")
  n0 <- length(torch_state$stats)
  for (eng in c("tmb", "louis")) {
    fr <- suppressMessages(jaba_ml(jaba(tppcm_model(), dat), control = list(laplace_engine = eng)))
    fa <- suppressMessages(jaba_ml(ft$model, control = list(laplace_engine = eng)))
    fb <- suppressMessages(jaba_ml(fr$model, control = list(laplace_engine = eng)))
    expect_identical(fa$laplace_engine, eng)
    expect_false(identical(fa$model$obj$jaba_louis$backend, "torch"))
    # 同樣從 fit$model 重估，前一次用 torch 或用同一個引擎：不逐位相同。差的原因是 nlminb 在 decrement
    # 約 1e-5 到 1e-4 就停（研究組 U3 §3.3），暖啟動只決定停在哪一點。所以兩點的距離用 SE 單位量：
    # sqrt(δᵀ H δ) ≤ ν_a + ν_b + 1e-6（兩點各離眾數 ν 個聯合 SE；ν 是補步後的 decrement，TD30 V1），H 取在 fr。
    # 1e-6 是研究組 U3 §3.3 的寫法：補步後兩個 ν 都在 3e-10 左右（浮點的底），每個 ν 用自己那一點的 H，
    # 沒有這一項時實測 8e-10 > 6e-10。nll 門檻用引擎比較的 1e-8（TD22）
    expect_lt(abs(fa$nll - fb$nll), 1e-8)
    h <- fit_outer_hessian(fr)
    d <- fa$par - fb$par
    expect_lte(sqrt(sum(d * (h %*% d))), fa$opt$polish$nu + fb$opt$polish$nu + 1e-6)
  }
  expect_identical(length(torch_state$stats), n0)
  # 沒給 control：沿用模式上記的 torch
  expect_identical(suppressMessages(jaba_ml(ft$model))$laplace_engine, "torch")
})
