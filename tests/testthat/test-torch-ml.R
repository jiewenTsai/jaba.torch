# L4：TPPCM 400 × 10 整個 ML（adaptive_ml() 原封不動，Laplace 層用 torch）對 RTMB 的 ML（ml_small_rtmb3）。
# 門檻（TD05 第 4 條）：|Δnll| < 1e-6，|Δpar| < 1e-3 SE，沒有超過 50 步的內層求解。約 1 分鐘：JABA_TORCH_SLOW=1 才跑
test_that("ML on torch matches RTMB (TPPCM 400 x 10)", {
  skip_if_no_torch()
  skip_if_not(identical(Sys.getenv("JABA_TORCH_SLOW"), "1"), "slow; set JABA_TORCH_SLOW=1")
  torch::torch_set_num_threads(1L)
  fx <- readRDS(test_path("fixtures", "tppcm400.rds"))
  withr::local_options(jaba.torch_trace = TRUE)
  fit <- jaba(tppcm_model(), data = tppcm_data(400, 10), method = "ml",
    control = list(laplace_engine = "torch", torch = list(chunks = 4)))
  expect_identical(fit$laplace_engine, "torch")
  expect_lt(abs(fit$nll - fx$ml$nll), 1e-6)
  expect_lt(max(abs(coef(fit)[names(fx$ml$par)] - fx$ml$par) / fx$ml$se), 1e-3)
  steps <- fit$model$obj$torch_stats$itrace[, "steps"]
  expect_true(all(steps <= 50))
  expect_output(print(fit), "torch \\(dense Laplace")
})
