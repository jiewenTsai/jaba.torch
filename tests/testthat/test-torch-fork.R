# L1：fork 安全（TD12 commit 4）。父行程跑過 torch 的反傳之後，mclapply 的子行程再反傳就卡死（父行程 1 個執行緒
# 也一樣，lab/jaba_torch/fork_autograd.log、fork_pkg.log）。所以用過 torch 引擎的行程不 fork：torch_cores() 改成 1 核並警告
test_that("cores fall back to 1 with a warning once the torch engine has been used", {
  used0 <- torch_state$used
  withr::defer(torch_state$used <- used0)
  torch_state$used <- FALSE
  expect_identical(torch_cores(4L, "jaba_elgm"), 4L)
  expect_identical(torch_cores(1L, "jaba_elgm"), 1L)
  torch_state$used <- TRUE
  expect_warning(out <- torch_cores(4L, "jaba_elgm"), "running on 1 core")
  expect_identical(out, 1L)
  expect_silent(torch_cores(1L, "jaba_elgm"))
})

test_that("building a torch object marks the session", {
  skip_if_no_torch()
  used0 <- torch_state$used
  withr::defer(torch_state$used <- used0)
  torch_state$used <- FALSE
  obj <- suppressMessages(as_objective(tppcm_model(), data = tppcm_data(100, 5)))
  invisible(obj$gr(obj$par))
  expect_true(torch_state$used)
})
