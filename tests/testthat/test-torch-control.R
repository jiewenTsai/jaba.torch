# 研究組 TE15 的三個小問題（TD-P）：threads 不改全域設定；laplace_is 在找眾數之前就停；沒有 Laplace 層時照原路走
test_that("control$torch$threads applies inside the torch layer and restores the session's setting", {
  skip_if_no_torch()
  old <- torch::torch_get_num_threads()
  withr::defer(torch::torch_set_num_threads(old))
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
  # threads 沒給：用 session 的設定
  o2 <- dispatch_obj(m, "torch", torch = list(chunks = 2))
  o2$fn(o2$par + 0.01)
  expect_equal(o2$torch_stats$threads_in, 2)
  # fn 出錯時也還原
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
