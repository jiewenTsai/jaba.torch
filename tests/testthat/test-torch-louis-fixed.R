# L2：TPPCM 400 × 10，RTMB 匯出的固定中心下，套件內 torch 引擎的 fn、gr 對 RTMB louis 的參考值
# （研究組 jax/r_ref.csv；工程組 t1_check、TD05 第 4 條）。門檻：fn 相對 ≤ 1e-10；gr 預設容忍度 ≤ 5e-8，
# inner_tol 1e-12 時 ≤ 1e-8
fixed_centre_obj <- function(chunks = 4) {
  fx <- readRDS(test_path("fixtures", "tppcm400.rds"))
  dat <- tppcm_data(400, 10)
  stopifnot(all(fx$data$y == dat$y), all(fx$data$person == dat$person), all(fx$data$item == dat$item))
  m <- jaba(tppcm_model(), dat)
  p0 <- stats::setNames(fx$ref$p[fx$ref$point == "p0"], names(m$obj$par))
  o <- dispatch_obj(m, "torch", p0, torch = list(chunks = chunks))
  o$set_centre(fx$centre$mode, Matrix::Diagonal(x = fx$centre$h))
  list(o = o, fx = fx, p0 = p0)
}

test_that("fixed centre: fn and gr match RTMB louis (TPPCM 400 x 10)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  fc <- fixed_centre_obj()
  for (lab in c("p0", "p1")) {
    p <- if (lab == "p0") fc$p0 else fc$p0 + 0.05
    rr <- fc$fx$ref[fc$fx$ref$point == lab, ]
    f <- fc$o$fn(p)
    expect_lt(abs(f - rr$fn[1]) / abs(rr$fn[1]), 1e-10)
    expect_lt(max(abs(as.vector(fc$o$gr(p)) - rr$gr)), 5e-8)
  }
  withr::local_options(jaba.torch_inner_tol = 1e-12)
  fc2 <- fixed_centre_obj(chunks = 1)
  rr <- fc2$fx$ref[fc2$fx$ref$point == "p1", ]
  expect_lt(max(abs(as.vector(fc2$o$gr(fc2$p0 + 0.05)) - rr$gr)), 1e-8)
})
