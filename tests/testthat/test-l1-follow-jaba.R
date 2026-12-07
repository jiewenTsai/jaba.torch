# 跟進 jaba 的修正（TD-Q）。jaba 的原版在 test-l1-engine-tmb.R、test-l1-ir.R、test-l4-cut.R；分叉版沒有那些檔案，搬到這裡

# jaba a54007f
test_that("tape_left_open() sees RTMB's tape context only while a tape is recorded", {
  expect_false(tape_left_open())
  seen <- NA
  tp <- RTMB::MakeTape(function(x) {
    seen <<- tape_left_open()
    sum(x^2)
  }, c(1, 2))
  expect_true(seen)
  expect_false(tape_left_open())
  expect_silent(stop_if_tape_open("jaba_ml"))
})

test_that("the DataEval readers of louis cannot reach the tapes", {
  le <- new.env(parent = emptyenv())
  le$x <- 1:3
  getter <- le_getter(le, "x")
  expect_identical(getter(0), 1:3)
  expect_setequal(ls(environment(getter)), c("le", "nm"))
  expect_identical(parent.env(environment(getter)), topenv(environment(louis_obj)))
  expect_identical(parent.env(le), emptyenv())
})

