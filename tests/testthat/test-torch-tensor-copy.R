# 任務 Z1b（研究組 taskZ5/z5_uaf4.R）：1 × d、d × 1 的暫存 R 矩陣經過 tt() 之後，在 GC 壓力下張量的值不變。
# R torch 0.17 的 torch_tensor() 對這種形狀不複製，tt() 改成一律 $clone()
test_that("tt() owns its memory for 1 x d and d x 1 temporary matrices", {
  skip_if_no_torch()
  set.seed(1)
  junk <- function() invisible(lapply(1:50, function(i) runif(1000)))
  bad_count <- function(nr, nc, n = 1500) {
    m <- matrix(rnorm(nr * nc), nr, nc)
    ref <- sum(m)
    v <- vapply(seq_len(n), function(r) {
      p <- tt(m + 0)
      for (i in 1:8) {
        x <- torch::torch_sigmoid(p * 2)$sum()
        junk()
      }
      as.numeric(p$sum())
    }, 0)
    sum(abs(v - ref) > 1e-12)
  }
  expect_equal(bad_count(1, 20), 0)
  expect_equal(bad_count(20, 1), 0)
  expect_equal(bad_count(1, 3), 0)
})
