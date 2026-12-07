# 任務 Z1b：對照組。test-torch-tensor-copy.R 的同一個檢查，用不複製的舊 tt()，確認測試抓得到這個 bug
library(torch)
tt_old <- function(x) torch_tensor(x, dtype = torch_float64())
set.seed(1)
junk <- function() invisible(lapply(1:50, function(i) runif(1000)))
bad_count <- function(nr, nc, f, n = 1500) {
  m <- matrix(rnorm(nr * nc), nr, nc)
  ref <- sum(m)
  v <- vapply(seq_len(n), function(r) {
    p <- f(m + 0)
    for (i in 1:8) {
      x <- torch_sigmoid(p * 2)$sum()
      junk()
    }
    as.numeric(p$sum())
  }, 0)
  sum(abs(v - ref) > 1e-12)
}
for (s in list(c(1, 20), c(20, 1), c(1, 3))) {
  cat(sprintf("%dx%d old tt bad %d / 1500, clone bad %d / 1500\n", s[1], s[2], bad_count(s[1], s[2], tt_old),
    bad_count(s[1], s[2], \(x) tt_old(x)$clone())))
}
