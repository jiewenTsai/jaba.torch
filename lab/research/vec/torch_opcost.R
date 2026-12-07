# R torch 即時執行的每次運算開銷：小張量（長度 1、6）與大張量（4000）各 2000 次 a * b + a
library(torch)
torch_set_num_threads(1L)
one <- function(n, k = 2000L, grad = FALSE) {
  a <- torch_randn(n, dtype = torch_float64(), requires_grad = grad)
  b <- torch_randn(n, dtype = torch_float64())
  t0 <- proc.time()[[3]]
  s <- a
  for (i in seq_len(k)) s <- s * b + a
  if (grad) autograd_backward(s$sum())
  (proc.time()[[3]] - t0) / (2 * k) * 1e6
}
res <- c(len1 = one(1), len6 = one(6), len4000 = one(4000), len1_grad = one(1, grad = TRUE),
  len4000_grad = one(4000, grad = TRUE))
print(round(res, 2))
cat("microseconds per op (forward; *_grad includes backward)\n")
