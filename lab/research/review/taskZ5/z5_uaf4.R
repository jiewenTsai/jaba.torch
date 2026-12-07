library(torch)
set.seed(1)
junk <- function() invisible(lapply(1:50, function(i) runif(1000)))
chk <- function(nr, nc, f32 = FALSE, n = 1500) {
  M <- matrix(rnorm(nr * nc), nr, nc); ref <- sum(M[, 2:nc])
  dt <- if (f32) torch_float32() else torch_float64()
  v <- vapply(1:n, function(r) {
    P <- torch_tensor(M + 0, dtype = dt)          # M + 0 is a temporary R matrix
    bb <- P[, 2:nc]
    for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }
    as.numeric(bb$sum())
  }, 0)
  sum(abs(v - ref) > 1e-4)
}
for (s in list(c(1, 20), c(3, 20), c(50, 4), c(200, 3), c(5, 5))) cat(sprintf("%dx%d f64 bad %d / 1500 | f32 bad %d\n", s[1], s[2], chk(s[1], s[2]), chk(s[1], s[2], TRUE)))
chk2 <- function(nr, nc, n = 1500) {
  M <- matrix(rnorm(nr * nc), nr, nc); ref <- sum(M)
  v <- vapply(1:n, function(r) {
    P <- torch_tensor(M + 0, dtype = torch_float64())
    for (i in 1:8) { x <- torch_sigmoid(P * 2)$sum(); junk() }
    as.numeric(P$sum())
  }, 0)
  sum(abs(v - ref) > 1e-4)
}
for (s in list(c(1, 20), c(20, 1), c(1, 1), c(1, 3))) cat(sprintf("whole %dx%d f64 bad %d / 1500\n", s[1], s[2], chk2(s[1], s[2])))
v <- vapply(1:1500, function(r) { P <- torch_tensor(rnorm(20) * 0 + 1, dtype = torch_float64()); for (i in 1:8) { x <- torch_sigmoid(P)$sum(); junk() }; as.numeric(P$sum()) }, 0)
cat("plain vector f64 bad", sum(abs(v - 20) > 1e-9), "/ 1500\n")
