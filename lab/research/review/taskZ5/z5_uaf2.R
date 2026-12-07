library(torch)
set.seed(1)
phi0 <- c(rnorm(10), rnorm(10)); k <- 20L; dt <- torch_float64(); ref <- sum(phi0[11:20])
junk <- function() invisible(lapply(1:50, function(i) runif(1000)))
v1 <- function(P) { bb <- P[, 11:20]; junk(); as.numeric(bb$sum()) }
v2 <- function(P) { aa <- torch_exp(P[, 1:10]); bb <- P[, 11:20]; junk(); as.numeric(bb$sum()) }
v3 <- function(P) { bb <- P[, 11:20]; for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }; as.numeric(bb$sum()) }
v4 <- function(P) { bb <- P[, 11:20]$detach(); for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }; as.numeric(bb$sum()) }
v5 <- function(P) { bb <- P[, 11:20]$clone(); for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }; as.numeric(bb$sum()) }
for (nm in paste0("v", 1:5)) {
  f <- get(nm)
  v <- vapply(1:1500, function(r) f(torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE)), 0)
  cat(nm, "bad", sum(abs(v - ref) > 1e-9), "/ 1500\n")
}
