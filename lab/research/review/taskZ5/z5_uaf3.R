library(torch)
set.seed(1)
phi0 <- c(rnorm(10), rnorm(10)); k <- 20L; dt <- torch_float64(); ref <- sum(phi0[11:20])
junk <- function() invisible(lapply(1:50, function(i) runif(1000)))
v3 <- function(P) { bb <- P[, 11:20]; for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }; as.numeric(bb$sum()) }
M <- matrix(phi0, 1, k)
mk <- list(
  inline_mat_rg = function() torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE),
  inline_mat = function() torch_tensor(matrix(phi0, 1, k), dtype = dt),
  kept_mat = function() torch_tensor(M, dtype = dt),
  inline_vec_view = function() torch_tensor(phi0, dtype = dt)$view(c(1, k)),
  inline_mat_clone = function() torch_tensor(matrix(phi0, 1, k), dtype = dt)$clone(),
  inline_mat_int_idx = function() torch_tensor(matrix(phi0, 1, k), dtype = dt)
)
for (nm in names(mk)) {
  f <- if (nm == "inline_mat_int_idx") function(P) { bb <- P$narrow(2, 11, 10); for (i in 1:8) { x <- torch_sigmoid(bb * 2)$sum(); junk() }; as.numeric(bb$sum()) } else v3
  v <- vapply(1:1500, function(r) f(mk[[nm]]()), 0)
  cat(sprintf("%-20s bad %3d / 1500\n", nm, sum(abs(v - ref) > 1e-9)))
}
