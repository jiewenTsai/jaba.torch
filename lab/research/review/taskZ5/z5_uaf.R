# minimal: does torch_tensor(<R matrix>) keep valid data after the R object is gone?
library(torch)
set.seed(1)
phi0 <- c(rnorm(10), rnorm(10))
k <- 20L
dt <- torch_float64()
f <- function(P) {
  junk <- lapply(1:50, function(i) runif(1000))   # allocate to trigger R GC
  as.numeric(P[, 11:20]$sum())
}
cases <- list(
  mat_rg = function() torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE),
  mat = function() torch_tensor(matrix(phi0, 1, k), dtype = dt),
  vec_view = function() torch_tensor(phi0, dtype = dt)$view(c(1, k)),
  mat_f32 = function() torch_tensor(matrix(phi0, 1, k), dtype = torch_float32()),
  mat_U = function() torch_tensor(matrix(phi0, 5, k, byrow = TRUE), dtype = dt)[1:1, ]
)
ref <- sum(phi0[11:20])
for (nm in names(cases)) {
  v <- vapply(1:2000, function(r) f(cases[[nm]]()), 0)
  cat(sprintf("%-9s bad %4d / 2000 (max err %.3g)\n", nm, sum(abs(v - ref) > 1e-5), max(abs(v - ref))))
}
cat("torch", as.character(packageVersion("torch")), "\n")
