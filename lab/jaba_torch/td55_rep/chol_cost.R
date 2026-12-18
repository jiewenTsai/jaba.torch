library(torch); torch_set_num_threads(2L)
z <- torch_tensor(0.3, dtype = torch_float64(), requires_grad = TRUE)
f <- function() { L21 <- 2 * torch_sigmoid(z) - 1; L22 <- torch_sqrt(1 - L21^2)
  L <- torch_stack(list(torch_stack(list(torch_ones_like(L21)$squeeze(), torch_zeros_like(L21)$squeeze())), torch_stack(list(L21$squeeze(), L22$squeeze()))))
  R <- L$matmul(L$t()); Lc <- linalg_cholesky(R); list(L = L, Lc = Lc) }
o <- f(); cat("max |chol(LL') - L| =", as.numeric((o$Lc - o$L)$abs()$max()), "\n")
n <- 2000; t0 <- proc.time()[3]; for (i in 1:n) { o <- f(); s <- o$Lc$sum(); g <- autograd_grad(s, z) }; t1 <- proc.time()[3]
for (i in 1:n) { o <- f(); s <- o$L$sum(); g <- autograd_grad(s, z) }; t2 <- proc.time()[3]
cat(sprintf("per eval with chol: %.1f us, without: %.1f us, chol overhead %.1f us\n", 1e6*(t1-t0)/n, 1e6*(t2-t1)/n, 1e6*((t1-t0)-(t2-t1))/n))
