library(torch)
x <- torch_tensor(c(0.7, 2.5), dtype = torch_float64(), requires_grad = TRUE)
a <- torch_tensor(c(1.3, 3.0), dtype = torch_float64(), requires_grad = TRUE)
# gamma log density: lgamma differentiable in shape?
ld <- (a - 1) * torch_log(x) - x - torch_lgamma(a)
g <- autograd_grad(ld$sum(), list(a, x), create_graph = TRUE)
cat("d/da gamma logpdf:", as.numeric(g[[1]]), " analytic:", as.numeric(log(c(0.7, 2.5)) - digamma(c(1.3, 3))), "\n")
h <- autograd_grad(g[[1]]$sum(), a)
cat("d2/da2:", as.numeric(h[[1]]), " analytic:", -trigamma(c(1.3, 3)), "\n")
# beta log density
bl <- (a - 1) * torch_log(torch_tensor(c(0.3, 0.6), dtype = torch_float64())) - torch_lgamma(a) - torch_lgamma(a) + torch_lgamma(2 * a)
cat("beta logpdf grad ok:", as.numeric(autograd_grad(bl$sum(), a)[[1]]), "\n")
# igamma grad w.r.t. shape
r <- tryCatch({
  p <- torch_igamma(a, x)
  autograd_grad(p$sum(), a)
  "no error"
}, error = function(e) substr(conditionMessage(e), 1, 120))
cat("igamma d/da:", r, "\n")
cat("betainc exists:", exists("torch_betainc") || exists("torch_special_betainc"), "\n")
# R-level custom autograd function with double backward
cube <- autograd_function(
  forward = function(ctx, x) { ctx$save_for_backward(x = x); x^3 },
  backward = function(ctx, go) { x <- ctx$saved_variables$x; list(x = go * 3 * x^2) }
)
y <- torch_tensor(c(0.5, 1.5, -2), dtype = torch_float64(), requires_grad = TRUE)
g1 <- autograd_grad(cube(y)$sum(), y, create_graph = TRUE)[[1]]
h1 <- autograd_grad(g1$sum(), y)[[1]]
cat("R autograd_function g:", as.numeric(g1), " h:", as.numeric(h1), "\n")
cat("torch", as.character(packageVersion("torch")), "\n")
