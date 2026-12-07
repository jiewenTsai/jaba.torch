library(torch)
a <- torch_tensor(c(1.3, 3.0), dtype = torch_float64(), requires_grad = TRUE)
x <- torch_tensor(c(0.7, 2.5), dtype = torch_float64(), requires_grad = TRUE)
for (f in c("torch_special_gammainc", "torch_igamma", "torch_special_gammaincc")) {
  if (!exists(f)) { cat(f, "missing\n"); next }
  r <- tryCatch({ p <- do.call(f, list(a, x)); paste("d/dx", paste(signif(as.numeric(autograd_grad(p$sum(), x, retain_graph = TRUE)[[1]]), 6), collapse = " "), "| d/da", tryCatch(paste(as.numeric(autograd_grad(p$sum(), a)[[1]]), collapse = " "), error = function(e) substr(conditionMessage(e), 1, 90))) }, error = function(e) substr(conditionMessage(e), 1, 90))
  cat(f, ":", r, "\n")
}
