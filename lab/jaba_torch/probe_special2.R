# 第二輪：R torch 沒有匯出的特殊函數，從張量方法或內部函數叫，看能不能微分
library(torch)
dt <- torch_float64()
leaf <- function(v) torch_tensor(v, dtype = dt, requires_grad = TRUE)
show <- function(label, expr_f) {
  r <- tryCatch(expr_f(), error = function(e) paste("ERROR:", gsub("\n.*", "", conditionMessage(e))))
  cat(sprintf("%-40s %s\n", label, if (is.character(r)) r else paste(format(r, digits = 6), collapse = " ")))
}
grad_of <- function(y, xs) {
  gs <- autograd_grad(torch_sum(y), xs, allow_unused = TRUE)
  vapply(gs, \(g) if (is_undefined_tensor(g)) NA_real_ else as.numeric(g), numeric(1))
}
# igamma = P(a, x)：對 x 的導數
show("a$igamma(x): d/dx only", function() {
  a <- torch_tensor(2, dtype = dt)
  x <- leaf(1.5)
  grad_of(a$igamma(x), list(x))
})
show("a$igamma(x): d/da", function() {
  a <- leaf(2)
  x <- torch_tensor(1.5, dtype = dt)
  grad_of(a$igamma(x), list(a))
})
ns <- asNamespace("torch")
call_internal <- function(name, ...) get(name, envir = ns)(...)
show("special_log_ndtr (internal) d1", function() {
  x <- leaf(-3)
  y <- call_internal("torch_special_log_ndtr", x)
  grad_of(y, list(x))
})
show("special_i0e (internal) d1", function() {
  x <- leaf(1.2)
  grad_of(call_internal("torch_special_i0e", x), list(x))
})
show("exported R names with special_", function() length(grep("^torch_special_", ls(ns), value = TRUE)))
cat(head(grep("^torch_special_", ls(ns), value = TRUE), 60), sep = "\n")
show("erf-based log Phi(-30) (naive)", function() {
  x <- leaf(-30)
  y <- torch_log(0.5 * torch_erfc(-x / sqrt(2)))
  c(as.numeric(y), grad_of(y, list(x)))
})
