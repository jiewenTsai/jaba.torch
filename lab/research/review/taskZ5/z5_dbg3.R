`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
for (s in list(Yt[6, , drop = FALSE], Yt[6:6, ])) {
  P <- torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE)
  v <- ll_lap(P, s); g <- autograd_grad(v$sum(), P)[[1]]
  cat("shape", s$shape, "val", as.numeric(v), "g1:6", round(as.numeric(g)[1:6], 4), "\n")
}
print(as.numeric(Yt[6, , drop = FALSE])); print(Y[6, ])
