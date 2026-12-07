`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
one <- function(i, f = ll_lap) {
  P <- torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE)
  v <- f(P, Yt[i, , drop = FALSE])
  c(as.numeric(v), as.numeric(autograd_grad(v$sum(), P)[[1]]))
}
ref <- one(6)
R <- t(sapply(1:300, function(r) one(6)))
bad <- which(apply(abs(sweep(R, 2, ref)), 1, max) > 1e-8)
cat("lap row6: bad", length(bad), "of 300; value differs in bad:", if (length(bad)) max(abs(R[bad, 1] - ref[1])) else NA, "\n")
if (length(bad)) print(round(R[bad[1], 2:7] - ref[2:7], 4))
ref <- one(6, ll_gh); R <- t(sapply(1:300, function(r) one(6, ll_gh)))
cat("gh row6: bad", sum(apply(abs(sweep(R, 2, ref)), 1, max) > 1e-8), "of 300\n")
