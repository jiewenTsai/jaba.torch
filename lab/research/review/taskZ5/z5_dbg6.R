`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
newt <- function(i, nograd = TRUE) {
  Yi <- Yt[i, , drop = FALSE]
  ad <- torch_tensor(matrix(exp(phi0[1:J]), 1), dtype = dt); bd <- torch_tensor(matrix(phi0[(J + 1):(2 * J)], 1), dtype = dt)
  t <- torch_zeros(1, dtype = dt); its <- NA
  body <- function() {
    for (it in 1:50) {
      eta <- ad * (t$unsqueeze(2) - bd); p <- torch_sigmoid(eta)
      g <- (ad * (Yi - p))$sum(2) - t; H <- (ad^2 * p * (1 - p))$sum(2) + 1
      t <<- t + g / H; its <<- it
      if (as.numeric(g$abs()$max()) < 1e-13) break
    }
  }
  if (nograd) with_no_grad(body()) else body()
  c(as.numeric(t), its)
}
for (ng in c(TRUE, FALSE)) {
  R <- t(sapply(1:300, function(r) newt(6, ng)))
  cat("nograd", ng, ": distinct t", length(unique(round(R[, 1], 10))), " range", range(R[, 1]), " iters", range(R[, 2]), "\n")
}
