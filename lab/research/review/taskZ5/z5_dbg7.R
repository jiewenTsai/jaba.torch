`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
newt_from_P <- function(P, Yi, nograd = TRUE) {
  aa <- torch_exp(P[, 1:J]); bb <- P[, (J + 1):(2 * J)]
  t <- torch_zeros(Yi$size(1), dtype = dt); its <- 0; gm <- NA
  body <- function() {
    ad <- aa$detach(); bd <- bb$detach()
    for (it in 1:50) {
      eta <- ad * (t$unsqueeze(2) - bd); p <- torch_sigmoid(eta)
      g <- (ad * (Yi - p))$sum(2) - t; H <- (ad^2 * p * (1 - p))$sum(2) + 1
      t <<- t + g / H; its <<- it; gm <<- as.numeric(g$abs()$max())
      if (gm < 1e-13) break
    }
  }
  if (nograd) with_no_grad(body()) else body()
  c(as.numeric(t), its, gm, as.numeric(aa$sum()), as.numeric(bb$sum()), as.numeric(Yi$sum()))
}
for (ng in c(TRUE, FALSE)) {
  R <- do.call(rbind, lapply(1:600, function(r) newt_from_P(torch_tensor(matrix(phi0, 1, k), dtype = dt, requires_grad = TRUE), Yt[6, , drop = FALSE], ng)))
  cat("nograd", ng, "distinct t:", length(unique(round(R[, 1], 9))), " t range", range(R[, 1]), " iters", range(R[, 2]), "\n")
  if (length(unique(round(R[, 1], 9))) > 1) {print(head(R[round(R[, 1], 9) != round(median(R[, 1]), 9), ], 3)); print(apply(R[, 4:6], 2, function(v) length(unique(v))))}
}
