# 2026-12-08: tensors built from vectors + view, because torch_tensor(1-row R matrix) can alias freed R memory (z5_uaf*.R)
# Z5 item 5: per-person gradient by replicating global parameters [U, k]
library(torch)
torch_set_num_threads(1L)
args <- commandArgs(TRUE)
U <- as.integer(args[1] %||% 500)
mode <- args[2] %||% "all"
`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
set.seed(1)
J <- 10L
a0 <- runif(J, 0.8, 2)
b0 <- rnorm(J)
th <- rnorm(U)
Y <- matrix(rbinom(U * J, 1, plogis(outer(th, b0, "-") * rep(a0, each = U))), U, J)
dt <- torch_float64()
Yt <- torch_tensor(Y, dtype = dt)
gh <- statmod::gauss.quad.prob(21, "normal")
z <- torch_tensor(gh$nodes, dtype = dt)
lw <- torch_tensor(log(gh$weights), dtype = dt)
phi0 <- c(log(a0), b0)
k <- length(phi0)
vm <- function(tag) {
  s <- readLines("/proc/self/status")
  as.numeric(sub("[^0-9]*([0-9]+).*", "\\1", grep(paste0("^", tag), s, value = TRUE))) / 1024
}
# GH marginal loglik per person; P is [U, k] (or [1, k] broadcast)
ll_gh <- function(P, Yt) {
  la <- P[, 1:J]
  bb <- P[, (J + 1):(2 * J)]
  eta <- torch_exp(la)$unsqueeze(2) * (z$view(c(1, -1, 1)) - bb$unsqueeze(2))  # [U,Q,J]
  lp <- (Yt$unsqueeze(2) * eta - nnf_softplus(eta))$sum(3) + lw                 # [U,Q]
  torch_logsumexp(lp, 2)
}
# Laplace marginal loglik per person (1-dim theta), mode via detached Newton,
# then one differentiable Newton step so that d theta_hat / d phi is exact at the mode
ll_lap <- function(P, Yt) {
  la <- P[, 1:J]
  bb <- P[, (J + 1):(2 * J)]
  aa <- torch_exp(la)
  t <- torch_zeros(Yt$size(1), dtype = dt)
  with_no_grad({
    ad <- aa$detach()
    bd <- bb$detach()
    for (it in 1:50) {
      eta <- ad * (t$unsqueeze(2) - bd)
      p <- torch_sigmoid(eta)
      g <- (ad * (Yt - p))$sum(2) - t
      H <- (ad^2 * p * (1 - p))$sum(2) + 1
      t <- t + g / H
      if (as.numeric(g$abs()$max()) < 1e-13) break
    }
  })
  grad_and_hess <- function(t) {
    eta <- aa * (t$unsqueeze(2) - bb)
    p <- torch_sigmoid(eta)
    list(g = (aa * (Yt - p))$sum(2) - t, H = (aa^2 * p * (1 - p))$sum(2) + 1)
  }
  gh1 <- grad_and_hess(t)
  t1 <- t + gh1$g / gh1$H                       # value equals t, derivative = d t_hat / d phi
  eta <- aa * (t1$unsqueeze(2) - bb)
  p <- torch_sigmoid(eta)
  f <- (Yt * eta - nnf_softplus(eta))$sum(2) - 0.5 * t1^2
  H <- (aa^2 * p * (1 - p))$sum(2) + 1
  f - 0.5 * torch_log(H)
}
rep_grad <- function(llf) {
  P <- torch_tensor(rep(phi0, U), dtype = dt)$view(c(U, k))$clone()$requires_grad_(TRUE)
  s <- llf(P, Yt)$sum()
  as.matrix(autograd_grad(s, P)[[1]])
}
loop_grad <- function(llf) {
  out <- matrix(NA_real_, U, k)
  for (i in seq_len(U)) {
    P <- torch_tensor(phi0, dtype = dt)$view(c(1, k))$clone()$requires_grad_(TRUE)
    s <- llf(P, Yt[i, , drop = FALSE])$sum()
    out[i, ] <- as.numeric(autograd_grad(s, P)[[1]])
  }
  out
}
fd_grad <- function(llf, ids) {
  out <- matrix(NA_real_, length(ids), k)
  h <- 1e-5
  for (r in seq_along(ids)) for (j in 1:k) {
    pp <- pm <- phi0
    pp[j] <- pp[j] + h
    pm[j] <- pm[j] - h
    f <- function(v) as.numeric(llf(torch_tensor(v, dtype = dt)$view(c(1, k)), Yt[ids[r], , drop = FALSE]))
    out[r, j] <- (f(pp) - f(pm)) / (2 * h)
  }
  out
}
for (nm in c("gh", "lap")) {
  llf <- get(paste0("ll_", nm))
  gc()
  writeLines("5", "/proc/self/clear_refs")
  r0 <- vm("VmRSS")
  tr <- system.time(Gr <- rep_grad(llf))[["elapsed"]]
  pk <- vm("VmHWM") - r0
  if (mode == "all") {
    tl <- system.time(Gl <- loop_grad(llf))[["elapsed"]]
    dmax <- max(abs(Gr - Gl))
  } else {
    tl <- NA
    dmax <- NA
  }
  ids <- c(1, 2, U)
  dfd <- max(abs(Gr[ids, ] - fd_grad(llf, ids)))
  # total gradient check: column sums equal gradient of total loglik
  Pt <- torch_tensor(phi0, dtype = dt)$view(c(1, k))$clone()$requires_grad_(TRUE)
  Gt <- as.numeric(autograd_grad(llf(Pt$expand(c(U, k)), Yt)$sum(), Pt)[[1]])
  dsum <- max(abs(colSums(Gr) - Gt))
  cat(sprintf("%s U=%d rep %.3fs loop %s s | max|rep-loop| %s | max|rep-fd| %.2e | max|colsum-total| %.2e | peakRSS+ %.1f MB\n",
              nm, U, tr, format(tl), format(dmax, digits = 3), dfd, dsum, pk))
}
