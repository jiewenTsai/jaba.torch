# The quadrature check: one Newton step from the gradient at more nodes, against really refitting at more nodes.
# README checks this once, 9 -> 13 points, where the shift is 0.005 SE. Here: cases where the shift is not negligible.
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
run <- function(n, amul, seed) {
  j <- 12L; d <- 2L
  set.seed(seed)
  dim_of <- rep(1:2, each = 6)
  a <- runif(j, 0.8, 2) * amul; b <- rnorm(j, 0.3, 0.8)
  th <- matrix(rnorm(n * d), n)
  y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
  load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
  lj <- function(par, u, dat) {
    eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  }
  data <- list(y = advb_t(y))
  par0 <- list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
  fitq <- function(q) {
    e <- advb_engine_cpp(lj, data, d, advb_nodes(d, "mml", points = q), par0, chunk = 500L)
    f <- advb_optim_cpp(e, par0)
    list(e = e, par = f$par, x = advb_pack(f$par), V = solve(as.matrix(e$hess(f$par))))
  }
  ref <- fitq(21L)
  for (q in c(2L, 3L, 5L)) for (ex in c(2L, 4L)) {
    f <- fitq(q)
    g2 <- advb_engine_cpp(lj, data, d, advb_nodes(d, "mml", points = q + ex), par0, chunk = 500L)$eval(f$par)$g
    se <- sqrt(diag(f$V))
    one <- -as.numeric(f$V %*% g2)
    act <- fitq(q + ex)$x - f$x
    cat(sprintf("N %d a x%.1f seed %d | %d -> %d points | one step: max %.3f SE, Mahalanobis %.3f | real refit: max %.3f SE | to 21 points (the error that matters): max %.3f SE\n",
      n, amul, seed, q, q + ex, max(abs(one) / se), sqrt(sum(g2 * (f$V %*% g2))), max(abs(act) / se), max(abs(ref$x - f$x) / se)))
  }
}
run(300L, 1, 1)
run(2000L, 2, 2)
