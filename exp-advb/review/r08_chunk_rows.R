# Does the psi-layer result depend on the chunk size when the fixed-node check sits near its threshold (1e-3)?
# Each chunk decides for itself, once, at the starting values, whether to use the row-by-row Hessian.
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "psi", "cpp", "post")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
n <- 300L; j <- 12L; d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2); b <- rnorm(j, 0.3, 0.8)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
for (q in c(5L, 9L)) for (ch in c(300L, 150L, 100L, 50L)) {
  Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
  lc <- advb_engine_cpp(lj, data, d, advb_nodes(d, "mml", points = q), par0, psi = "b", chunk = ch, prior = prior, rows = TRUE)
  msg <- capture.output(r <- lc$eval(par0), type = "message")
  Sys.unsetenv("LUMOS_UM_ROWS_INFO")
  fit <- advb_optim_cpp(lc, par0)
  cat(sprintf("points %d | chunk %3d | objective at start %.8f | fitted objective %.6f | mu %.6f | log sigma %.6f\n", q, ch, r$f, fit$value, as.numeric(fit$par$mu), as.numeric(fit$par$ls)))
}
