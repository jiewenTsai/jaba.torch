# Independent look at the joint covariance of (theta, psi) from advb_psi_se(): compare with the inverse of the joint
# Hessian of g(theta, psi) (psi treated as ordinary parameters, AD Hessian of the R engine, other code path).
# The two differ only by the 1/2 log|H| term, so they should agree to roughly 1/N in relative terms; a wrong ordering
# or a wrong block would show as a gross difference.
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
nodes <- advb_nodes(d, "mml", points = 9L)
# psi listed BEFORE the outer parameters in par, and given in a different order than th, to stress the ordering
par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(-0.1), a = advb_t(a * 0.9), mu = advb_t(0.1))
thn <- c("a", "mu", "ls")
lc <- advb_engine_cpp(lj, data, d, nodes, par0, psi = "b", chunk = 150L, prior = prior, rows = TRUE)
cat("order of outer parameters inside the C++ adapter:", paste(lc$th, collapse = " "), "| order asked of advb_psi_se:", paste(thn, collapse = " "), "\n")
fit <- advb_optim_cpp(lc, par0)
s <- tryCatch(advb_psi_se(lc, fit$par, thn, "b"), error = \(e) conditionMessage(e))
s2 <- advb_psi_se(lc, fit$par, lc$th, "b")
if (is.character(s)) cat("advb_psi_se with th in another order than the engine's: ERROR", s, "\n") else
  cat(sprintf("advb_psi_se with th = (a, mu, ls) while the engine's gradient is ordered (%s): se_th[1:3] %s | asym %.2e\n", paste(lc$th, collapse = ", "),
    paste(sprintf("%.4f", s$se_th[1:3]), collapse = " "), s$asym))
cat(sprintf("advb_psi_se with th in the engine's order: se of ls %.4f, a1 %.4f, mu %.4f | asym %.2e\n", s2$se_th[1], s2$se_th[2], s2$se_th[14], s2$asym))
er <- advb_engine(lj, data, n, d, nodes, chunk = 150L, prior = prior)
ord <- c(lc$th, "b")
p <- s2$par[ord]
er$eval(p)
Vj <- solve(as.matrix(er$hess(p)))
cat(sprintf("joint Hessian inverse against advb_psi_se (engine order): max rel SE diff outer %.4f, psi %.4f | max abs diff of the correlation matrices %.4f\n",
  max(abs(sqrt(diag(Vj))[1:14] / s2$se_th - 1)), max(abs(sqrt(diag(Vj))[15:26] / s2$se_psi - 1)), max(abs(cov2cor(Vj) - cov2cor(s2$vcov)))))
