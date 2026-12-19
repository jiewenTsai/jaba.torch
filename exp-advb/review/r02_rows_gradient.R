# Is the gradient returned with the row-by-row (fixed-node) Hessian the gradient of the objective that is returned with it?
# Reference: Richardson central differences of the engine's OWN objective (eval(grad = FALSE)), psi re-solved every time.
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "psi", "cpp", "post")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
run <- function(n, points, seed = 1, chunk = 150L, rows = TRUE) {
  j <- 12L; d <- 2L
  set.seed(seed)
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
  nodes <- advb_nodes(d, "mml", points = points)
  par0 <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
  thn <- c("a", "mu", "ls")
  Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
  lc <- advb_engine_cpp(lj, data, d, nodes, par0, psi = "b", chunk = chunk, prior = prior, rows = rows)
  fd_at <- function(par) {
    r <- lc$eval(par)
    x <- advb_pack(r$par[thn])
    val <- function(xx) { cur <- r$par; cur[thn] <- advb_unpack(xx, par[thn]); lc$eval(cur, grad = FALSE)$f }
    cd <- function(i, h) (val(replace(x, i, x[i] + h)) - val(replace(x, i, x[i] - h))) / (2 * h)
    fd <- vapply(seq_along(x), \(i) (4 * cd(i, 1e-3) - cd(i, 2e-3)) / 3, 0)
    list(r = r, fd = fd, e = r$g - fd)
  }
  s0 <- fd_at(par0)
  Sys.unsetenv("LUMOS_UM_ROWS_INFO")
  cat(sprintf("N %d | points %d | rows %s | START: max|g| %.3f | max |g - FD(own objective)| %.3e\n", n, points, rows, max(abs(s0$r$g)), max(abs(s0$e))))
  fit <- advb_optim_cpp(lc, par0)
  s1 <- fd_at(fit$par)
  se <- advb_psi_se(lc, fit$par, thn, "b")
  P <- length(se$se_th)
  V <- se$vcov[1:P, 1:P]
  sh_an <- as.numeric(V %*% s1$r$g)   # one-step move implied by the analytic gradient left at the optimiser's stop
  sh_fd <- as.numeric(V %*% s1$fd)    # one-step move to the true minimum of the objective that is reported
  cat(sprintf("N %d | points %d | rows %s | FIT: conv %d, calls %d | max|g analytic| %.3e | max|FD of own objective| %.3e | max|g - FD| %.3e | asym of differenced Hessian %.2e\n",
    n, points, rows, fit$convergence, fit$counts[[1]], max(abs(s1$r$g)), max(abs(s1$fd)), max(abs(s1$e)), se$asym))
  cat(sprintf("      distance from the stop to the minimum of the reported objective: max %.5f SE (parameterwise), %.5f (Mahalanobis sqrt(g'Vg)) | by the analytic gradient: %.5f SE\n",
    max(abs(sh_fd) / se$se_th), sqrt(sum(s1$fd * (V %*% s1$fd))), max(abs(sh_an) / se$se_th)))
}
args <- commandArgs(TRUE)
run(as.integer(args[1]), as.integer(args[2]), chunk = as.integer(args[3]), rows = args[4] != "0")
