# ψ 層的檢查：2 維二參數模式，題目難度 b 當 ψ（b ~ N(mu, sigma²)），θ 層的參數是 a、mu、log sigma
source("R/engine.R")
source("R/psi.R")
torch_set_num_threads(1L)
n <- as.integer(commandArgs(TRUE)[1])
if (is.na(n)) n <- 300L
j <- 12L
d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j, 0.3, 0.8)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y))
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
mk <- function(chunk) advb_psi(advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = chunk, prior = prior), "b")
par <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
lay <- mk(150L)
t0 <- proc.time()[[3]]
r <- lay$eval(par)
t1 <- proc.time()[[3]] - t0
ok("1 inner solve reaches a stationary point in psi", r$g_psi_max < 1e-6, sprintf("max |gradient| %.2e | %d Newton steps | %.1f s per evaluation with gradient", r$g_psi_max, r$inner_iter, t1))
r37 <- mk(37L)$eval(par)
ok("2 value and gradient do not depend on the chunk size", abs(r37$f - r$f) < 1e-8 && max(abs(r37$g - r$g)) < 1e-7, sprintf("value diff %.2e | gradient diff %.2e", abs(r37$f - r$f), max(abs(r37$g - r$g))))

# 梯度對中央差分（每次差分都重新解 ψ）
thn <- c("a", "mu", "ls")
x <- advb_pack(par[thn])
val <- function(x) {
  cur <- r$par
  cur[thn] <- advb_unpack(x, par[thn])
  lay$eval(cur, grad = FALSE)$f
}
h <- 1e-5
idx <- c(1L, 5L, 12L, 13L, 14L)
fd <- vapply(idx, \(i) (val(replace(x, i, x[i] + h)) - val(replace(x, i, x[i] - h))) / (2 * h), 0)
ok("3 gradient of the Laplace objective against central differences (a1, a5, a12, mu, log sigma)", max(abs(fd - r$g[idx])) < 1e-5 * (1 + max(abs(fd))),
  sprintf("max diff %.2e | gradient %s", max(abs(fd - r$g[idx])), paste(sprintf("%.4f", r$g[idx]), collapse = " ")))

# 值對重要性抽樣：ψ ~ N(ψ̂, H⁻¹)，直接積 exp(−g)
set.seed(2)
eng <- advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 150L, prior = prior)
Hm <- as.matrix(r$H)
R <- chol(solve(Hm))
bh <- as.numeric(r$par$b)
S <- 400L
lw <- vapply(seq_len(S), \(s) {
  z <- rnorm(j)
  cur <- r$par
  cur$b <- advb_t(bh + as.numeric(z %*% R))
  -eng$eval(cur, grad = FALSE)$f + 0.5 * sum(z^2) + 0.5 * j * log(2 * pi) - 0.5 * as.numeric(determinant(Hm)$modulus)
}, 0)
m <- max(lw)
is_val <- -(m + log(mean(exp(lw - m))))
is_se <- sd(exp(lw - m)) / sqrt(S) / mean(exp(lw - m))
ok("4 Laplace value against importance sampling over psi (400 draws)", abs(is_val - r$f) < 0.1, sprintf("Laplace %.4f | sampling %.4f (MC SE %.4f) | diff %.4f", r$f, is_val, is_se, r$f - is_val))

t0 <- proc.time()[[3]]
fit <- advb_psi_fit(lay, par)
t_fit <- proc.time()[[3]] - t0
cat(sprintf("FIT psi layer (exact) | obj %.4f | conv %d | calls %d | %.1f s | mu %.3f (true 0.3) | sigma %.3f (true 0.8) | max |b - b_true| %.3f\n", fit$value, fit$convergence,
  fit$counts[[1]], t_fit, as.numeric(fit$par$mu), exp(as.numeric(fit$par$ls)), max(abs(as.numeric(fit$par$b) - b))))

# 固定節點的 H
layf <- advb_psi(advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 150L, prior = prior), "b", hess = "fixed")
t0 <- proc.time()[[3]]
rf <- layf$eval(par)
t1f <- proc.time()[[3]] - t0
ok("5 fixed-node Hessian is close to the exact one", max(abs(as.matrix(rf$H) - as.matrix(r$H))) < 1e-3 * max(abs(as.matrix(r$H))),
  sprintf("max diff %.2e (scale %.1f) | objective %.6f vs %.6f | %.1f s per evaluation with gradient (exact %.1f s)", max(abs(as.matrix(rf$H) - as.matrix(r$H))), max(abs(as.matrix(r$H))), rf$f, r$f, t1f, t1))
valf <- function(x) {
  cur <- rf$par
  cur[thn] <- advb_unpack(x, par[thn])
  layf$eval(cur, grad = FALSE)$f
}
fdf <- vapply(idx, \(i) (valf(replace(x, i, x[i] + h)) - valf(replace(x, i, x[i] - h))) / (2 * h), 0)
ok("6 fixed-node gradient against central differences of its own objective", max(abs(fdf - rf$g[idx])) < 1e-4 * (1 + max(abs(fdf))), sprintf("max diff %.2e", max(abs(fdf - rf$g[idx]))))
t0 <- proc.time()[[3]]
fitf <- advb_psi_fit(layf, par)
t_fitf <- proc.time()[[3]] - t0
se_b <- sqrt(diag(solve(as.matrix(fit$H))))
thd <- max(abs(advb_pack(fitf$par[thn]) - advb_pack(fit$par[thn])))
ok("7 fit with the fixed-node Hessian agrees with the exact fit", max(abs(as.numeric(fitf$par$b) - as.numeric(fit$par$b)) / se_b) < 0.01 && thd < 1e-3,
  sprintf("obj %.4f | conv %d | calls %d | %.1f s (exact %.1f s) | max |b diff| %.5f conditional SE | max theta-layer diff %.2e", fitf$value, fitf$convergence, fitf$counts[[1]], t_fitf, t_fit,
    max(abs(as.numeric(fitf$par$b) - as.numeric(fit$par$b)) / se_b), thd))
cat(sprintf("MEM N %d | now %.3f GB\n", n, as.numeric(system(sprintf("ps -o rss= -p %d", Sys.getpid()), intern = TRUE)) / 1024^2))
