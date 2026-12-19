# C++ 引擎對 R 原型。用法：Rscript tests/check_cpp.R <有 lumos 副本的 library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
source("R/engine.R")
source("R/psi.R")
source("R/cpp.R")
torch_set_num_threads(1L)
n <- 300L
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
nodes <- advb_nodes(d, "mml", points = 9L)
md <- function(x, y) max(abs(x - y))

# 沒有 ψ
par <- list(a = advb_t(a * 0.9), b = advb_t(b * 0.8))
er <- advb_engine(lj, data, n, d, nodes, chunk = 150L)
ec <- advb_engine_cpp(lj, data, d, nodes, par, chunk = 150L)
rr <- er$eval(par)
rc <- ec$eval(par)
ok("1 value and gradient equal the R engine", abs(rr$f - rc$f) < 1e-6 * abs(rr$f) && md(advb_pack(rr$g_par), rc$g) < 1e-6 * (1 + max(abs(rc$g))),
  sprintf("value diff %.2e | gradient diff %.2e", abs(rr$f - rc$f), md(advb_pack(rr$g_par), rc$g)))
Hr <- as.matrix(er$hess(par))
Hc <- as.matrix(ec$hess(par))
ok("2 Hessian in the parameters equals the R engine", md(Hr, Hc) < 1e-6 * max(abs(Hr)), sprintf("max diff %.2e (scale %.1f)", md(Hr, Hc), max(abs(Hr))))
e37 <- advb_engine_cpp(lj, data, d, nodes, par, chunk = 37L, threads = 4L)$eval(par)
ok("3 chunk 37 on 4 threads gives the same result", abs(e37$f - rc$f) < 1e-9 * abs(rc$f) && md(e37$g, rc$g) < 1e-9 * (1 + max(abs(rc$g))), sprintf("value diff %.2e | gradient diff %.2e", abs(e37$f - rc$f), md(e37$g, rc$g)))
t0 <- proc.time()[[3]]
fr <- advb_optim(er, par)
t_r <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fc <- advb_optim_cpp(ec, par)
t_c <- proc.time()[[3]] - t0
ok("4 fit equals the R engine", abs(fr$value - fc$value) < 1e-5 && md(advb_pack(fr$par), advb_pack(fc$par)) < 1e-3, sprintf("value %.6f vs %.6f | estimate diff %.2e | R %.2f s, C++ %.2f s", fr$value, fc$value,
  md(advb_pack(fr$par), advb_pack(fc$par)), t_r, t_c))

# ψ 層
parp <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
lr <- advb_psi(advb_engine(lj, data, n, d, nodes, chunk = 150L, prior = prior), "b")
t0 <- proc.time()[[3]]
pr <- lr$eval(parp)
t_pr <- proc.time()[[3]] - t0
for (rw in c(FALSE, TRUE)) {
  lc <- advb_engine_cpp(lj, data, d, nodes, parp, psi = "b", chunk = 150L, prior = prior, rows = rw)
  Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
  t0 <- proc.time()[[3]]
  pc <- lc$eval(parp)
  t_first <- proc.time()[[3]] - t0
  Sys.unsetenv("LUMOS_UM_ROWS_INFO")
  t0 <- proc.time()[[3]]
  pc <- lc$eval(parp)
  t_pc <- proc.time()[[3]] - t0
  tol <- if (rw) 1e-3 else 1e-6
  ok(sprintf("5 psi layer, rows = %s: Laplace objective and gradient against the exact R version", rw), abs(pc$f - pr$f) < tol * 10 && md(pc$g, pr$g) < tol * (1 + max(abs(pr$g))),
    sprintf("value %.6f vs %.6f | gradient diff %.2e | psi diff %.2e | per evaluation: R %.2f s, C++ %.2f s (first %.2f s)", pc$f, pr$f, md(pc$g, pr$g),
      md(as.numeric(pc$par$b), as.numeric(pr$par$b)), t_pr, t_pc, t_first))
  t0 <- proc.time()[[3]]
  fp <- advb_optim_cpp(lc, parp)
  cat(sprintf("FIT psi layer C++ rows = %s | obj %.4f | conv %d | calls %d | %.1f s | mu %.3f | sigma %.3f\n", rw, fp$value, fp$convergence, fp$counts[[1]], proc.time()[[3]] - t0,
    as.numeric(fp$par$mu), exp(as.numeric(fp$par$ls))))
}
cat(sprintf("MEM | now %.3f GB\n", as.numeric(system(sprintf("ps -o rss= -p %d", Sys.getpid()), intern = TRUE)) / 1024^2))
