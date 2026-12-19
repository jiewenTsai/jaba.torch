# C++ 引擎的目標函數家族（Laplace、ELBO、IWAE、MML）對 R 引擎。用法：Rscript tests/check_cpp_family.R <有 wm 版 lumos 的 library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
for (f in c("engine", "psi", "cpp")) source(sprintf("R/%s.R", f))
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
  eta <- torch_matmul(u, load_t$t()) * par$a - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y))
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
md <- function(x, y) max(abs(x - y))
par <- list(a = advb_t(a * 0.9), b = advb_t(b * 0.8))
specs <- list(laplace = advb_nodes(d, "laplace"), elbo = advb_nodes(d, "elbo", points = 7L), iwae = advb_nodes(d, "iwae", K = 16L, M = 8L), mml = advb_nodes(d, "mml", points = 9L))
for (nm in names(specs)) {
  nd <- specs[[nm]]
  er <- advb_engine(lj, data, n, d, nd, chunk = 150L)
  ec <- advb_engine_cpp(lj, data, d, nd, par, chunk = 37L, threads = 3L)
  rr <- er$eval(par)
  rc <- ec$eval(par)
  Hr <- as.matrix(er$hess(par))
  Hc <- as.matrix(ec$hess(par))
  t0 <- proc.time()[[3]]
  fr <- advb_optim(er, par)
  t_r <- proc.time()[[3]] - t0
  t0 <- proc.time()[[3]]
  fc <- advb_optim_cpp(ec, par)
  t_c <- proc.time()[[3]] - t0
  ok(sprintf("%-7s (M %d, K %d): value, gradient, Hessian and fit equal the R engine", nm, nd$M, nd$K),
    abs(rr$f - rc$f) < 1e-8 * abs(rr$f) && md(advb_pack(rr$g_par), rc$g) < 1e-7 * (1 + max(abs(rc$g))) && md(Hr, Hc) < 1e-6 * max(abs(Hr)) && abs(fr$value - fc$value) < 1e-5,
    sprintf("value diff %.1e | gradient diff %.1e | Hessian diff %.1e | fit %.4f vs %.4f | R %.2f s, C++ %.2f s", abs(rr$f - rc$f), md(advb_pack(rr$g_par), rc$g), md(Hr, Hc), fr$value, fc$value, t_r, t_c))
}
# ψ 層配 ELBO：多組節點時 C++ 走一般算法，要和 R 的精確版相同
parp <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
nd <- specs$elbo
pr <- advb_psi(advb_engine(lj, data, n, d, nd, chunk = 150L, prior = prior), "b")$eval(parp)
pc <- advb_engine_cpp(lj, data, d, nd, parp, psi = "b", chunk = 150L, prior = prior)$eval(parp)
ok("psi layer with the ELBO: Laplace objective and gradient equal the exact R version", abs(pc$f - pr$f) < 1e-7 * abs(pr$f) && md(pc$g, pr$g) < 1e-6 * (1 + max(abs(pr$g))),
  sprintf("value %.6f vs %.6f | gradient diff %.1e", pc$f, pr$f, md(pc$g, pr$g)))

# 學的 embedding：C++ 對 R
nd <- specs$elbo
set.seed(4)
emb <- list(m = advb_t(matrix(rnorm(n * d, 0, 0.3), n)), s = advb_t(array(rnorm(n * d * d, 0, 0.2), c(n, d, d))))
lr <- advb_engine(lj, data, n, d, nd, embed = "learned", chunk = 150L)
lc <- advb_engine_cpp(lj, data, d, nd, par, chunk = 37L, threads = 3L, embed = "learned")
rr <- lr$eval(par, emb)
rc <- lc$eval(par, emb)
ok("learned elbo: value and gradients (parameters, centres, scales) equal the R engine", abs(rr$f - rc$f) < 1e-10 * abs(rr$f) && md(advb_pack(rr$g_par), advb_pack(rc$g_par)) < 1e-9 &&
  md(as.numeric(rr$g_emb$m), as.numeric(rc$g_emb$m)) < 1e-9 && md(as.numeric(torch_tril(rr$g_emb$s)), as.numeric(torch_tril(rc$g_emb$s))) < 1e-9,
  sprintf("value diff %.1e | gradient diffs %.1e, %.1e, %.1e", abs(rr$f - rc$f), md(advb_pack(rr$g_par), advb_pack(rc$g_par)), md(as.numeric(rr$g_emb$m), as.numeric(rc$g_emb$m)),
    md(as.numeric(torch_tril(rr$g_emb$s)), as.numeric(torch_tril(rc$g_emb$s)))))
emb0 <- list(m = torch_zeros(c(n, d), dtype = advb_dt), s = torch_zeros(c(n, d, d), dtype = advb_dt))
t0 <- proc.time()[[3]]
fr <- advb_optim(lr, par, emb0)
t_r <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fc <- advb_optim(lc, par, emb0)
t_c <- proc.time()[[3]] - t0
ok("learned elbo: fit equals the R engine", abs(fr$value - fc$value) < 1e-4 && fc$convergence == 0L, sprintf("%.4f vs %.4f | conv %d, %d | R %.2f s, C++ %.2f s", fr$value, fc$value, fr$convergence, fc$convergence, t_r, t_c))
r <- tryCatch(advb_engine_cpp(lj, data, d, specs$mml, par, embed = "learned"), error = \(e) "refused")
ok("learned with one node set inside the log is refused", identical(r, "refused"))
