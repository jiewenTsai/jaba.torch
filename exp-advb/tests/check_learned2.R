# 學的 embedding：配潛在類別，以及線性反應的共變數
# 用法（在 exp-advb 資料夾）：Rscript tests/check_learned2.R [lumos library]
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
# a) 兩個類別的常態模式：y_ij ~ N(mu_c[j] + u_i, 1)。每個類別裡被積函數是二次的，常態的 embedding 配 ELBO 是精確的，
#    所以學的 ELBO 應該等於解的 MML（目標值、估計值、標準誤）
set.seed(21)
n <- 300L
j <- 4L
cl <- rbinom(n, 1, 0.4)
mu_true <- rbind(c(-1, -0.5, 0, 0.5), c(1.5, 1, 2, 2.5))
y <- mu_true[cl + 1L, ] + rnorm(n) + matrix(rnorm(n * j), n)
lj_of <- function(k) function(par, u, dat) {
  lp <- nnf_log_softmax(torch_cat(list(par$lo, torch_zeros(1L, dtype = advb_dt))), dim = 1L)[k]
  mu <- par$mu[k, ]$unsqueeze(1L)$unsqueeze(1L) + u
  lp - 0.5 * (dat$y$unsqueeze(2L) - mu)$pow(2)$sum(dim = 3L) - 0.5 * j * log(2 * pi) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
model <- list(lj = list(lj_of(1L), lj_of(2L)), par = list(lo = advb_t(0), mu = advb_t(rbind(rep(-0.5, j), rep(1, j)))), data = list(y = advb_t(y)), d = 1L)
t0 <- proc.time()[[3]]
fs <- model |> advb_setup(embedding = "solved", objective = "mml", points = 9L) |> advb_fit(se = TRUE)
t1 <- proc.time()[[3]]
fl <- model |> advb_setup(embedding = "learned", objective = "elbo", points = 5L) |> advb_fit(se = TRUE, maxit = 5000L)
t2 <- proc.time()[[3]]
dd <- max(abs(advb_pack(fl$par) - advb_pack(fs$par)) / fs$se)
ok("two normal classes: learned embeddings with ELBO equal solved MML (objective and estimates)", abs(fl$value - fs$value) < 1e-4 && dd < 1e-2,
  sprintf("objective %.6f against %.6f | max diff %.5f SE | %.1f s against %.1f s | backend %s", fl$value, fs$value, dd, t2 - t1, t1 - t0, fl$backend))
ok("two normal classes: linear response standard errors equal the MML standard errors", identical(fl$records$se_kind, "linear response") && max(abs(fl$se / fs$se - 1)) < 1e-2,
  sprintf("max rel diff %.2e | %s against %s", max(abs(fl$se / fs$se - 1)), paste(round(fl$se[1:3], 4), collapse = " "), paste(round(fs$se[1:3], 4), collapse = " ")))
# b) 1 維 2PL（不是二次的）：線性反應的 Hessian 對「embedding 跟著參數重新最佳化之後的梯度」的中央差分
set.seed(22)
n <- 80L
j <- 4L
lj <- function(par, u, dat) {
  eta <- u * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(outer(rnorm(n), c(-0.5, 0, 0.3, 0.8), "-"))), n)))
nd <- advb_nodes(1L, "elbo", points = 5L)
eng <- advb_engine(lj, data, n, 1L, nd, embed = "learned")
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
emb0 <- list(m = torch_zeros(c(n, 1L), dtype = advb_dt), s = torch_zeros(c(n, 1L, 1L), dtype = advb_dt))
o <- optim(advb_pack(c(par0, emb0)), \(x) eng$eval(advb_unpack(x, c(par0, emb0))[1:2], advb_unpack(x, c(par0, emb0))[3:4], grad = FALSE)$f,
  \(x) {
    r <- eng$eval(advb_unpack(x, c(par0, emb0))[1:2], advb_unpack(x, c(par0, emb0))[3:4])
    advb_pack(c(r$g_par, r$g_emb))
  }, method = "BFGS", control = list(maxit = 2000L, reltol = 1e-15))
al <- advb_unpack(o$par, c(par0, emb0))
par <- al[1:2]
emb <- al[3:4]
H <- as.matrix(eng$lr_hess(par, emb))
# 給定參數，重新最佳化 embedding，回傳對參數的梯度
prof_grad <- function(x) {
  p <- advb_unpack(x, par)
  oe <- optim(advb_pack(emb), \(e) eng$eval(p, advb_unpack(e, emb), grad = FALSE)$f, \(e) advb_pack(eng$eval(p, advb_unpack(e, emb))$g_emb), method = "BFGS",
    control = list(maxit = 2000L, reltol = 1e-15))
  advb_pack(eng$eval(p, advb_unpack(oe$par, emb))$g_par)
}
x <- advb_pack(par)
Hd <- vapply(seq_along(x), \(i) (prof_grad(replace(x, i, x[i] + 1e-4)) - prof_grad(replace(x, i, x[i] - 1e-4))) / 2e-4, numeric(length(x)))
ok("2PL: the linear response Hessian equals the differenced gradient after the embeddings are optimised again", max(abs(H - Hd)) / max(abs(H)) < 1e-3,
  sprintf("max rel diff %.2e | gradient at the fit %.1e", max(abs(H - Hd)) / max(abs(H)), max(abs(prof_grad(x)))))
