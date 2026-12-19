# 重播的檢查：用法 Rscript tests/check_tape.R <lumos 所在的 library>
lib <- commandArgs(TRUE)[1]
if (!is.na(lib)) .libPaths(c(lib, .libPaths()))
source("R/engine.R")
source("R/tape.R")
torch_set_num_threads(1L)
n <- 300L
j <- 12L
d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
# 兩個會把形狀寫死的寫法，一個報錯、一個不報錯
lj_bad1 <- function(par, u, dat) lj(par, u, dat)$reshape(c(u$shape[1L], u$shape[2L]))
lj_bad2 <- function(par, u, dat) lj(par, u, dat) + 0 * log(u$shape[2L]) + u$sum(dim = c(2L, 3L))$unsqueeze(2L) / u$shape[2L] * 1e-3
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
tl <- advb_tape_lj(lj, par0, data, d)
ok("1 the model function is replayed by lumos", identical(attr(tl, "backend"), "lumos_tape"), paste(attr(tl, "n_ops"), "operators", attr(tl, "why")))
b1 <- advb_tape_lj(lj_bad1, par0, data, d)
ok("2 a function that fixes the shape (error on replay) falls back to R", identical(attr(b1, "backend"), "r"), substr(attr(b1, "why"), 1, 70))
b2 <- advb_tape_lj(lj_bad2, par0, data, d)
ok("3 a function that fixes the shape silently falls back to R", identical(attr(b2, "backend"), "r"), substr(attr(b2, "why"), 1, 70))
nodes <- advb_nodes(d, "mml", points = 9L)
t0 <- proc.time()[[3]]
f_r <- advb_optim(advb_engine(lj, data, n, d, nodes, chunk = 150L), par0)
t_r <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
e_t <- advb_engine(tl, data, n, d, nodes, chunk = 150L)
f_t <- advb_optim(e_t, par0)
t_t <- proc.time()[[3]] - t0
ok("4 fit with the replay equals the fit with R", abs(f_r$value - f_t$value) < 1e-9 && max(abs(advb_pack(f_r$par) - advb_pack(f_t$par))) < 1e-9,
  sprintf("value diff %.2e | estimate diff %.2e | R %.2f s, replay %.2f s", abs(f_r$value - f_t$value), max(abs(advb_pack(f_r$par) - advb_pack(f_t$par))), t_r, t_t))
s_r <- advb_se(advb_engine(lj, data, n, d, nodes, chunk = 150L), f_r$par)
s_t <- advb_se(e_t, f_t$par)
ok("5 standard errors with the replay equal those with R", max(abs(s_r$se - s_t$se)) < 1e-9, sprintf("max diff %.2e", max(abs(s_r$se - s_t$se))))
