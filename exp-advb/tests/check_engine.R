# exp-advb 引擎原型的檢查（小批次）。用法：Rscript check_engine.R [N]
# 模式：2 維的二參數模式，題目各屬一個向度，θ ~ N(0, I)。參數 a[J]、b[J]
args <- commandArgs(TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "..", "R", "engine.R"))
torch_set_num_threads(1L)
n <- if (length(args) >= 1L) as.integer(args[1]) else 300L
j <- 12L
d <- 2L
set.seed(20261218)
dim_of <- rep(1:2, each = j / 2L)
a_true <- runif(j, 0.8, 2)
b_true <- rnorm(j, 0, 1)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a_true), 2, b_true))), n)
load <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load * par$a$unsqueeze(2L))) - par$b
  yy <- dat$y$unsqueeze(2L)
  (yy * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
par1 <- list(a = advb_t(a_true), b = advb_t(b_true))
rss <- function() as.numeric(sub("\\D*(\\d+).*", "\\1", grep("VmRSS", readLines("/proc/self/status"), value = TRUE))) / 1e6
ok <- function(tag, cond, info = "") cat(sprintf("%s %s %s\n", if (isTRUE(cond)) "PASS" else "FAIL", tag, info))

# 1 值：解的 + MML（9 點）對參考值（每人在固定格點上直接積分）
eng <- advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 100L)
f9 <- eng$eval(par1, grad = FALSE)$f
g <- seq(-7, 7, length.out = 141)
gg <- as.matrix(expand.grid(g, g))
ref <- with_no_grad({
  v <- lj(par1, advb_t(gg)$unsqueeze(1L)$expand(c(n, -1L, -1L)), data)
  -as.numeric((torch_logsumexp(v, dim = 2L) + 2 * log(g[2] - g[1]))$sum()$item())
})
ok("1 solved mml value against a fixed grid", abs(f9 - ref) < 1e-4 * abs(ref), sprintf("| %.6f vs %.6f", f9, ref))

# 2 塊的大小不影響值
f9b <- advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 37L)$eval(par1, grad = FALSE)$f
ok("2 value does not depend on the chunk size", abs(f9 - f9b) < 1e-8 * abs(f9), sprintf("| diff %.2e", abs(f9 - f9b)))

# 3 梯度對有限差分：四種目標，解的
fd <- function(eng, par, emb = NULL, h = 1e-5) {
  x <- advb_pack(par)
  vapply(c(1L, j + 2L), function(i) {
    e <- replace(numeric(length(x)), i, h)
    (eng$eval(advb_unpack(x + e, par), emb, grad = FALSE)$f - eng$eval(advb_unpack(x - e, par), emb, grad = FALSE)$f) / (2 * h)
  }, 0)
}
for (ob in c("mml", "laplace", "elbo", "iwae")) {
  nd <- advb_nodes(d, ob, points = 7L, K = 8L, M = 4L)
  e <- advb_engine(lj, data, n, d, nd, chunk = 100L)
  r <- e$eval(par1)
  ga <- advb_pack(r$g_par)[c(1L, j + 2L)]
  gf <- fd(e, par1)
  ok(sprintf("3 solved %s gradient against finite differences", ob), max(abs(ga - gf)) < 1e-5 * (1 + max(abs(gf))),
    sprintf("| f %.4f | max diff %.2e", r$f, max(abs(ga - gf))))
}

# 4 學的：ELBO 的梯度（參數與 embedding）對有限差分
emb0 <- list(m = advb_t(matrix(rnorm(n * d, 0, 0.3), n)), s = advb_t(array(rnorm(n * d * d, 0, 0.1), c(n, d, d))))
el <- advb_engine(lj, data, n, d, advb_nodes(d, "elbo", points = 7L), embed = "learned", chunk = 100L)
r <- el$eval(par1, emb0)
gf <- fd(el, par1, emb0)
ok("4 learned elbo gradient in the parameters", max(abs(advb_pack(r$g_par)[c(1L, j + 2L)] - gf)) < 1e-5 * (1 + max(abs(gf))))
h <- 1e-5
ep <- emb0
ep$m <- emb0$m$clone()
ep$m[3, 2] <- ep$m[3, 2] + h
em <- emb0
em$m <- emb0$m$clone()
em$m[3, 2] <- em$m[3, 2] - h
gm <- (el$eval(par1, ep, grad = FALSE)$f - el$eval(par1, em, grad = FALSE)$f) / (2 * h)
ok("4 learned elbo gradient in an embedding", abs(as.numeric(r$g_emb$m[3, 2]$item()) - gm) < 1e-6 * (1 + abs(gm)))

# 5 學的 + 一組節點的重要性加權要被擋下
r <- tryCatch(advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 5L), embed = "learned"), error = \(e) "refused")
ok("5 learned with one node set inside the log is refused", identical(r, "refused"))

# 6 擬合四格，同一組資料
t0 <- proc.time()[[3]]
fit_mml <- advb_optim(advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 150L), par0)
t_mml <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fit_lap <- advb_optim(advb_engine(lj, data, n, d, advb_nodes(d, "laplace"), chunk = 150L), par0)
t_lap <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fit_se <- advb_optim(advb_engine(lj, data, n, d, advb_nodes(d, "elbo", points = 7L), chunk = 150L), par0)
t_se <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
fit_iw <- advb_optim(advb_engine(lj, data, n, d, advb_nodes(d, "iwae", K = 16L, M = 8L), chunk = 150L), par0)
t_iw <- proc.time()[[3]] - t0
# 學的：從解的 Laplace 的 embedding 出發
e_lap <- advb_engine(lj, data, n, d, advb_nodes(d, "laplace"), chunk = n)
s0 <- with_enable_grad(advb_solve(lj, fit_lap$par, e_lap$state$u, data, k = 0L))
dg <- torch_diagonal(s0$A, dim1 = 2L, dim2 = 3L)
emb_start <- list(m = s0$c$detach(), s = (torch_tril(s0$A, diagonal = -1L) + torch_diag_embed(dg$log()))$detach())
t0 <- proc.time()[[3]]
fit_le <- advb_optim(advb_engine(lj, data, n, d, advb_nodes(d, "elbo", points = 7L), embed = "learned", chunk = 150L), fit_lap$par, emb_start,
  maxit = 2000L)
t_le <- proc.time()[[3]] - t0
tab <- function(tag, f, t) cat(sprintf("FIT %-22s | obj %.4f | conv %d | calls %d | %.1f s | max |a - a_mml| %.4f | max |b - b_mml| %.4f\n", tag, f$value,
  f$convergence, f$counts[[1]], t, as.numeric((f$par$a - fit_mml$par$a)$abs()$max()$item()), as.numeric((f$par$b - fit_mml$par$b)$abs()$max()$item())))
tab("solved mml (9 points)", fit_mml, t_mml)
tab("solved laplace", fit_lap, t_lap)
tab("solved iwae (K 16, M 8)", fit_iw, t_iw)
tab("solved elbo", fit_se, t_se)
tab("learned elbo", fit_le, t_le)
# 同一組參數下，學的 ELBO 不應比解的 ELBO 差（它在高斯族裡取最佳），兩者都不應高於 MML 的值
m_at <- advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L), chunk = 150L)$eval(fit_le$par, grad = FALSE)$f
s_at <- advb_engine(lj, data, n, d, advb_nodes(d, "elbo", points = 7L), chunk = 150L)$eval(fit_le$par, grad = FALSE)$f
ok("6 order at the same parameters: mml <= learned elbo <= solved elbo (negative log scale)", m_at <= fit_le$value + 1e-6 && fit_le$value <= s_at + 1e-6,
  sprintf("| %.4f, %.4f, %.4f", m_at, fit_le$value, s_at))
cat(sprintf("MEM N %d | now %.3f GB\n", n, rss()))
