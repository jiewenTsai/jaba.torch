# 對抗審查 1（review/review_1.md）找到的情形。用法：Rscript tests/check_robust.R <lumos library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
for (f in c("engine", "psi", "tape", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
err <- function(expr) tryCatch({
  expr
  ""
}, error = \(e) conditionMessage(e))
# C1：起點不是凹的（重尾、單峰）。真值來自細格點（review/r03c_truth.out）
ljh <- function(par, u, dat) (-30 * torch_log1p((dat$y$unsqueeze(2L) - u)$pow(2)) - 0.5 * u$pow(2) - 0.5 * log(2 * pi))$sum(dim = 3L) + par$a * 0
truth <- c(`2` = 8.017503, `3` = 12.931207, `4` = 19.810171, `5` = 28.654172, `6` = 39.462917, `8` = 66.973102, `10` = 102.336828)
nd <- advb_nodes(1L, "mml", points = 15L)
par <- list(a = advb_t(0))
res <- vapply(names(truth), \(y) {
  data <- list(y = advb_t(matrix(as.numeric(y), 2L, 1L)))
  r <- tryCatch(advb_engine(ljh, data, 2L, 1L, nd)$eval(par, grad = FALSE)$f, error = \(e) NA_real_)
  cc <- tryCatch(advb_engine_cpp(ljh, data, 1L, nd, par)$eval(par)$f, error = \(e) NA_real_)
  c(r, cc)
}, numeric(2))
ok("C1 non-concave start: both engines give the true marginal", all(is.finite(res)) && max(abs(t(res) - truth)) < 1e-4,
  sprintf("max diff R %.1e, C++ %.1e", max(abs(res[1, ] - truth)), max(abs(res[2, ] - truth))))
# 一般的資料
n <- 301L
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
par <- list(a = advb_t(a), b = advb_t(b))
data <- list(y = advb_t(y))
nd <- advb_nodes(d, "mml", points = 7L)
# M1：最後一塊只有一個單位
f1 <- advb_engine(lj, data, n, d, nd, chunk = 301L)$eval(par)$f
f2 <- tryCatch(advb_engine(lj, data, n, d, nd, chunk = 100L)$eval(par)$f, error = \(e) NA_real_)
el <- advb_nodes(d, "elbo", points = 5L)
emb <- list(m = torch_zeros(c(n, d), dtype = advb_dt), s = torch_zeros(c(n, d, d), dtype = advb_dt))
f3 <- advb_engine(lj, data, n, d, el, embed = "learned", chunk = 301L)$eval(par, emb)
f4 <- tryCatch(advb_engine(lj, data, n, d, el, embed = "learned", chunk = 100L)$eval(par, emb), error = \(e) list(f = NA_real_))
ok("M1 a last chunk of one unit: solved and learned", isTRUE(abs(f1 - f2) < 1e-8) && isTRUE(abs(f3$f - f4$f) < 1e-8) && max(abs(as.numeric(f3$g_emb$m) - as.numeric(f4$g_emb$m))) < 1e-10,
  sprintf("solved %.6f vs %.6f | learned %.6f vs %.6f", f1, f2, f3$f, f4$f))
# C2：遺漏值
y_na <- y
y_na[7, 3] <- NA
d_na <- list(y = torch_tensor(y_na * 1, dtype = advb_dt))
ok("C2 missing values in the data are refused by both engines and by the conversion", grepl("mask", err(advb_engine(lj, d_na, n, d, nd))) && grepl("mask", err(advb_engine_cpp(lj, d_na, d, nd, par))) &&
  grepl("mask", err(advb_t(y_na))))
# C3：看資料內容分支的 lj（遺漏編成 -9，前面的單位沒有遺漏）
y9 <- y
y9[200:260, 5] <- -9
d9 <- list(y = advb_t(y9))
lj_branch <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a - par$b
  ll <- dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)
  if (any(as.array(dat$y) < 0)) ll <- ll * (dat$y >= 0)$to(dtype = advb_dt)$unsqueeze(2L)
  ll$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
tp <- advb_tape_lj(lj_branch, par, d9, d)
ok("C3 a function that branches on the data is not replayed", identical(attr(tp, "backend"), "r") && grepl("branch", err(advb_engine_cpp(lj_branch, d9, d, nd, par))), attr(tp, "why"))
tp2 <- advb_tape_lj(lj, par, data, d)
ok("C3 an ordinary function is still replayed", identical(attr(tp2, "backend"), "lumos_tape"))
# C4：學的 embedding 沒有上界的組合
ok("C4 learned with Laplace, with M <= d, and with few sets of several nodes are refused",
  all(nzchar(c(err(advb_engine(lj, data, n, d, advb_nodes(d, "laplace"), embed = "learned")), err(advb_engine(lj, data, n, d, advb_nodes(d, "iwae", K = 1L, M = 2L), embed = "learned")),
    err(advb_engine(lj, data, n, d, advb_nodes(d, "iwae", K = 8L, M = 8L), embed = "learned")), err(advb_engine_cpp(lj, data, d, advb_nodes(d, "laplace"), par, embed = "learned"))))) &&
    !nzchar(err(advb_engine(lj, data, n, d, advb_nodes(d, "iwae", K = 1L, M = 3L), embed = "learned"))))
