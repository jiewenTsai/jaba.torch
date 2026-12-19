# 節點固定、逐列的外層 Hessian（lumos 副本的 "hess_fixed" 模式）與流程層的 hessian = "fixed" 選項
# 用法（在 exp-advb 資料夾）：Rscript tests/check_hess_fixed.R <有 hess_fixed 模式的 lumos 副本的 library>
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
source("bench/models.R")
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
se <- \(H) sqrt(diag(solve(H)))
# a) 五個基準模式，全部參數放外層，格點：逐列算法都用得上（lumos 內建的比對通過），標準誤和一般算法差不到 1%
Sys.setenv(BN = "300")
for (mod in c("rasch", "twopl", "grm", "a", "b")) {
  m <- advb_model(mod, make_data(mod)$dat)
  eng <- advb_engine_cpp(m$lj, m$data, m$d, advb_nodes(m$d, "mml", points = m$points), m$par, chunk = 100L, prior = m$prior, threads = 2L)
  fit <- advb_optim_cpp(eng, m$par)
  H <- as.matrix(eng$hess(fit$par))
  Hf <- as.matrix(eng$hess(fit$par, fixed = TRUE))
  # 退回一般算法時兩者完全相同，所以「有差但很小」表示逐列算法真的用上了（C++ 的訊息印在 stderr，這裡抓不到）
  used <- max(abs(Hf - H)) > 0
  d <- max(abs(se(Hf) / se(H) - 1))
  ok(sprintf("a) %s: the fixed-node Hessian is in use and its standard errors are within 1%% of the general ones", mod), used && d < 0.01 && d > 0, sprintf("in use %s | max rel diff %.2e", used, d))
}
# b) 流程層：4 維，hessian = "fixed" 對預設。估計值相同，標準誤差不到 3%，記錄寫明用了哪個算法
set.seed(1)
d <- 4L
n <- 500L
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.8)), 2, rnorm(j)))), n)
load <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
model <- list(d = d, par = list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j))), data = list(y = advb_t(y)),
  lj = function(par, u, dat) {
    eta <- torch_matmul(u, load$t()) * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
  })
now <- function() proc.time()[[3]]
t0 <- now()
f0 <- model |> advb_setup(hessian = "exact") |> advb_fit(se = TRUE)
t1 <- now()
f1 <- model |> advb_setup() |> advb_fit(se = TRUE)
t2 <- now()
s0 <- sqrt(diag(f0$vcov))
s1 <- sqrt(diag(f1$vcov))
ok("b) flow: default \"auto\" uses \"fixed\" at K >= 256, hessian = \"exact\" records \"exact\"", identical(f1$records$hessian, "fixed") && identical(f0$records$hessian, "exact"))
ok("b) flow: same estimates, standard errors within 3%", max(abs(advb_pack(f0$par) - advb_pack(f1$par))) < 1e-10 && max(abs(s1 / s0 - 1)) < 0.03,
  sprintf("se max rel diff %.4f | %.1f s against %.1f s", max(abs(s1 / s0 - 1)), t2 - t1, t1 - t0))
# c) 有 ψ 層時這個選項沒有作用，結果和預設相同
m <- advb_model("twopl", make_data("twopl")$dat)
g0 <- m |> advb_setup() |> advb_fit(se = TRUE)
g1 <- m |> advb_setup(hessian = "fixed") |> advb_fit(se = TRUE)
ok("c) with a psi layer the option changes nothing", isTRUE(all.equal(g0$vcov, g1$vcov)) && is.null(g1$records$hessian))
# d) 離 MLE 很遠的點（一題的鑑別度是 exp(2.5)，導數在尾端相消到只剩 1e-11）：逐列算法仍然用得上，而且引擎回報用了幾塊（實驗記錄 TE315）
local({
  set.seed(3)
  d <- 4L
  n <- 300L
  j <- 5L * d
  dim_of <- rep(seq_len(d), each = 5L)
  y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.8)), 2, rnorm(j)))), n)
  load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
  lj <- function(par, u, dat) {
    eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
  }
  nd <- advb_nodes(d, "iwae", K = 256L, M = 1L, seed = 1L, per_unit = n, kind = "halton")
  nd$objective <- "mml"
  par <- list(a = advb_t(c(2.5, rep(0, j - 1L))), b = advb_t(c(4, rep(0, j - 1L))))
  eng <- advb_engine_cpp(lj, list(y = advb_t(y)), d, nd, par, chunk = 100L, threads = 2L)
  H <- as.matrix(eng$hess(par))
  Hf <- as.matrix(eng$hess(par, fixed = TRUE))
  u <- eng$hess_used()
  # 這一點不是 MLE，節點又少，兩種算法本來就差得多（這裡約一成）。逐列算法對不對由 lumos 內建的逐元素比對把關
  ok("d) far from the MLE: every chunk holds the nodes fixed, and the engine says how many did", length(u) == 2L && u[1L] == u[2L] && u[2L] == 3 && max(abs(Hf - H)) > 0,
    sprintf("chunks %s | max abs diff %.3g against max %.3g", paste(u, collapse = " of "), max(abs(Hf - H)), max(abs(H))))
})
