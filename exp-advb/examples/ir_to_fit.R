# 從 jaba 語法（IR）到計算的一個例子：2PL，N 500，15 題
# 用法（在 exp-advb 資料夾）：Rscript examples/ir_to_fit.R <有 lumos 副本的 library> <有 jaba.torch 的 library>
a <- commandArgs(TRUE)
.libPaths(c(a[1], a[2], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "iwvi", "flow", "gen")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)

# 0 資料
set.seed(1)
N <- 500L
J <- 15L
a_true <- exp(rnorm(J, 0, 0.3))
b_true <- rnorm(J)
g <- expand.grid(person = seq_len(N), item = seq_len(J))
dat <- list(y = rbinom(nrow(g), 1, plogis(a_true[g$item] * rnorm(N)[g$person] - b_true[g$item])), person = g$person, item = g$item, N = N, J = J)

# 1 jaba 語法。integrate() 標出每個人的潛在變項（embedding），laplace() 標出 ψ 層
model <- jaba({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 3, dim = J) |> laplace()
  theta ~ normal(0, 1, dim = N) |> integrate(points = 10)
  y ~ bernoulli(logit = a[item] * theta[person] - b[item])
})

# 2 IR → 模式函數。m$lj(par, u, dat)：u 是 [n, S, d]，回傳 [n, S] 的對數聯合密度
m <- advb_from_jaba(model, dat)
cat("---- 2 產生器的輸出\n")
cat("元件：", paste(names(m), collapse = ", "), "\n")
cat("參數：", paste(sprintf("%s[%s]", names(m$par), vapply(m$par, \(t) paste(t$shape, collapse = "x"), "")), collapse = ", "), "\n")
cat("psi 層：", paste(m$psi, collapse = ", "), "| 每人維度 d：", m$d, "| 求積點：", m$points, "\n")
cat("資料：", paste(sprintf("%s[%s]", names(m$data), vapply(m$data, \(t) paste(t$shape, collapse = "x"), "")), collapse = ", "), "\n")
u <- torch_randn(c(3L, 4L, m$d), dtype = torch_float64())
out <- m$lj(m$par, u, lapply(m$data, \(t) t[1:3, ..]))
cat("lj：3 個人、4 個節點 → [", paste(out$shape, collapse = " x "), "]\n")

# 3 流程層：解的 embedding + MML（SEAD）
t0 <- proc.time()[[3]]
fit <- m |> advb_setup(embedding = "solved", objective = "mml") |> advb_fit(se = TRUE, units = TRUE)
cat(sprintf("---- 3 解的 + MML | 後端 %s | 目標值 %.4f | %.1f 秒\n", fit$backend, fit$value, proc.time()[[3]] - t0))
print(head(advb_report(fit), 6), digits = 4)
cat("每個人的後驗（前 3 人）平均：", sprintf("%.3f", as.numeric(fit$units$mean)[1:3]), "| 標準差：", sprintf("%.3f", as.numeric(fit$units$sd)[1:3]), "\n")

# 4 同一個模式換估計法：學的 embedding + K 16（IWVI），之後往 MLE 走一步。學的 embedding 不能配 ψ 層，所以 b 改成固定參數
model2 <- jaba({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = N) |> integrate(points = 10)
  y ~ bernoulli(logit = a[item] * theta[person] - b[item])
})
m2 <- advb_from_jaba(model2, dat)
for (cmb in list(list("solved", "mml", NULL), list("solved", "laplace", NULL), list("learned", "elbo", NULL), list("learned", "iwae", 16L))) {
  t0 <- proc.time()[[3]]
  f <- suppressWarnings(m2 |> advb_setup(embedding = cmb[[1]], objective = cmb[[2]], K = cmb[[3]]) |> advb_fit(se = TRUE))
  cat(sprintf("---- 4 %-7s + %-7s%s | 後端 %s | 標準誤的算法：%s | a[1] %.4f (%.4f) | b[1] %.4f (%.4f) | %.1f 秒\n", cmb[[1]], cmb[[2]], if (is.null(cmb[[3]])) "" else " K 16",
    f$backend, f$records$se_kind %||% "inverse Hessian", exp(as.numeric(f$par$a)[1]), f$se[1] * exp(as.numeric(f$par$a)[1]), as.numeric(f$par$b)[1], f$se[J + 1L], proc.time()[[3]] - t0))
}
