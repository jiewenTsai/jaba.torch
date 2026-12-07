# 審查 F：比較 2000 × 20 兩次 ML 的逐次內層求解（max 阻尼 vs 逐元素阻尼）
a <- readRDS("ml_big_torch.rds")$jt_raw[[1]]
b <- readRDS("ml_big_torch_diag.rds")$jt_raw[[1]]
ia <- a$itrace
ib <- b$itrace
print(colnames(ia))
cat("rows", nrow(ia), nrow(ib), "\n")
same_par <- max(abs(ia[, -(1:3)] - ib[, -(1:3)]))
cat("max |外層點差| over all solves:", same_par, "\n")
d <- which(ia[, "steps"] != ib[, "steps"])
print(cbind(i = d, steps_max = ia[d, "steps"], steps_diag = ib[d, "steps"], ok_max = ia[d, "ok"], ok_diag = ib[d, "ok"], signif(ia[d, -(1:3), drop = FALSE], 4)))
cat("sum steps", sum(ia[, "steps"]), sum(ib[, "steps"]), "\n")
cat("steps table max:\n"); print(table(ia[, "steps"]))
cat("steps table diag:\n"); print(table(ib[, "steps"]))
cat("sec_fn", a$sec_fn, b$sec_fn, " sec_gr", a$sec_gr, b$sec_gr, "\n")
cat("n_hess", a$n_hess, b$n_hess, " n_newton", a$n_newton, b$n_newton, "\n")
# 逐次的 |g| 序列（失敗那一次）
seg <- function(g) {
  cut <- c(0, which(is.na(g)))
  lapply(seq_len(length(cut) - 1), \(s) g[(cut[s] + 1):(cut[s + 1] - 1)])
}
sa <- seg(a$gtrace)
sb <- seg(b$gtrace)
cat("n segs", length(sa), length(sb), "\n")
for (i in d) {
  cat("solve", i, "max: first 25 / last 5\n"); print(signif(head(sa[[i]], 25), 3)); print(signif(tail(sa[[i]], 5), 3))
  cat("solve", i, "diag:\n"); print(signif(sb[[i]], 3))
}
# 小資料原版 trace：600 步那幾次的 sigma 精確值
s <- readRDS("ml_small_torch_trace.rds")$jt_raw[[1]]$itrace
big <- which(s[, "steps"] > 10)
print(format(s[big, , drop = FALSE], digits = 4))
z <- s[s[, "steps"] <= 10, "steps"]
cat("small: n<=10", length(z), "mean", mean(z), "n zero", sum(z == 0), "mean excl 0", mean(z[z > 0]), "sum", sum(s[, "steps"]), "\n")
