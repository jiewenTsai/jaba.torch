# 審查 F 題 2 補充：找 diag 比 max 差的情況
# E：大尺度座標是凸的（常態先驗 1e4、不在邊界），非凸只在小尺度座標（Cauchy，起點遠）
#    diag 對小尺度方向幾乎不阻尼 → 二次近似最差的方向步子最大
# F：同 C，但起點離眾數近（0.3 個 SD）：檢查逐元素縮放在「好的」情況有沒有退步
# G：Cauchy 迴歸 + 一個近乎不可辨識的方向（兩欄幾乎共線、尺度差 1e3）
source_lines <- readLines("marq_exp.R")
eval(parse(text = source_lines[seq_len(grep("^# 四種情境", source_lines) - 1)]))
gen2 <- function(scn, seed, k = 8, n = 60) {
  set.seed(seed)
  x <- matrix(rnorm(n * k), n, k)
  prec <- rep(1, k)
  sc <- 1
  if (scn == "E") {
    prec[1:4] <- 1e4
    x[, 1:4] <- x[, 1:4] * 0.01
  }
  if (scn == "F") x <- sweep(x, 2, 10^runif(k, 0, 3), `*`)
  if (scn == "G") {
    x[, 2] <- (x[, 1] + 1e-3 * x[, 2]) * 1e3
  }
  psi_true <- rnorm(k) / sqrt(pmax(colSums(x^2) / n, 1))
  y <- as.vector(x %*% psi_true) + rt(n, df = 1)
  spread <- if (scn == "F") 0.3 else 5
  psi0 <- psi_true + rnorm(k) * spread / sqrt(pmax(colSums(x^2) / n, 1e-12))
  list(prob = make_cauchy(x, y, prec), psi0 = psi0)
}
grid <- expand_grid(scn = c("E", "F", "G"), seed = 1:100, ridge = c("max", "diag", "max_abs"))
res <- pmap(grid, \(scn, seed, ridge) {
  g <- gen2(scn, seed)
  out <- inner_newton(g$prob, g$psi0, ridge)
  tibble(scn = scn, seed = seed, ridge = ridge, ok = out$ok, why = out$why, j = out$j,
    steps = out$cnt[["steps"]], n_grad = out$cnt[["n_grad"]], n_hess = out$cnt[["n_hess"]])
}) |> list_rbind()
best <- res |> group_by(scn, seed) |> mutate(j_gap = j - min(j)) |> ungroup()
print(as.data.frame(best |> group_by(scn, ridge) |>
  summarise(fail = sum(!ok), steps_med = median(steps), steps_p90 = quantile(steps, 0.9),
    grad_med = median(n_grad), grad_p90 = quantile(n_grad, 0.9), worse_j = sum(j_gap > 1e-6), .groups = "drop")))
pair <- res |> select(scn, seed, ridge, n_grad, ok) |> pivot_wider(names_from = ridge, values_from = c(n_grad, ok))
print(pair |> group_by(scn) |> summarise(n_diag_worse = sum(ok_diag & ok_max & n_grad_diag > 1.5 * n_grad_max),
  n_max_worse = sum(ok_diag & ok_max & n_grad_max > 1.5 * n_grad_diag),
  max_ratio_diag_over_max = max(n_grad_diag / n_grad_max), .groups = "drop"))
# 第一輪 B、D 中 diag 較差的個案的幅度
r1 <- readRDS("marq_exp.rds") |> select(scn, seed, ridge, n_grad) |> pivot_wider(names_from = ridge, values_from = n_grad)
print(r1 |> group_by(scn) |> summarise(max_ratio_diag_over_max = max(diag / max), med_ratio = median(diag / max)))
