# 任務 J：只有上界的外層參數，aghq_summary() 的分位數方向（讀碼推出可能顛倒，這裡用假的格點確認）
Sys.setenv(NOT_CRAN = "true")
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6",
  quiet = TRUE))
gh <- gh_rule(5)
u <- 0.3 + 0.5 * gh$nodes
skew <- 1 + 0.3 * gh$nodes
w <- gh$weights * skew / sum(gh$weights * skew)
quad <- list(nodesandweights = data.frame(theta1 = u, weights = w, logpost_normalized = 0))
optres <- list(mode = 0.3, hessian = matrix(4))
for (bd in list(c(-Inf, 0), c(0, Inf))) {
  tr <- outer_transform(bd[1], bd[2])
  s <- aghq_summary(quad, optres, tr, "v", k = 5, quantiles = "skew")
  cat(sprintf("lower %s upper %s: q025 %.4f  q500 %.4f  q975 %.4f  (q025 < q975: %s)\n", bd[1], bd[2], s$q025, s$q500,
    s$q975, s$q025 < s$q975))
}
