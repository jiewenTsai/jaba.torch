# 任務 Y（研究組 audit_X §3.2，x3_auto_units 的情形）：u1 的資料，校準 300 人、預試 15 人，cut(from =) 沒寫 se。
# 預期：auto 只數第二步有分數的 15 個單位 → 兩步修正；print 印出沒有資料的單位數。
# 用法：bash run.sh u1_from_auto.R（JABA_SRC：分叉版）
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
set.seed(7)
j_op <- 5
n_cal <- 300
n_pil <- 15
n <- n_cal + n_pil
a0 <- exp(rnorm(j_op, 0, 0.25))
d0 <- rnorm(j_op)
th <- rnorm(n)
g <- expand.grid(person = seq_len(n), item = seq_len(j_op))
y_op <- rbinom(nrow(g), 1, plogis(a0[g$item] * th[g$person] + d0[g$item]))
pp <- n_cal + seq_len(n_pil)
dat <- list(y_op = y_op, person = g$person, item = g$item, y_pi = rbinom(n_pil, 1, plogis(1.5 * th[pp] - 1)), pp = pp,
  n = n, j_op = j_op, cohort = ifelse(g$person <= n_cal, 1, 2))
m <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op) |> cut(from = y_op[cohort == 1])
  d ~ normal(0, 3, dim = j_op) |> cut()
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
fit <- suppressMessages(jaba(m, data = dat, method = "ml"))
cat("se chosen:", fit$modular$se, " n_unit:", fit$modular$se_auto$n_unit, " n_unit_all:", fit$modular$se_auto$n_unit_all, "\n")
print(fit)
