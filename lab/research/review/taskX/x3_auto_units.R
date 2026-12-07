# 任務 X 第 3 項：se = "auto" 用 cut_unit_map() 的 n2 選 SE。寫了 from 時，n2 也算進只在模組 1 有資料的校準群單位，
# 而它們對第二步參數沒有分數。預試群只有 15 人時，auto 會選哪一種？
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch", quiet = TRUE))
set.seed(7)
j_op <- 5
n_cal <- 300
n_pil <- 15
n <- n_cal + n_pil
a0 <- exp(rnorm(j_op, 0, 0.25))
d0 <- rnorm(j_op)
th <- rnorm(n)
grid_op <- expand.grid(person = seq_len(n), item = seq_len(j_op))
y_op <- rbinom(nrow(grid_op), 1, plogis(a0[grid_op$item] * th[grid_op$person] + d0[grid_op$item]))
pp <- n_cal + seq_len(n_pil)
y_pi <- rbinom(n_pil, 1, plogis(1.5 * th[pp] - 1))
dat <- list(cohort = ifelse(grid_op$person <= n_cal, 1L, 2L), y_op = y_op, person = grid_op$person,
  item = grid_op$item, y_pi = y_pi, pp = pp, n = n, j_op = j_op)
m <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op) |> cut(from = y_op[cohort == 1])
  d ~ normal(0, 3, dim = j_op) |> cut(from = y_op[cohort == 1])
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
f <- suppressMessages(jaba(m, data = dat, method = "ml"))
cat("se chosen:", f$modular$se, "\n")
cat("reason:", f$modular$se_auto$reason %||% "(none)", "\n")
print(f)
