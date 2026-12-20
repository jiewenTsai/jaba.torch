# Seeds（BUGS Vol. I）：logistic 隨機截距。外層 5 個參數（α0、α1、α2、α12、σ），板子效果 b 用 laplace() 積掉
# 貝氏：MAP（含先驗與 Jacobian）→ 以 MAP 的共變數當預條件跑 ChEES-HMC（jaba_draws()），兩者對照（jaba.torch v0.4.x）
library(jaba.torch)
seeds <- list(
  r = c(10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3),
  n = c(39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7),
  x1 = c(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
  x2 = c(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1),
  n_plate = 21
)
model <- jaba_model({
  alpha0 ~ normal(0, 10)
  alpha1 ~ normal(0, 10)
  alpha2 ~ normal(0, 10)
  alpha12 ~ normal(0, 10)
  sigma ~ half_normal(1)
  b ~ normal(0, sigma, dim = n_plate) |> laplace()
  r ~ binomial(n, logit = alpha0 + alpha1 * x1 + alpha2 * x2 + alpha12 * x1 * x2 + b[plate], observed = TRUE)
})
seeds$plate <- seq_len(seeds$n_plate)
fit_map <- jaba_fit(model, seeds, method = "map")
rep_map <- jaba_report(fit_map)
draws <- jaba_draws(fit_map, n_chains = 4, n_warmup = 100, n_samples = 150, seed = 1)
draws
outer <- rep_map$layer == "outer"
cmp <- merge(rep_map[outer, c("par", "estimate", "se")], summary(draws)[, c("par", "mean", "sd", "rhat", "ess")], by = "par",
  sort = FALSE)
print(cmp, digits = 3)
