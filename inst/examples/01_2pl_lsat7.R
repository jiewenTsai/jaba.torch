# 2PL：θ 用適應性求積（quadrature()）積掉，題目參數用解的 MML（jaba.torch v0.4.x）
# 資料用模擬的 1,000 人 × 5 題（形狀同 LSAT7），不需要 mirt
library(jaba.torch)
set.seed(7)
n_person <- 1000
n_item <- 5
a_true <- c(0.8, 0.9, 1.5, 1.1, 0.7)
b_true <- c(-1.9, -0.6, -1.0, -1.9, -2.5)
theta_true <- rnorm(n_person)
y <- matrix(rbinom(n_person * n_item, 1, plogis(outer(theta_true, a_true) - matrix(a_true * b_true, n_person, n_item, byrow = TRUE))),
  n_person)
dat <- list(y = as.vector(y), person = rep(seq_len(n_person), n_item), item = rep(seq_len(n_item), each = n_person),
  n_person = n_person, n_item = n_item)
model <- jaba_model({
  a ~ lognormal(0, 1, dim = n_item)
  b ~ normal(0, 2, dim = n_item)
  theta ~ normal(0, 1, dim = n_person) |> quadrature()
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
})
fit <- jaba_fit(model, dat, method = "mml", units = TRUE)
fit
jaba_report(fit)
c(logLik = as.numeric(logLik(fit)), BIC = BIC(fit), nobs = nobs(fit))
# 第 3 題鑑別度的剖面概似區間（自然尺度；格點要蓋過 95% 的界限，所以取 ±3 SE）
pr <- jaba_profile(fit, "a", index = 3, span = 3, n_points = 9)
unlist(pr[c("estimate", "lower", "upper")])
# 每個人 θ 的後驗平均與標準差（含參數不確定性）
head(cbind(mean = as.numeric(jaba_ranef(fit)$mean), sd = as.numeric(jaba_ranef(fit)$sd)))
