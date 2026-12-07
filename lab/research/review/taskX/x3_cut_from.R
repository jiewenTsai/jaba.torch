# 任務 U1：jaba 的 cut() 會不會讓預試群在作業題上的作答回流到 η_op（作業題參數）
# 最小例子：作業題 5 題；校準群 300 人只答作業題；預試群 300 人答作業題加 1 個預試題。
# 比較 cut 第一步的 η̂_op 和兩個直接估計：(i) 只用校準群、(ii) 用兩群的作業題作答。
# 任務 X 第 3 項：同 U1 的資料，改用分叉版（f67ae27、8d2cc90 之後）的 cut(from = y_op[cohort == 1])
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch",
  quiet = TRUE))
set.seed(7)
j_op <- 5
n_cal <- 300
n_pil <- 300
n <- n_cal + n_pil
a0 <- exp(rnorm(j_op, 0, 0.25))
d0 <- rnorm(j_op)
th <- rnorm(n)
grid_op <- expand.grid(person = seq_len(n), item = seq_len(j_op))
y_op <- rbinom(nrow(grid_op), 1, plogis(a0[grid_op$item] * th[grid_op$person] + d0[grid_op$item]))
pp <- n_cal + seq_len(n_pil)
y_pi <- rbinom(n_pil, 1, plogis(1.5 * th[pp] - 1))
dat_all <- list(cohort = ifelse(grid_op$person <= n_cal, 1L, 2L), y_op = y_op, person = grid_op$person, item = grid_op$item, y_pi = y_pi, pp = pp,
  n = n, j_op = j_op)

m_cut <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op) |> cut(se = "naive", from = y_op[cohort == 1])
  d ~ normal(0, 3, dim = j_op) |> cut(se = "naive", from = y_op[cohort == 1])
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
m_2pl <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op)
  d ~ normal(0, 3, dim = j_op)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
})
fit_cut <- suppressMessages(jaba(m_cut, data = dat_all, method = "ml"))
keep <- grid_op$person <= n_cal
dat_cal <- list(y_op = y_op[keep], person = grid_op$person[keep], item = grid_op$item[keep], n = n_cal, j_op = j_op)
dat_both <- list(y_op = y_op, person = grid_op$person, item = grid_op$item, n = n, j_op = j_op)
fit_cal <- suppressMessages(jaba(m_2pl, data = dat_cal, method = "ml"))
fit_both <- suppressMessages(jaba(m_2pl, data = dat_both, method = "ml"))
pick <- function(p) p[grepl("^(a|d)(\\[|$)", names(p))]
psi_cut <- pick(fit_cut$modular$stage1$par)
cat("names in cut fit:", paste(names(fit_cut), collapse = " "), "\n")
res <- rbind(cut = psi_cut, cal_only = pick(fit_cal$par), both = pick(fit_both$par))
print(round(res, 6))
cat("max |cut - cal_only| =", max(abs(res["cut", ] - res["cal_only", ])),
  "  max |cut - both| =", max(abs(res["cut", ] - res["both", ])), "\n")
cat("stage1 nll", sprintf("%.12f", fit_cut$modular$stage1$nll), " cal-only nll", sprintf("%.12f", fit_cal$nll), "\n")
# 第二步：(aj, dj) 和「只用預試群、η 固定在 cut 第一步的值」的手寫估計比（獨立的第二步）
m_pil <- jaba_model({
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a_fix[item] * theta[person] + d_fix[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
kp <- grid_op$person > n_cal
v1 <- fit_cut$modular$stage1
ad <- coef(v1)
cat("stage1 coef names:", paste(names(ad), collapse = " "), "\n")
dat_pil <- list(y_op = y_op[kp], person = grid_op$person[kp] - n_cal, item = grid_op$item[kp], y_pi = y_pi,
  pp = seq_len(n_pil), n = n_pil, j_op = j_op, a_fix = unname(exp(ad[grepl("^log\\(a\\[", names(ad))])),
  d_fix = unname(ad[grepl("^d\\[", names(ad))]))
fit_pil <- suppressMessages(jaba(m_pil, data = dat_pil, method = "ml"))
b_cut <- coef(fit_cut)[c("log(aj)", "dj")]
b_pil <- coef(fit_pil)[c("log(aj)", "dj")]
print(rbind(cut_stage2 = b_cut, pilot_only = b_pil), digits = 12)
cat("max |stage2 - pilot only| =", max(abs(b_cut - b_pil)), "\n")
print(fit_cut)
saveRDS(list(res = res, b = rbind(b_cut, b_pil)), "taskX/x3_cut_from.rds")
