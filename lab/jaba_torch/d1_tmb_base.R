# TD-R：D1 預測用的 TMB 基準（跑 torch 之前）。兩因素 SEM（g238 的模式拿掉 cut，純 Laplace，每人 2 維一塊），
# 模擬資料 N 人 × 6 題，jaba(method = "ml") 走 TMB。記 ML 時間、SE 時間、峰值記憶體、nll、conv、Newton decrement。
# 用法：JABA_SRC=<jaba.torch> bash run.sh d1_tmb_base.R <N>
n <- as.integer(commandArgs(trailingOnly = TRUE)[1])
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
status_kb <- function(key) as.numeric(gsub("[^0-9]", "", grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)))
set.seed(20261207)
lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
nu <- c(0, 0.2, -0.1, 0.1, 0, 0.3)
sig <- c(0.6, 0.7, 0.5, 0.6, 0.8, 0.5)
f1 <- c(1, 1, 1, 0, 0, 0)
eta1 <- rnorm(n)
eta2 <- 0.4 * eta1 + rnorm(n)
ind <- rep(1:6, each = n)
person <- rep(seq_len(n), 6)
y <- nu[ind] + lam[ind] * (f1[ind] * eta1[person] + (1 - f1[ind]) * eta2[person]) + rnorm(6 * n, 0, sig[ind])
dat <- list(y = y, person = person, ind = ind, f1 = f1, f2 = 1 - f1, n = n, n_ind = 6)
m <- jaba_model({
  nu ~ normal(0, 10, dim = n_ind)
  lambda ~ normal(0, 10, dim = n_ind)
  sigma ~ half_normal(10, dim = n_ind)
  beta ~ normal(0, 10)
  eta1 ~ normal(0, 1, dim = n) |> laplace()
  eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
  y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
})
gc()
writeLines("5", "/proc/self/clear_refs")
t0 <- proc.time()[["elapsed"]]
b <- jaba(m, data = dat)
sec_build <- proc.time()[["elapsed"]] - t0
t0 <- proc.time()[["elapsed"]]
fit <- jaba_ml(b)
sec_ml <- proc.time()[["elapsed"]] - t0
t0 <- proc.time()[["elapsed"]]
se <- sqrt(diag(vcov(fit)))
sec_se <- proc.time()[["elapsed"]] - t0
p <- fit$par
t0 <- proc.time()[["elapsed"]]
for (i in 1:5) {
  b$obj$fn(p + 0.001 * i)
  b$obj$gr(p + 0.001 * i)
}
sec_fg <- (proc.time()[["elapsed"]] - t0) / 5
cat(sprintf("N %d build %.2f s ML %.2f s SE %.2f s fn+gr %.4f s peak %.3f GB nll %.10f conv %d decrement %.2e n_eval %s\n",
  n, sec_build, sec_ml, sec_se, sec_fg, status_kb("VmHWM") / 1e6, fit$nll, fit$convergence,
  fit$opt$newton_decrement %||% NA, paste(fit$opt$evaluations, collapse = "/")))
