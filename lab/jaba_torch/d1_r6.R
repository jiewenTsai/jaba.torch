# D1 R6：§0.2 的 TMB 基準（d1_tmb_base.R）同一份程式碼，只多 control$laplace_engine。兩因素 SEM（g238 的模式
# 拿掉 cut，純 Laplace，每人 2 維一塊），模擬資料 N 人 × 6 題。記 ML 時間、SE 時間、峰值記憶體、nll、閘門。
# 用法：JABA_SRC=<jaba.torch> taskset -c 8 bash run.sh d1_r6.R <N> <tmb|torch>
n <- as.integer(commandArgs(trailingOnly = TRUE)[1])
engine <- commandArgs(trailingOnly = TRUE)[2]
# 任務 Z1：第 3 個引數是 torch 的批數（省略 = 套件預設）
chunks_arg <- commandArgs(trailingOnly = TRUE)[3]
ctrl_torch <- if (!is.na(chunks_arg)) list(chunks = as.integer(chunks_arg))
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
if (engine == "torch") torch::torch_set_num_threads(1L)
fit <- jaba_ml(b, control = c(list(laplace_engine = engine), if (!is.null(ctrl_torch)) list(torch = ctrl_torch)))
sec_ml <- proc.time()[["elapsed"]] - t0
t0 <- proc.time()[["elapsed"]]
se <- sqrt(diag(vcov(fit)))
sec_se <- proc.time()[["elapsed"]] - t0
p <- fit$par
t0 <- proc.time()[["elapsed"]]
obj <- fit$model$obj
for (i in 1:5) {
  obj$fn(p + 0.001 * i)
  obj$gr(p + 0.001 * i)
}
sec_fg <- (proc.time()[["elapsed"]] - t0) / 5
cat(sprintf("engine %s chunks %s ", fit$laplace_engine, if (is.na(chunks_arg)) "default" else chunks_arg))
cat(sprintf("N %d build %.2f s ML %.2f s SE %.2f s fn+gr %.4f s peak %.3f GB nll %.10f conv %d decrement %.2e n_eval %s\n",
  n, sec_build, sec_ml, sec_se, sec_fg, status_kb("VmHWM") / 1e6, fit$nll, fit$convergence,
  fit$opt$newton_decrement %||% NA, paste(fit$opt$evaluations, collapse = "/")))
cat(sprintf("gate %s nu %.2e moved %s; SE head %s\n", mode_gate(fit$opt$polish), fit$opt$polish$nu, fit$opt$polish$moved,
  paste(sprintf("%.10f", head(se, 4)), collapse = " ")))
if (engine == "torch") {
  it <- do.call(rbind, fit$model$obj$torch_stats$itrace)
  cat(sprintf("inner solves %d, steps mean %.2f max %d, floor stops %d\n", nrow(it), mean(it[, "steps"]), max(it[, "steps"]),
    sum(it[, "n_floor"])))
}
saveRDS(list(n = n, engine = engine, nll = fit$nll, par = fit$par, se = se, sec_ml = sec_ml, sec_se = sec_se,
  sec_fg = sec_fg, peak_gb = status_kb("VmHWM") / 1e6), sprintf("d1_r6_%s_%d%s.rds", engine, n, if (is.na(chunks_arg)) "" else paste0("_c", chunks_arg)))
