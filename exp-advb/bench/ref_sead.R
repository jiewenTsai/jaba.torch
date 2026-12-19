# 對照組：現有新架構（jaba.torch 的 sead = TRUE，lib37），method = "ml"（不含外層先驗與 Jacobian）
# 用法：BN=<N> Rscript bench/ref_sead.R <model> <library> <輸出資料夾>
args <- commandArgs(TRUE)
.libPaths(c(args[2], .libPaths()))
suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
source("from-sead/scripts/bench_models.R")
mod <- args[1]
t0 <- proc.time()[[3]]
dat <- make_data(mod)$dat
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
fit <- suppressWarnings(jaba_fit(m, dat, method = "ml", inits = model_inits(mod, dat)))
t_fit <- proc.time()[[3]] - t0
rss <- as.numeric(sub("\\D+(\\d+).*", "\\1", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1024^2
cat(sprintf("REF %s N %s | fit %.1f s | conv %s | peak %.3f GB\n", mod, Sys.getenv("BN"), t_fit, fit$convergence, rss))
saveRDS(list(par = fit$par, se = tryCatch(sqrt(diag(fit$vcov)), error = \(e) NULL), par_psi = fit$par_psi, nll = fit$nll, log_ml = fit$log_ml,
  summary_orig = fit$summary_orig, t_fit = t_fit, conv = fit$convergence, peak = rss, evaluations = fit$evaluations),
  file.path(args[3], sprintf("ref_%s_N%s.rds", mod, Sys.getenv("BN"))))
