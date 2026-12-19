# 2026-12-18：報告與每個人的後驗，舊算法（lib35）和分塊算法（lib37）比較。用法：BN=<N> LIB=lib35 Rscript cmp.R <model>
.libPaths(c(file.path("<scratch>/os", Sys.getenv("LIB")), .libPaths()))
suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = as.integer(Sys.getenv("TH", "1")))
setwd("<scratch>/b6")
source("models.R")
mod <- commandArgs(TRUE)[1]
bn <- Sys.getenv("BN")
rss <- function() as.numeric(sub("\\D*(\\d+).*", "\\1", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1e6
d <- if (mod == "c") make_data_c() else make_data(mod)
dat <- d$dat
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
t0 <- proc.time()[[3]]
fit <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = model_inits(mod, dat)))
t_fit <- proc.time()[[3]] - t0
cat(sprintf("STEP fit %.1f s | peak %.2f GB | conv %s | engine %s\n", t_fit, rss(), fit$convergence, fit$objective$env$sead_state$engine %||% NA))
t0 <- proc.time()[[3]]
rep <- fit$objective$report(fit$par)
cat(sprintf("STEP report %.1f s | peak %.2f GB\n", proc.time()[[3]] - t0, rss()))
t0 <- proc.time()[[3]]
rf <- jaba_ranef(fit, tmc = TRUE, outer_uncertainty = TRUE)
cat(sprintf("STEP ranef %.1f s | peak %.2f GB\n", proc.time()[[3]] - t0, rss()))
saveRDS(list(par = fit$par, se = sqrt(diag(fit$vcov)), rep = rep[c("mode", "sd", "tmc_mean")], ranef = rf, summary = fit$summary),
  sprintf("<scratch>/prof/cmp_%s_%s_N%s.rds", Sys.getenv("LIB"), mod, bn))
