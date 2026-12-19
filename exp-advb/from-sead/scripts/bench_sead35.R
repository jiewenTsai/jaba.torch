# TE172 基準：SEAD 主線（map + SE + jaba_ranef sigma 點），單執行緒。用法：BN=<N> Rscript sead.R <model>
.libPaths(c("<scratch>/os/lib35", .libPaths())); suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
KIND <- Sys.getenv("KIND", "sead"); if (KIND != "sead") options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = if (KIND == "seadad6") 6L else 1L)
setwd("<scratch>/b6"); source("models.R")
MOD <- commandArgs(TRUE)[1]; BN <- Sys.getenv("BN")
t0 <- proc.time()[[3]]
D <- if (MOD == "c") make_data_c() else make_data(MOD); dat <- D$dat
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[MOD]], sprintf("|> integrate(points = %d)", theta_points[[MOD]]), "|> laplace()"))))
fit <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = model_inits(MOD, dat)))
t_fit <- proc.time()[[3]] - t0
rf <- jaba_ranef(fit, tmc = TRUE, outer_uncertainty = TRUE)
el <- proc.time()[[3]] - t0
cat(sprintf("RESULT %s %s N %s | fit %.1f | total %.1f s | conv %s\n", KIND, MOD, BN, t_fit, el, fit$convergence))
saveRDS(list(par = fit$par, se = sqrt(diag(fit$vcov)), summary = fit$summary, ranef = rf, time = el, t_fit = t_fit, conv = fit$convergence),
  sprintf("<scratch>/bench/out35/%s_%s_N%s.rds", KIND, MOD, BN))
