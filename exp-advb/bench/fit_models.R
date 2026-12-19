# 新引擎跑基準模式。用法：BN=<N> Rscript bench/fit_models.R <model> <threads> <有 lumos 副本的 library> <輸出資料夾>
args <- commandArgs(TRUE)
.libPaths(c(args[3], .libPaths()))
source("R/engine.R")
source("R/cpp.R")
source("R/post.R")
source("from-sead/scripts/bench_models.R")
source("bench/models.R")
torch_set_num_threads(1L)
mod <- args[1]
threads <- as.integer(args[2])
rss <- function(key = "VmRSS") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
t0 <- proc.time()[[3]]
m <- advb_model(mod, make_data(mod)$dat)
nodes <- advb_nodes(m$d, "mml", points = m$points)
Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
eng <- advb_engine_cpp(m$lj, m$data, m$d, nodes, m$par, psi = m$psi, chunk = 2000L, prior = m$prior, threads = threads)
fit <- advb_optim_cpp(eng, m$par)
t_fit <- proc.time()[[3]] - t0
Sys.unsetenv("LUMOS_UM_ROWS_INFO")
th <- setdiff(names(m$par), m$psi)
s <- advb_psi_se(eng, fit$par, th, m$psi)
t_se <- proc.time()[[3]] - t0 - t_fit
u <- advb_units_total(m$lj, s$par, m$data, m$d, nodes, s$vcov, c(th, m$psi))
t_all <- proc.time()[[3]] - t0
cat(sprintf("NEW %s N %s | threads %d | fit %.1f s (%d evals) | se %.1f s | units %.1f s | total %.1f s | conv %d | obj %.4f | peak %.3f GB\n", mod, Sys.getenv("BN"), threads, t_fit,
  fit$counts[[1]], t_se, t_all - t_fit - t_se, t_all, fit$convergence, fit$value, rss("VmHWM")))
saveRDS(list(par = lapply(s$par, \(t) as.array(t)), th = th, psi = m$psi, se_th = s$se_th, se_psi = s$se_psi, value = fit$value, t_fit = t_fit, t_all = t_all,
  unit_mean = as.matrix(u$mean), unit_sd = as.matrix(u$sd)), file.path(args[4], sprintf("new_%s_N%s_t%d.rds", mod, Sys.getenv("BN"), threads)))
