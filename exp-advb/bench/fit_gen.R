# 產生的模式函數（R/gen.R）跑基準模式：建立、擬合、標準誤、每個人的後驗
# 用法：BN=<N> Rscript bench/fit_gen.R <model> <threads> <有 lumos 副本的 library> <有 jaba.torch 的 library> <輸出資料夾>
args <- commandArgs(TRUE)
.libPaths(c(args[3], args[4], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "cpp", "post", "gen")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
torch_set_num_threads(1L)
mod <- args[1]
threads <- as.integer(args[2])
rss <- function(key = "VmRSS") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
dat <- make_data(mod)$dat
t0 <- proc.time()[[3]]
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
m <- advb_from_jaba(jm, dat, inits = model_inits(mod, dat))
if (!advb_gen_ok(m)) stop("generator refused: ", attr(m, "why"))
t_build <- proc.time()[[3]] - t0
nodes <- advb_nodes(m$d, "mml", points = m$points)
Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
eng <- advb_engine_cpp(m$lj, m$data, m$d, nodes, m$par, psi = m$psi, chunk = 2000L, prior = m$prior, threads = threads)
fit <- advb_optim_cpp(eng, m$par)
t_fit <- proc.time()[[3]] - t0 - t_build
Sys.unsetenv("LUMOS_UM_ROWS_INFO")
th <- setdiff(names(m$par), m$psi)
s <- advb_psi_se(eng, fit$par, th, m$psi)
t_se <- proc.time()[[3]] - t0 - t_build - t_fit
u <- advb_units_total(m$lj, s$par, m$data, m$d, nodes, s$vcov, c(th, m$psi))
t_all <- proc.time()[[3]] - t0
cat(sprintf("GEN %s N %s | threads %d | build %.1f s | fit %.1f s (%d evals) | se %.1f s | units %.1f s | total %.1f s | conv %d | obj %.4f | peak %.3f GB\n", mod, Sys.getenv("BN"), threads,
  t_build, t_fit, fit$counts[[1]], t_se, t_all - t_build - t_fit - t_se, t_all, fit$convergence, fit$value, rss("VmHWM")))
ref <- readRDS(sprintf("out/ref_%s_N%s.rds", mod, Sys.getenv("BN")))
est <- unlist(lapply(th, \(nm) as.numeric(s$par[[nm]])))
k <- min(length(est), length(ref$par))
cat(sprintf("    vs existing architecture: nll diff %.2e | outer max diff %.5f SE | max rel SE diff %.4f (outer, %d parameters)\n", abs(fit$value - ref$nll),
  max(abs(est[seq_len(k)] - ref$par[seq_len(k)]) / ref$se[seq_len(k)]), max(abs(s$se_th[seq_len(k)] / ref$se[seq_len(k)] - 1)), k))
saveRDS(list(par = lapply(s$par, \(t) as.array(t)), th = th, psi = m$psi, se_th = s$se_th, se_psi = s$se_psi, value = fit$value, t_build = t_build, t_fit = t_fit, t_all = t_all,
  unit_mean = as.matrix(u$mean), unit_sd = as.matrix(u$sd)), file.path(args[5], sprintf("gen_%s_N%s_t%d.rds", mod, Sys.getenv("BN"), threads)))
