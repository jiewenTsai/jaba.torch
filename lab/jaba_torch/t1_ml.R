# T1：整個 jaba ML 配適（jaba(tppcm_random, method = "ml")，adaptive_ml() 原封不動），Laplace 層用 RTMB louis
# 或 torch 版。用法：Rscript t1_ml.R <engine: rtmb|torch> <NP> <NI> <chunks> <threads> <tag>
args <- commandArgs(trailingOnly = TRUE)
engine <- args[1]
Sys.setenv(NP = args[2], NI = args[3])
n_chunk <- as.integer(args[4])
n_threads <- as.integer(args[5])
tag <- args[6]
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(n_threads)
if (engine == "torch") {
  jt$jt_install()
  options(jt.enable = TRUE, jt.chunks = n_chunk, jt.strict = TRUE, jt.trace = Sys.getenv("JT_TRACE") == "1",
    jt.warm_h = Sys.getenv("JT_WARM_H", "0") == "1")
}
out <- list(tag = tag, engine = engine, n = c(n_person, n_item), chunks = n_chunk, threads = n_threads)
reset_hwm()
t0 <- proc.time()[[3]]
fit <- jaba(tppcm_random, data = dat, method = "ml")
out$sec_fit <- proc.time()[[3]] - t0
out$peak_fit_gb <- hwm_gb()
out$nll <- fit$nll
out$par <- coef(fit)
out$convergence <- fit$convergence
out$quad_check <- fit$quad_check
out$engine_seen <- fit$model$obj$jaba_louis$backend %||% "rtmb"
t0 <- proc.time()[[3]]
sm <- tryCatch(summary(fit), error = function(e) e)
out$sec_summary <- proc.time()[[3]] - t0
out$se <- if (inherits(sm, "error")) conditionMessage(sm) else tryCatch(sqrt(diag(vcov(fit))), error = function(e) NA)
out$peak_all_gb <- hwm_gb()
if (engine == "torch") {
  scal <- c("n_fn", "n_gr", "n_hess", "n_inner", "n_newton", "n_stall_stop", "sec_build", "sec_fn", "sec_gr")
  st <- lapply(jt$all_objs, \(o) unlist(mget(scal, envir = o$jt_stats)))
  out$jt_objs <- do.call(rbind, st)
  out$jt_raw <- lapply(jt$all_objs, \(o) as.list(o$jt_stats))
}
cat(sprintf("%s: ML %.1f s, nll %.10f, peak %.2f GB\n", tag, out$sec_fit, out$nll, out$peak_fit_gb))
str(out)
saveRDS(out, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/ml_%s.rds", tag))
