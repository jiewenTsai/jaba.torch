# 2000 × 20 的 ML 裡，sigma_b = 1e-8 那次內層求解走滿 200 步沒停（ml_big_torch 的第 17 次求解）。
# 重現：先在前一個外層點求解（暖啟動），再到 sigma_b = 1e-8 的點，逐步印 |g|、dec、J、tau。
# 用法：Rscript dbg_stall.R <torch|rtmb>
engine <- commandArgs(trailingOnly = TRUE)[1]
Sys.setenv(NP = "2000", NI = "20")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
p_prev <- c(mu_a = -0.0928700118676553, sigma_a = 0.270301750911327, mu_b = -1.20451053010877,
  mu_b = -0.0925715911207667, mu_b = 1.06613226821964, sigma_b = 0.726061263522045)
p_bad <- c(mu_a = -0.0823966657125923, sigma_a = 0.873263395293279, mu_b = -1.04534850007593,
  mu_b = -0.0791777000307824, mu_b = 0.931778697925684, sigma_b = 1e-08)
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
o <- if (engine == "torch") jt_adaptive_obj(model, p0, 10, 8) else adaptive_obj(model, p0, 10)
p_prev <- stats::setNames(p_prev, names(p0))
p_bad <- stats::setNames(p_bad, names(p0))
cat("fn(p_prev):", o$fn(p_prev), "\n")
options(jt.debug_inner = TRUE, jt.debug = TRUE, jaba.louis_debug_inner = TRUE, jaba.louis_debug = TRUE)
t0 <- proc.time()[[3]]
f <- o$fn(p_bad)
cat(sprintf("fn(p_bad): %.10f  (%.1f s)\n", f, proc.time()[[3]] - t0))
if (engine == "torch") print(unlist(mget(c("n_newton", "n_hess", "n_stall_stop"), envir = o$jt_stats)))
