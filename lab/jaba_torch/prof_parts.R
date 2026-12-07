# 400 × 10（或 NP、NI）：grad_psi、hess_total、fn（新點）、gr 各一次的時間，取 5 次中位數
args <- commandArgs(trailingOnly = TRUE)
Sys.setenv(NP = args[1], NI = args[2])
n_chunk <- as.integer(args[3])
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
o <- jt_adaptive_obj(model, p0, 10, n_chunk)
e <- environment(o$fn)
ph <- e$phi_t(p0)
psi <- e$memo$psi
tm <- function(f, n = 5) median(vapply(seq_len(n), \(i) system.time(f(i))[[3]], 0))
res <- c(
  grad_psi = tm(\(i) e$grad_psi(psi + 1e-3 * i, ph)),
  hess_total = tm(\(i) e$hess_total(psi + 1e-3 * i, ph)),
  fn_new = tm(\(i) o$fn(p0 + 0.01 * i)),
  gr_same = tm(\(i) {
    o$fn(p0 - 0.01 * i)
    t0 <- proc.time()[[3]]
    o$gr(p0 - 0.01 * i)
  })
)
gr_only <- median(vapply(1:5, \(i) {
  o$fn(p0 - 0.02 * i)
  system.time(o$gr(p0 - 0.02 * i))[[3]]
}, 0))
res["gr_only"] <- gr_only
print(round(res, 4))
print(unlist(mget(c("n_newton", "n_hess", "n_inner"), envir = o$jt_stats)))
