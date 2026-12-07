# 內層 Newton 為什麼在 ML 裡走很多步：在起點與幾個點追蹤 |g|、步長、Hessian 重算
Sys.setenv(NP = "400", NI = "10")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
o <- jt_adaptive_obj(model, p0, 10, 4)
e <- environment(o$fn)
ph <- e$phi_t(p0)
trace_newton <- function(psi) {
  gj <- e$grad_psi(psi, ph)
  hh <- e$hess_total(psi, ph)
  for (it in 1:15) {
    step <- e$newton_dir(hh, gj$g)$step
    a <- 1
    for (h in 1:30) {
      gn <- e$grad_psi(psi - a * step, ph)
      if (is.finite(gn$j) && gn$j <= gj$j + 1e-10 * abs(gj$j)) break
      a <- a / 2
    }
    cat(sprintf("it %2d |g| %.3e  J %.10f  a %.4g  -> |g| %.3e J %.10f  dJ %.3e\n", it, max(abs(gj$g)), gj$j, a,
      max(abs(gn$g)), gn$j, gn$j - gj$j))
    psi <- psi - a * step
    gj <- gn
    if (max(abs(gj$g)) < 1e-8) break
    hh <- e$hess_total(psi, ph)
  }
}
cat("from psi_build (joint mode at p0):\n")
trace_newton(e$psi_build)
cat("stats:\n")
print(unlist(mget(ls(o$jt_stats), envir = o$jt_stats)))
