# H4：J、∂J/∂ψ、Louis Hessian 各張量的 dtype；R 純量乘 0 維 float64 張量的 dtype
Sys.setenv(NP = "400", NI = "10")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
z0 <- torch_tensor(2, dtype = torch_float64())$sum()
cat("0-dim * R scalar:", as.character(( -0.5 * z0)$dtype), " dim:", length(z0$shape), "\n")
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
o <- jt_adaptive_obj(model, p0, 10, 4)
e <- environment(o$fn)
ph <- e$phi_t(p0)
ch <- e$chunks[[1]]
out <- ch$ev$eval(e$psi_t(e$memo$psi), ph)
cat("ll_pt:", as.character(out$ll_pt$dtype), "\n")
cat("chunk_j:", as.character(e$chunk_j(ch, out)$dtype), "\n")
cat("reg:", unique(vapply(out$reg, \(r) as.character(r$dtype), "")), "\n")
cat("phi:", unique(vapply(ph, \(r) as.character(r$dtype), "")), "\n")
if (!is.null(e$gl)) {
  og <- e$gl$eval(e$psi_t(e$memo$psi), ph)
  cat("glob:", as.character(og$glob$dtype), "\n")
}
