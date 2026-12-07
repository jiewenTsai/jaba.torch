# 研究組：σ 在下界時原型內層是否卡在浮點極限（只讀工程組程式，不改）
Sys.setenv(NP = "400", NI = "10")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
options(jt.trace = TRUE)
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
print(p0)
o <- jt_adaptive_obj(model, p0, 10, 4)
st <- o$jt_stats
run_at <- function(lab, p) {
  n0 <- st$n_newton
  h0 <- st$n_hess
  t0 <- proc.time()[[3]]
  f <- o$fn(p)
  cat(sprintf("%-22s fn %.10f  newton %4d  hess %4d  sec %.1f\n", lab, f, st$n_newton - n0, st$n_hess - h0,
    proc.time()[[3]] - t0))
  g <- st$gtrace
  cat("  last |g|:", paste(signif(tail(g[!is.na(g)], 6), 3), collapse = " "), "\n")
}
run_at("p0 (again, memo)", p0)
p0[names(p0) == "mu_b"] <- c(-1, 0, 1)
p0[names(p0) == "mu_a"] <- 0.2
run_at("mu realistic", p0)
p1 <- p0 + 0.01
run_at("p0 + 0.01", p1)
for (nm in c("sigma_b", "sigma_a")) {
  for (s in c(1e-3, 1e-5, 1e-8, 1e-6, 1e-8)) {
    p <- p0
    p[names(p) == nm] <- s
    run_at(sprintf("%s = %g", nm, s), p)
  }
}
print(st$itrace)
