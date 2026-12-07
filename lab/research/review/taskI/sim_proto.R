source("sim_lib.R")
d <- gen_cov(1)
t0 <- proc.time()[["elapsed"]]
print(fit_cov_full(d)); cat("full sec", proc.time()[["elapsed"]] - t0, "\n")
t0 <- proc.time()[["elapsed"]]
print(fit_cov_twostep(d)); cat("twostep sec", proc.time()[["elapsed"]] - t0, "\n")
# jaba 的 cut() 對共變項模式：接受還是拒絕？
r <- tryCatch({
  f <- suppressMessages(jaba(code_cut, constants = list(N = d$N), data = d[c("x", "y")], latent = list(laplace = "x"),
    method = "ml"))
  list(ok = TRUE, par = f$par, psi = f$modular$psi_hat, cls = class(f))
}, error = function(e) list(ok = FALSE, msg = conditionMessage(e)))
str(r)
dm <- gen_mm(1, mar = TRUE)
t0 <- proc.time()[["elapsed"]]
print(fit_sam(dm)); cat("sam sec", proc.time()[["elapsed"]] - t0, "\n")
