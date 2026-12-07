source("sim_lib.R")
d <- gen_cov(1)
try_one <- function(label, expr) {
  r <- tryCatch(expr, error = function(e) e)
  if (inherits(r, "error")) {
    cat(label, ": ERROR:", conditionMessage(r), "\n")
    cat("  call:", deparse1(conditionCall(r)), "\n")
  } else {
    cat(label, ": OK; class", class(r), "\n"); print(r$par); print(r$modular$psi_hat)
  }
}
try_one("cut, latent laplace", suppressMessages(jaba(code_cut, constants = list(N = d$N), data = d[c("x", "y")],
  latent = list(laplace = "x"), method = "ml")))
try_one("cut, no latent arg", suppressMessages(jaba(code_cut, constants = list(N = d$N), data = d[c("x", "y")],
  method = "ml")))
try_one("cut, random = x", suppressMessages(jaba(code_cut, constants = list(N = d$N), data = d[c("x", "y")],
  random = "x", method = "ml")))
# 對照：沒有缺失時，共變項模式能不能 cut
dc <- d
dc$x[is.na(dc$x)] <- 0
try_one("cut, no NA", suppressMessages(jaba(code_cut, constants = list(N = d$N), data = dc[c("x", "y")],
  method = "ml")))
options(error = NULL)
r <- tryCatch(withCallingHandlers(suppressMessages(jaba(code_cut, constants = list(N = d$N), data = d[c("x", "y")],
  latent = list(laplace = "x"), method = "ml")), error = function(e) {
  calls <- sys.calls()
  cat("stack:\n"); for (cl in tail(calls, 12)) cat("  ", substr(deparse1(cl), 1, 110), "\n")
}), error = function(e) NULL)
