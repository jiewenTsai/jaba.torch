source("sim_lib.R")
d <- gen_cov(1)
code_cut_p <- quote({
  mx ~ dnorm(0, sd = 10)
  sx ~ T(dnorm(0, sd = 10), 0, Inf)
  b0 ~ dnorm(0, sd = 10)
  b1 ~ dnorm(0, sd = 10)
  s ~ T(dnorm(0, sd = 10), 0, Inf)
  for (i in 1:N) {
    x[i] ~ dnorm(cut(mx), sd = cut(sx))
    y[i] ~ dnorm(b0 + b1 * x[i], sd = s)
  }
})
try_one <- function(label, expr) {
  r <- tryCatch(expr, error = function(e) e)
  if (inherits(r, "error")) {
    cat(label, ": ERROR:", conditionMessage(r), "\n")
  } else {
    cat(label, ": OK; class", class(r), "\n"); print(r$par); str(r$modular$psi_hat)
  }
  invisible(r)
}
r1 <- try_one("cut with priors, NA in x, latent laplace", suppressMessages(jaba(code_cut_p, constants = list(N = d$N),
  data = d[c("x", "y")], latent = list(laplace = "x"), method = "ml")))
r2 <- try_one("cut with priors, NA in x, no latent", suppressMessages(jaba(code_cut_p, constants = list(N = d$N),
  data = d[c("x", "y")], method = "ml")))
dc <- d
dc$x[is.na(dc$x)] <- 0
r3 <- try_one("cut with priors, no NA", suppressMessages(jaba(code_cut_p, constants = list(N = d$N),
  data = dc[c("x", "y")], method = "ml")))
xo <- d$x[!is.na(d$x)]
cat("manual stage 1: mx", mean(xo), "sx", sqrt(mean((xo - mean(xo))^2)), "\n")
