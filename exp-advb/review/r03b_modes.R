# Robustness probes of the R engine (and the C++ engine where it applies). One process, small problems.
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "psi", "cpp", "post")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
try1 <- function(tag, expr) {
  r <- tryCatch(expr, error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 160)))
  cat(sprintf("[%s] %s\n", tag, if (is.character(r)) r else paste(format(r, digits = 10), collapse = " ")))
  invisible(r)
}
# r03b: sections D, E, I of r03 again; in r03 my own model functions broadcast y wrongly (y is [n, 1], no unsqueeze)
cat("== D. heavy-tailed likelihood: the start (u = 0) is in a non-concave region. truth by integrate()\n")
ljc <- function(par, u, dat) -par$k$exp() * torch_log1p((dat$y - u[, , 1L])$pow(2)) - 0.5 * u[, , 1L]$pow(2) - 0.5 * log(2 * pi)
pk <- list(k = advb_t(log(30)))
for (yv in c(2, 3, 4, 5, 6, 8, 10)) {
  dd <- list(y = advb_t(matrix(yv, 2L, 1L)))
  tr <- -2 * log(integrate(\(u) exp(-30 * log1p((yv - u)^2) - 0.5 * u^2 - 0.5 * log(2 * pi) + 30 * log1p((yv - 0.97 * yv)^2)), -Inf, Inf, rel.tol = 1e-12, subdivisions = 2000L)$value) +
    2 * 30 * log1p((yv - 0.97 * yv)^2)
  r <- tryCatch(sprintf("%.6f", advb_engine(ljc, dd, 2L, 1L, advb_nodes(1L, "mml", points = 15L), chunk = 2L)$eval(pk, grad = TRUE)$f), error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 60)))
  cc <- tryCatch(sprintf("%.6f", advb_engine_cpp(ljc, dd, 1L, advb_nodes(1L, "mml", points = 15L), pk, chunk = 2L)$eval(pk)$f), error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 60)))
  cat(sprintf("[D y = %4.1f] truth %.6f | R engine %s | C++ engine %s\n", yv, tr, r, cc))
}

cat("== E. two modes per unit: y ~ N(u^2 + s u, 0.5^2), u ~ N(0, 1). truth by integrate()\n")
ljb <- function(par, u, dat) -2 * (dat$y - u[, , 1L]$pow(2) - par$s * u[, , 1L])$pow(2) - 0.5 * u[, , 1L]$pow(2) - log(2 * pi) - log(0.5)
yv <- c(3, 4, 5, 6)
dd <- list(y = advb_t(matrix(yv, 4L, 1L)))
truth <- function(s) -sum(vapply(yv, \(y) log(integrate(\(u) exp(-2 * (y - u^2 - s * u)^2 - 0.5 * u^2 - log(2 * pi) - log(0.5)), -Inf, Inf, rel.tol = 1e-12, subdivisions = 5000L)$value), 0))
ps <- list(s = advb_t(0.3))
cat(sprintf("[E] truth at s = 0.3: %.6f\n", truth(0.3)))
for (q in c(9L, 13L, 21L, 41L)) {
  r <- tryCatch(sprintf("%.6f", advb_engine(ljb, dd, 4L, 1L, advb_nodes(1L, "mml", points = q), chunk = 4L)$eval(ps, grad = FALSE)$f), error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 60)))
  cc <- tryCatch(sprintf("%.6f", advb_engine_cpp(ljb, dd, 1L, advb_nodes(1L, "mml", points = q), ps, chunk = 4L)$eval(ps, grad = FALSE)$f), error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 60)))
  cat(sprintf("[E points %2d] R engine %s | C++ engine %s\n", q, r, cc))
}
cat("== I. the R engine's value at the same parameters depends on what was evaluated before (warm start of the modes)\n")
e <- advb_engine(ljb, dd, 4L, 1L, advb_nodes(1L, "mml", points = 9L), chunk = 4L)
f_fresh <- try1("I fresh engine at s = 0.3", e$eval(ps, grad = FALSE)$f)
e2 <- advb_engine(ljb, dd, 4L, 1L, advb_nodes(1L, "mml", points = 9L), chunk = 4L)
try1("I other engine first at s = -0.3", e2$eval(list(s = advb_t(-0.3)), grad = FALSE)$f)
try1("I same engine then at s = 0.3", e2$eval(ps, grad = FALSE)$f)
try1("I modes fresh", as.numeric(e$state$u))
try1("I modes after history", as.numeric(e2$state$u))

