# Robustness probes of the R engine (and the C++ engine where it applies). One process, small problems.
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "psi", "cpp", "post")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
try1 <- function(tag, expr) {
  r <- tryCatch(expr, error = \(e) paste("ERROR:", substr(conditionMessage(e), 1, 160)))
  cat(sprintf("[%s] %s\n", tag, if (is.character(r)) r else paste(format(r, digits = 10), collapse = " ")))
  invisible(r)
}
mk2pl <- function(n, seed = 1) {
  j <- 12L; d <- 2L
  set.seed(seed)
  dim_of <- rep(1:2, each = 6)
  a <- runif(j, 0.8, 2); b <- rnorm(j, 0.3, 0.8)
  th <- matrix(rnorm(n * d), n)
  y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
  load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
  list(lj = function(par, u, dat) {
    eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
    (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  }, data = list(y = advb_t(y)), par = list(a = advb_t(a), b = advb_t(b)), y = y)
}

cat("== A. learned embeddings: combinations the guard lets through\n")
m <- mk2pl(50L)
e <- advb_engine(m$lj, m$data, 50L, 2L, advb_nodes(2L, "laplace"), embed = "learned", chunk = 50L)
for (s in c(0, 5, 50, 500)) {
  emb <- list(m = torch_zeros(c(50L, 2L), dtype = advb_dt), s = torch_diag_embed(advb_t(matrix(s, 50L, 2L))))
  try1(sprintf("A1 learned + laplace (K 1, M 1), log scale %g: objective", s), e$eval(m$par, emb, grad = FALSE)$f)
}
nd <- advb_nodes(2L, "iwae", K = 1L, M = 2L, seed = 3L)
e <- try1("A2 learned + iwae K 1, M 2, d 2 accepted by the guard", {advb_engine(m$lj, m$data, 50L, 2L, nd, embed = "learned", chunk = 50L); "accepted"})
e <- advb_engine(m$lj, m$data, 50L, 2L, nd, embed = "learned", chunk = 50L)
z <- as.array(nd$z)[, 1, ]            # [M, d]
dl <- z[2, ] - z[1, ]
for (cc in c(1, 1e2, 1e4, 1e8)) {
  eps <- 1e-2
  A <- matrix(c(eps, -cc * dl[2] / dl[1], 0, cc), 2, 2)    # lower triangular, A %*% dl = (eps * dl1, 0)
  s <- A; diag(s) <- log(diag(A))
  mm <- -as.numeric(A %*% z[1, ])                           # first node of every unit at u = 0
  emb <- list(m = advb_t(matrix(mm, 50L, 2L, byrow = TRUE)), s = advb_t(aperm(array(s, c(2, 2, 50)), c(3, 1, 2))))
  try1(sprintf("A2 learned + 2 fixed draws in 2 dimensions, scale c = %g: objective", cc), e$eval(m$par, emb, grad = FALSE)$f)
}

cat("== B. n_unit leaves a last chunk of one unit\n")
m <- mk2pl(301L)
try1("B1 solved mml, n 301, chunk 100", advb_engine(m$lj, m$data, 301L, 2L, advb_nodes(2L, "mml", points = 5L), chunk = 100L)$eval(m$par)$f)
try1("B1 reference, n 301, chunk 301", advb_engine(m$lj, m$data, 301L, 2L, advb_nodes(2L, "mml", points = 5L), chunk = 301L)$eval(m$par)$f)
try1("B2 advb_units, n 301, chunk 100", as.numeric(advb_units(m$lj, m$par, m$data, 2L, advb_nodes(2L, "mml", points = 5L), chunk = 100L)$mean[301, ]))
try1("B3 learned elbo, n 301, chunk 100", advb_engine(m$lj, m$data, 301L, 2L, advb_nodes(2L, "elbo", points = 3L), embed = "learned", chunk = 100L)$eval(m$par,
  list(m = torch_zeros(c(301L, 2L), dtype = advb_dt), s = torch_zeros(c(301L, 2L, 2L), dtype = advb_dt)))$f)

cat("== C. a parameter of shape []\n")
lj1 <- function(par, u, dat) {
  eta <- par$ls$exp() * u - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
set.seed(1); y1 <- matrix(rbinom(200 * 8, 1, 0.5), 200)
d1 <- list(y = advb_t(y1))
p_s <- list(b = advb_t(rep(0, 8)), ls = torch_scalar_tensor(0, dtype = advb_dt))
p_1 <- list(b = advb_t(rep(0, 8)), ls = advb_t(0))
cat("shape of ls: scalar", length(p_s$ls$shape), "dims; advb_t(0)", length(p_1$ls$shape), "dims\n")
e1 <- advb_engine(lj1, d1, 200L, 1L, advb_nodes(1L, "mml", points = 9L), chunk = 100L)
try1("C1 R engine eval, ls of shape [1]", e1$eval(p_1)$f)
try1("C1 R engine eval, ls of shape []", e1$eval(p_s)$f)
try1("C2 advb_unpack keeps shape []", length(advb_unpack(advb_pack(p_s), p_s)$ls$shape))
try1("C3 R engine hess, ls of shape []", dim(as.matrix(e1$hess(p_s))))
try1("C4 C++ engine, ls of shape []", advb_engine_cpp(lj1, d1, 1L, advb_nodes(1L, "mml", points = 9L), p_s, chunk = 100L)$eval(p_s)$f)
try1("C4 C++ engine, ls of shape [1]", advb_engine_cpp(lj1, d1, 1L, advb_nodes(1L, "mml", points = 9L), p_1, chunk = 100L)$eval(p_1)$f)

cat("== D. heavy-tailed likelihood: the start (u = 0) is in a non-concave region. truth by integrate()\n")
ljc <- function(par, u, dat) -par$k$exp() * torch_log1p((dat$y$unsqueeze(2L) - u[, , 1L])$pow(2)) - 0.5 * u[, , 1L]$pow(2) - 0.5 * log(2 * pi)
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
ljb <- function(par, u, dat) -2 * (dat$y$unsqueeze(2L) - u[, , 1L]$pow(2) - par$s * u[, , 1L])$pow(2) - 0.5 * u[, , 1L]$pow(2) - log(2 * pi) - log(0.5)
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

cat("== F. Laplace objective (K = 1) in the C++ engine against the R engine\n")
m <- mk2pl(300L)
ndl <- advb_nodes(2L, "laplace")
er <- advb_engine(m$lj, m$data, 300L, 2L, ndl, chunk = 150L)
ec <- advb_engine_cpp(m$lj, m$data, 2L, ndl, m$par, chunk = 150L)
for (sc in c(1, 0.9, 0.93, 0.931)) {
  p <- list(a = m$par$a * sc, b = m$par$b * sc)
  rr <- er$eval(p); rc <- tryCatch(ec$eval(p), error = \(e) list(f = NA, g = NA, msg = conditionMessage(e)))
  cat(sprintf("[F scale %.3f] R %.10f | C++ %.10f | value diff %.2e | gradient diff %.2e %s\n", sc, rr$f, rc$f, abs(rr$f - rc$f), max(abs(advb_pack(rr$g_par) - rc$g)), if (!is.null(rc$msg)) rc$msg else ""))
}

cat("== H. a missing response coded NaN\n")
m <- mk2pl(60L)
yy <- m$y; yy[7, 3] <- NA
try1("H R engine", advb_engine(m$lj, list(y = advb_t(yy)), 60L, 2L, advb_nodes(2L, "mml", points = 5L), chunk = 30L)$eval(m$par)$f)
try1("H C++ engine", advb_engine_cpp(m$lj, list(y = advb_t(yy)), 2L, advb_nodes(2L, "mml", points = 5L), m$par, chunk = 30L)$eval(m$par)$f)
