# r04b: as r04, but the batch is read with as.array() instead of $item()
# A model function that passes both shape checks (R/tape.R and lumos_unit_marginal_data) and is wrong on the full data.
# The checks record and replay on the FIRST 6 / 4 / 5 units only. A branch taken in R on the content of the batch is
# frozen at whatever those units show. Here: missing responses are coded -9 and masked only "if there are any".
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "cpp", "tape")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
n <- 400L; j <- 10L
set.seed(11)
b <- rnorm(j); th <- rnorm(n)
y <- matrix(rbinom(n * j, 1, plogis(outer(th, b, "-"))), n)
miss <- matrix(runif(n * j) < 0.15, n); miss[1:6, ] <- FALSE     # the first six persons happen to be complete
y[miss] <- -9
lj <- function(par, u, dat) {
  eta <- par$ls$exp() * u - par$b
  ll <- dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)
  if (any(as.array(dat$y) < 0)) ll <- ll * (dat$y >= 0)$to(dtype = torch_float64())$unsqueeze(2L)
  ll$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
data <- list(y = advb_t(y))
par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(0))
nodes <- advb_nodes(1L, "mml", points = 10L)
tl <- advb_tape_lj(lj, par0, data, 1L)
cat("R/tape.R check: backend", attr(tl, "backend"), "| why:", attr(tl, "why"), "\n")
f_r <- advb_optim(advb_engine(lj, data, n, 1L, nodes, chunk = 100L), par0)
f_t <- advb_optim(advb_engine(tl, data, n, 1L, nodes, chunk = 100L), par0)
ec <- tryCatch(advb_engine_cpp(lj, data, 1L, nodes, par0, chunk = 100L), error = \(e) conditionMessage(e))
cat("lumos_unit_marginal_data check:", if (is.character(ec)) paste("refused:", ec) else "accepted", "\n")
f_c <- if (!is.character(ec)) advb_optim_cpp(ec, par0)
se <- advb_se(advb_engine(lj, data, n, 1L, nodes, chunk = 100L), f_r$par)$se
show <- function(tag, f) cat(sprintf("%-28s | objective %.4f | conv %d | sigma %.4f | max |b - b(eager R)| %.4f = %.1f SE\n", tag, f$value, f$convergence, exp(as.numeric(f$par$ls)),
  max(abs(as.numeric(f$par$b) - as.numeric(f_r$par$b))), max(abs(as.numeric(f$par$b) - as.numeric(f_r$par$b)) / se[1:j])))
show("eager R function", f_r)
show("replayed (R/tape.R)", f_t)
if (!is.null(f_c)) show("C++ engine", f_c)
