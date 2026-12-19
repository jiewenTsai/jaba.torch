# Retained memory of the C++ psi layer when the row pattern differs between chunks (person-varying missingness).
# usage: Rscript r06_mem.R <N> <complete|missing>
.libPaths(c("<scratch>/os/lib39", .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
args <- commandArgs(TRUE)
n <- as.integer(args[1]); kind <- args[2]
rss <- function(key = "VmRSS") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
j <- 15L
set.seed(1)
b <- rnorm(j, 0.3, 0.8)
y <- matrix(rbinom(n * j, 1, plogis(outer(rnorm(n, 0, 1.2), b, "-"))), n)
obs <- matrix(1, n, j)
if (kind == "missing") obs[matrix(runif(n * j) < 0.1, n)] <- 0
lj <- function(par, u, dat) {
  eta <- par$ls$exp() * u - par$b
  (dat$obs$unsqueeze(2L) * (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$lb$exp())$pow(2) - par$lb - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y), obs = advb_t(obs))
rm(y, obs); invisible(gc())
m0 <- rss()
par0 <- list(b = advb_t(rep(0, j)), ls = advb_t(0), mu = advb_t(0), lb = advb_t(0))
Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
eng <- advb_engine_cpp(lj, data, 1L, advb_nodes(1L, "mml", points = 10L), par0, psi = "b", chunk = 2000L, prior = prior, threads = 1L)
t0 <- proc.time()[[3]]
r <- eng$eval(par0)
Sys.unsetenv("LUMOS_UM_ROWS_INFO")
r <- eng$eval(r$par)
invisible(gc()); invisible(gc())
cat(sprintf("N %d | %s | 2 evaluations %.1f s | obj %.4f | GB: after data %.3f, end %.3f, retained beyond data %.3f (%.2f KB per unit), peak %.3f\n", n, kind, proc.time()[[3]] - t0, r$f, m0, rss(),
  rss() - m0, (rss() - m0) * 1024^2 / n, rss("VmHWM")))
