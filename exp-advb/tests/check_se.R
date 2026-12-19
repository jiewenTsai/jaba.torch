# 標準誤的檢查：自動微分的 Hessian 對「引擎梯度的中央差分」，以及不依賴塊的大小
source("R/engine.R")
torch_set_num_threads(1L)
n <- as.integer(commandArgs(TRUE)[1])
if (is.na(n)) n <- 300L
j <- 12L
d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
data <- list(y = advb_t(y))
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
par0 <- list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
for (obj in c("mml", "laplace", "elbo")) {
  eng <- advb_engine(lj, data, n, d, advb_nodes(d, obj, points = 9L), chunk = 150L)
  fit <- advb_optim(eng, par0)
  t0 <- proc.time()[[3]]
  s <- advb_se(eng, fit$par)
  t_ad <- proc.time()[[3]] - t0
  x <- advb_pack(fit$par)
  h <- 1e-5
  t0 <- proc.time()[[3]]
  fd <- sapply(seq_along(x), \(i) {
    up <- replace(x, i, x[i] + h)
    dn <- replace(x, i, x[i] - h)
    (advb_pack(eng$eval(advb_unpack(up, fit$par))$g_par) - advb_pack(eng$eval(advb_unpack(dn, fit$par))$g_par)) / (2 * h)
  })
  t_fd <- proc.time()[[3]] - t0
  fd <- 0.5 * (fd + t(fd))
  H <- as.matrix(s$H)
  se_fd <- sqrt(diag(solve(fd)))
  ok(sprintf("1 %s Hessian by AD against central differences of the gradient", obj), max(abs(H - fd)) < 1e-5 * max(abs(fd)),
    sprintf("max diff %.2e (scale %.1f) | max rel SE diff %.2e | AD %.1f s, FD %.1f s", max(abs(H - fd)), max(abs(fd)), max(abs(s$se / se_fd - 1)), t_ad, t_fd))
  if (obj == "mml") {
    s2 <- advb_se(advb_engine(lj, data, n, d, advb_nodes(d, obj, points = 9L), chunk = 37L), fit$par)
    ok("2 SE does not depend on the chunk size", max(abs(s2$se - s$se)) < 1e-10, sprintf("max diff %.2e", max(abs(s2$se - s$se))))
    cat("SE a:", sprintf("%.3f", s$se[1:j]), "\n")
  }
}
cat(sprintf("MEM N %d | now %.3f GB\n", n, as.numeric(system(sprintf("ps -o rss= -p %d", Sys.getpid()), intern = TRUE)) / 1024^2))
