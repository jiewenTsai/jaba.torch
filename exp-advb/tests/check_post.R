# 擬合之後的量。用法：Rscript tests/check_post.R <有 lumos 副本的 library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
source("R/engine.R")
source("R/psi.R")
source("R/cpp.R")
source("R/post.R")
torch_set_num_threads(1L)
n <- 300L
j <- 12L
d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j, 0.3, 0.8)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(y))
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
nodes <- advb_nodes(d, "mml", points = 9L)
par0 <- list(a = advb_t(a * 0.9), b = advb_t(rep(0, j)), mu = advb_t(0.1), ls = advb_t(-0.1))
thn <- c("a", "mu", "ls")
lc <- advb_engine_cpp(lj, data, d, nodes, par0, psi = "b", chunk = 150L, prior = prior, rows = TRUE)
fit <- advb_optim_cpp(lc, par0)
t0 <- proc.time()[[3]]
s <- advb_psi_se(lc, fit$par, thn, "b")
t_se <- proc.time()[[3]] - t0
# 對照：R 的精確版（另一份程式、不用逐列），同樣的差分
lr <- advb_psi(advb_engine(lj, data, n, d, nodes, chunk = 150L, prior = prior), "b")
sr <- advb_psi_se(lr, fit$par, thn, "b")
ok("1 psi-layer standard errors: C++ rows against the exact R layer", max(abs(s$se_th / sr$se_th - 1)) < 0.01 && max(abs(s$se_psi / sr$se_psi - 1)) < 0.01,
  sprintf("max rel diff outer %.2e, psi %.2e | asymmetry of the differenced Hessian %.1e (R exact %.1e) | %d evaluations, %.1f s", max(abs(s$se_th / sr$se_th - 1)),
    max(abs(s$se_psi / sr$se_psi - 1)), s$asym, sr$asym, s$n_eval, t_se))
cat(sprintf("SE mu %.3f | log sigma %.3f | b: conditional %.3f to %.3f, with outer uncertainty %.3f to %.3f\n", s$se_th[j + 1L], s$se_th[j + 2L], min(s$se_psi_cond), max(s$se_psi_cond),
  min(s$se_psi), max(s$se_psi)))

# 每個單位的後驗
u <- advb_units(lj, s$par, data, d, nodes, chunk = 150L)
g <- seq(-7, 7, length.out = 141)
G <- advb_t(as.matrix(expand.grid(g, g)))
ref <- t(sapply(1:5, \(i) {
  l <- as.numeric(lj(s$par, G$unsqueeze(1L), list(y = data$y[i, , drop = FALSE])))
  w <- exp(l - max(l))
  w <- w / sum(w)
  m <- colSums(w * as.matrix(G))
  c(m, sqrt(colSums(w * as.matrix(G)^2) - m^2))
}))
got <- cbind(as.matrix(u$mean[1:5, ]), as.matrix(u$sd[1:5, ]))
ok("2 unit posterior mean and sd against a fixed grid (5 units)", max(abs(got - ref)) < 1e-3, sprintf("max diff %.2e", max(abs(got - ref))))
t0 <- proc.time()[[3]]
tot <- advb_units_total(lj, s$par, data, d, nodes, s$vcov, c(thn, "b"), chunk = 150L)
t_tot <- proc.time()[[3]] - t0
# 對照：從 N(估計值, vcov) 抽參數，重算後驗平均，看平均值的變異
set.seed(3)
x0 <- advb_pack(s$par[c(thn, "b")])
R <- chol(s$vcov)
draws <- sapply(1:300, \(k) {
  cur <- s$par
  cur[c(thn, "b")] <- advb_unpack(x0 + as.numeric(rnorm(length(x0)) %*% R), s$par[c(thn, "b")])
  as.numeric(advb_units(lj, cur, data, d, nodes, chunk = 300L)$mean)
})
mc <- apply(draws, 1, var)
dl <- as.numeric(tot$sd$pow(2) - tot$sd_plugin$pow(2))
ok("3 variance from parameter uncertainty: delta method against 300 parameter draws", abs(sum(dl) / sum(mc) - 1) < 0.15 && cor(dl, mc) > 0.95,
  sprintf("ratio of totals %.3f | correlation over units %.3f | %.1f s", sum(dl) / sum(mc), cor(dl, mc), t_tot))
cat(sprintf("unit sd: plug-in mean %.4f | with parameter uncertainty mean %.4f | largest increase %.1f%%\n", as.numeric(tot$sd_plugin$mean()), as.numeric(tot$sd$mean()),
  100 * (as.numeric((tot$sd / tot$sd_plugin)$max()) - 1)))
