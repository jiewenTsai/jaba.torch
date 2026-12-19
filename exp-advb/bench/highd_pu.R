# 每個單位各自的節點 對 全體共用的節點；rnorm 對 Halton。差以參考 MML 的標準誤為單位
# 用法：Rscript bench/highd_pu.R <lumos library> <N> <d> <種子數>
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
rdir <- Sys.getenv("ADVB_R", "R")
for (f in c("engine", "cpp")) source(file.path(rdir, sprintf("%s.R", f)))
torch_set_num_threads(1L)
n <- as.integer(a[2])
d <- as.integer(a[3])
n_seed <- as.integer(a[4])
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
set.seed(20261218)
a_true <- runif(j, 0.8, 2)
b_true <- rnorm(j, 0, 1)
th <- matrix(rnorm(n * d), n)
data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a_true), 2, b_true))), n)))
ref_points <- if (d <= 2L) 15L else 7L
t0 <- proc.time()[[3]]
ref_eng <- advb_engine_cpp(lj, data, d, advb_nodes(d, "mml", points = ref_points), par0, chunk = 500L)
ref <- advb_optim_cpp(ref_eng, par0)
se <- sqrt(diag(solve(as.matrix(ref_eng$hess(ref$par)))))
cat(sprintf("N %d d %d | reference MML %d points: value %.4f, %.1f s\n", n, d, ref_points, ref$value, proc.time()[[3]] - t0))
arms <- list(c(K = 1, M = 64), c(K = 16, M = 16), c(K = 256, M = 1), c(K = 64, M = 16))
out <- NULL
tag <- sprintf("out/highd_pu_d%d_N%d.rds", d, n)
for (arm in arms) for (kind in c("rnorm", "halton")) for (pu in c(FALSE, TRUE)) for (seed in seq_len(n_seed)) {
  t0 <- proc.time()[[3]]
  fit <- tryCatch({
    nd <- advb_nodes(d, "iwae", K = arm[["K"]], M = arm[["M"]], seed = seed, per_unit = if (pu) n else NULL, kind = kind)
    advb_optim_cpp(advb_engine_cpp(lj, data, d, nd, par0, chunk = 500L), par0)
  }, error = \(e) NULL)
  dd <- if (is.null(fit)) NA_real_ else (advb_pack(fit$par) - advb_pack(ref$par)) / se
  out <- rbind(out, data.frame(n = n, d = d, K = arm[["K"]], M = arm[["M"]], kind = kind, per_unit = pu, seed = seed, max = max(abs(dd)), rms = sqrt(mean(dd^2)),
    value = if (is.null(fit)) NA_real_ else fit$value, ref_value = ref$value, time = proc.time()[[3]] - t0))
  saveRDS(out, tag)
}
cat("failed fits:", sum(is.na(out$max)), "\n")
agg <- aggregate(cbind(max, rms, value, time) ~ per_unit + kind + K + M, out, mean, na.action = na.omit)
print(agg[order(agg$K, agg$M, agg$kind, agg$per_unit), ], digits = 4, row.names = FALSE)
cat("worst single fit per cell (max over seeds):\n")
w <- aggregate(max ~ per_unit + kind + K + M, out, max, na.action = na.omit)
print(w[order(w$K, w$M, w$kind, w$per_unit), ], digits = 4, row.names = FALSE)
