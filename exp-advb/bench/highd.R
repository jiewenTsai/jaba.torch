# 高維的四臂實驗：d 維簡單結構二參數模式，每維 5 題。學的 ELBO、解的 ELBO、解的 IWAE（幾個 K）、解的 Laplace，對高精確度的 MML
# 用法：Rscript bench/highd.R <d> <N> <threads> <有 wm 版 lumos 的 library> <輸出 rds>
args <- commandArgs(TRUE)
d <- as.integer(args[1])
n <- as.integer(args[2])
threads <- as.integer(args[3])
.libPaths(c(args[4], .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
set.seed(20261218)
j <- 5L * d
dim_of <- rep(seq_len(d), each = 5L)
a <- runif(j, 0.8, 2)
b <- rnorm(j, 0, 1)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
res <- list()
run <- function(name, nodes, embed = "solved", start = par0, emb = NULL, chunk = 100L) {
  t0 <- proc.time()[[3]]
  eng <- advb_engine_cpp(lj, data, d, nodes, par0, chunk = chunk, threads = threads, embed = embed)
  fit <- if (embed == "learned") advb_optim(eng, start, emb) else advb_optim_cpp(eng, start)
  el <- proc.time()[[3]] - t0
  r <- list(name = name, par = advb_pack(fit$par), value = fit$value, conv = fit$convergence, evals = fit$counts[[1]], time = el, nodes = nodes$M * nodes$K, eng = eng, fit = fit)
  cat(sprintf("%-22s | nodes %6d | obj %.4f | conv %d | evals %3d | %.1f s\n", name, r$nodes, r$value, r$conv, r$evals, el))
  r
}
ref_points <- as.integer(strsplit(Sys.getenv("REF_POINTS", "5,7"), ",")[[1]])
for (p in ref_points) res[[sprintf("mml_%d", p)]] <- run(sprintf("solved mml %d points", p), advb_nodes(d, "mml", points = p), chunk = if (p >= 7L) 40L else 100L)
ref <- res[[sprintf("mml_%d", max(ref_points))]]
t0 <- proc.time()[[3]]
se <- sqrt(diag(solve(as.matrix(ref$eng$hess(ref$fit$par)))))
cat(sprintf("reference standard errors: %.1f s\n", proc.time()[[3]] - t0))
res$laplace <- run("solved laplace", advb_nodes(d, "laplace"))
for (seed in 1:2) {
  res[[sprintf("selbo_s%d", seed)]] <- run(sprintf("solved elbo M64 seed %d", seed), advb_nodes(d, "iwae", K = 1L, M = 64L, seed = seed))
  for (k in c(4L, 16L, 64L)) res[[sprintf("siwae_k%d_s%d", k, seed)]] <- run(sprintf("solved iwae K%d M16 s%d", k, seed), advb_nodes(d, "iwae", K = k, M = 16L, seed = seed))
  # 學的 ELBO：從解的 Laplace 的參數出發，中心是零、尺度是 1（log 尺度 0）
  emb0 <- list(m = torch_zeros(c(n, d), dtype = advb_dt), s = torch_zeros(c(n, d, d), dtype = advb_dt))
  res[[sprintf("lelbo_s%d", seed)]] <- run(sprintf("learned elbo M64 seed %d", seed), advb_nodes(d, "iwae", K = 1L, M = 64L, seed = seed), embed = "learned", start = res$laplace$fit$par, emb = emb0)
}
cat("\n對參考值（點數最多的 MML）的差，以參考的標準誤為單位\n")
for (nm in setdiff(names(res), sprintf("mml_%d", max(ref_points)))) {
  dd <- (res[[nm]]$par - ref$par) / se
  cat(sprintf("%-22s | a: max %.3f, rms %.3f, mean %+.3f | b: max %.3f, rms %.3f | time %.1f s (reference %.1f s)\n", res[[nm]]$name, max(abs(dd[1:j])), sqrt(mean(dd[1:j]^2)), mean(dd[1:j]),
    max(abs(dd[-(1:j)])), sqrt(mean(dd[-(1:j)]^2)), res[[nm]]$time, ref$time))
}
saveRDS(list(res = lapply(res, \(r) r[c("name", "par", "value", "conv", "evals", "time", "nodes")]), se = se, truth = c(log(a), b), d = d, n = n), args[5])
cat(sprintf("peak %.3f GB\n", as.numeric(sub("\\D+(\\d+).*", "\\1", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1024^2))
