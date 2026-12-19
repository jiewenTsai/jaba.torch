# 6 維：流程層自動選的 Halton 節點對「很多節點的 Halton」（格點在 6 維太貴：7 點是 117649 個節點）
# 用法：Rscript bench/highd6.R <lumos library> <N> <參考的 K> <種子數>
# 參考用另一個種子（99）的 K 個節點。門檻（事先定）：估計值最大差 < 0.1 SE，標準誤最大相對差 < 5%
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
d <- 6L
n <- as.integer(a[2])
set.seed(20261219)
per <- 5L
j <- per * d
dim_of <- rep(seq_len(d), each = per)
a_true <- runif(j, 0.8, 2)
b_true <- rnorm(j)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(a_true), 2, b_true))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
})
rss <- function() as.numeric(sub("\\D+(\\d+).*", "\\1", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1024^2
run <- function(...) {
  t0 <- proc.time()[[3]]
  f <- suppressWarnings(gen |> advb_setup(d = d, ...) |> advb_fit(list(y = y), se = TRUE, chunk = 100L))
  f$time <- proc.time()[[3]] - t0
  f
}
out <- list()
for (seed in seq_len(as.integer(a[4]))) {
  f <- run(seed = seed)
  out[[sprintf("auto%d", seed)]] <- f[c("par", "se", "value", "time", "records")]
  na <- f$records$nodes_auto
  cat(sprintf("d %d N %d | auto seed %d | K %d | path %s | value %.4f | %.1f s | peak %.2f GB\n", d, n, seed, na$K, paste(sprintf("%d: %.3f", na$path$K, na$path$shift), collapse = ", "), f$value, f$time, rss()))
}
f <- run(seed = 1L, objective = "laplace")
out$laplace <- f[c("par", "se", "value", "time")]
cat(sprintf("d %d N %d | laplace | value %.4f | %.1f s\n", d, n, f$value, f$time))
f <- run(seed = 99L, K = as.integer(a[3]))
out$ref <- f[c("par", "se", "value", "time", "records")]
cat(sprintf("d %d N %d | reference K %d seed 99 | value %.4f | %.1f s | peak %.2f GB\n", d, n, as.integer(a[3]), f$value, f$time, rss()))
ref <- out$ref
for (nm in names(out)) cat(sprintf("    %-8s est max diff %.4f SE | se max rel %.4f | %.1f s\n", nm, max(abs(advb_pack(out[[nm]]$par) - advb_pack(ref$par)) / ref$se), max(abs(out[[nm]]$se / ref$se - 1)), out[[nm]]$time))
saveRDS(lapply(out, \(o) { o$par <- lapply(o$par, as.numeric); o }), sprintf("out/highd6_N%d.rds", n))
