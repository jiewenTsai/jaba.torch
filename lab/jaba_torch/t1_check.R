# T1 檢查：torch 版 louis（jaba 產生的列函數 + 分批）在 RTMB 匯出的固定中心下，fn、gr 和 RTMB louis 比。
# 用法：Rscript t1_check.R <ref_dir> <chunks> <threads> <tag>
#   ref_dir：research/jax（400 × 10）或 s1/big（2000 × 20），裡面有 data.csv、centre.csv、r_ref.csv
args <- commandArgs(trailingOnly = TRUE)
ref_dir <- args[1]
n_chunk <- as.integer(args[2])
n_threads <- as.integer(args[3])
tag <- args[4]
dat_csv <- read.csv(file.path(ref_dir, "data.csv"))
Sys.setenv(NP = max(dat_csv$person), NI = max(dat_csv$item))
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(n_threads)
stopifnot(all(dat_csv$y == dat$y), all(dat_csv$person == dat$person), all(dat_csv$item == dat$item))
cen <- read.csv(file.path(ref_dir, "centre.csv"))
ref <- read.csv(file.path(ref_dir, "r_ref.csv"))

out <- list(tag = tag, n = c(max(dat$person), max(dat$item)), chunks = n_chunk, threads = n_threads,
  torch = as.character(packageVersion("torch")))
t0 <- proc.time()[[3]]
model <- jaba(tppcm_random, dat)
out$sec_jaba_build <- proc.time()[[3]] - t0
out$rss_after_build_gb <- rss_gb()
p_hat <- ref$p[ref$point == "p0"]
names(p_hat) <- names(model$obj$par)
t0 <- proc.time()[[3]]
o <- jt_adaptive_obj(model, p_hat, 10, n_chunk)
out$sec_obj <- proc.time()[[3]] - t0
o$set_centre(cen$mode, Matrix::Diagonal(x = cen$h))
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  f <- o$fn(p)
  g <- as.vector(o$gr(p))
  rr <- ref[ref$point == lab, ]
  out[[paste0("val_", lab)]] <- c(fn_rel = abs(f - rr$fn[1]) / abs(rr$fn[1]), gr_abs_max = max(abs(g - rr$gr)),
    fn = f, fn_ref = rr$fn[1])
}
o$fn(p_hat)
reset_hwm()
times <- numeric(5)
for (kk in 1:5) {
  t0 <- proc.time()[[3]]
  p <- p_hat + 0.01 * kk
  o$fn(p)
  o$gr(p)
  times[kk] <- proc.time()[[3]] - t0
}
out$fn_gr_peak_gb <- hwm_gb()
out$fresh_fn_gr_s <- times
out$fresh_fn_gr_median_s <- median(times)
times <- numeric(5)
for (kk in 1:5) {
  t0 <- proc.time()[[3]]
  o$fn(p_hat - 0.01 * kk)
  times[kk] <- proc.time()[[3]] - t0
}
out$fresh_fn_only_median_s <- median(times)
out$stats <- mget(ls(o$jt_stats), envir = o$jt_stats)
str(out)
saveRDS(out, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/check_%s.rds", tag))
