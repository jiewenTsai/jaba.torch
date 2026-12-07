# mem_cycle.R 加上 finalizer：每個物件的 torch_stats 環境（物件的閉包都抓著它）被 GC 收走時計數，
# 直接看物件有沒有被釋放，不只看 RSS（libtorch 的配置器會留著快取）。
# TD-Q：建模加刪除 5 輪的記憶體（jaba a54007f 修掉 louis 的磁帶循環參考；看 torch 版有沒有類似的洩漏）。
# TPPCM 400 × 10，在 p0 用 adaptive_obj() 建 Laplace 層物件，算一次 fn、gr，刪掉、gc()，記 VmRSS。
# 用法：JABA_SRC=<jaba.torch 根目錄> bash run.sh mem_cycle.R <torch|louis> [rounds]
args <- commandArgs(trailingOnly = TRUE)
engine <- args[1]
rounds <- if (length(args) >= 2) as.integer(args[2]) else 5L
Sys.setenv(NP = 400, NI = 10)
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
torch::torch_set_num_threads(1L)
rss <- function() as.numeric(gsub("[^0-9]", "", grep("^VmRSS:", readLines("/proc/self/status"), value = TRUE))) / 1e6
model <- jaba(tppcm_random, dat)
model$laplace_engine <- engine
model$torch_control <- torch_control(list(chunks = 4))
model$sr_units <- sr_unit_info(model)
p <- model$obj$par
invisible(gc())
cat(sprintf("%s round 0: RSS %.3f GB\n", engine, rss()))
n_freed <- 0L
for (r in seq_len(rounds)) {
  o <- adaptive_obj(model, p, 10)
  st_env <- if (!is.null(o$torch_stats)) o$torch_stats else environment(o$fn)
  reg.finalizer(st_env, function(e) n_freed <<- n_freed + 1L)
  rm(st_env)
  f <- o$fn(p)
  g <- o$gr(p)
  rm(o)
  invisible(gc())
  invisible(gc())
  cat(sprintf("%s round %d: RSS %.3f GB  freed %d of %d  (fn %.6f)\n", engine, r, rss(), n_freed, r, f))
}
