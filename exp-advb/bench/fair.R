# 對等的基準比較（對抗審查 M4）：兩邊都從 jaba 語法出發，量同樣的內容（建立、擬合、標準誤、求積檢查、自然尺度的報告），一次只跑一個行程
# 用法：BN=<N> Rscript bench/fair.R <model> <ref 或 new> <lumos library> <jaba.torch library>
args <- commandArgs(TRUE)
.libPaths(c(args[3], args[4], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
torch::torch_set_num_threads(1L)
source("from-sead/scripts/bench_models.R")
mod <- args[1]
arm <- args[2]
rss <- function(key = "VmHWM") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
dat <- make_data(mod)$dat
inits <- model_inits(mod, dat)
t0 <- proc.time()[[3]]
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
if (arm == "ref") {
  options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
  fit <- suppressWarnings(jaba_fit(jm, dat, method = "ml", inits = inits))
  value <- fit$nll
  rows <- nrow(fit$summary_orig)
} else {
  for (f in c("engine", "psi", "post", "cpp", "tape", "flow", "gen")) source(sprintf("R/%s.R", f))
  fit <- advb_from_jaba(jm, dat, inits = inits) |> advb_setup() |> advb_fit(chunk = 2000L, se = TRUE, callbacks = list(advb_callback_quad_check()))
  value <- fit$value
  rows <- nrow(advb_report(fit))
}
cat(sprintf("FAIR %s %s N %s | total %.1f s | objective %.4f | report rows %d | peak %.3f GB\n", arm, mod, Sys.getenv("BN"), proc.time()[[3]] - t0, value, rows, rss()))
