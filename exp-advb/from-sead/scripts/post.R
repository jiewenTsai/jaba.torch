# 2026-12-18：模式擬合之後的時間花在哪。用法：BN=<N> Rscript post.R <model>
.libPaths(c("<scratch>/os/lib35", .libPaths()))
suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
setwd("<scratch>/b6")
source("models.R")
mod <- commandArgs(TRUE)[1]
bn <- Sys.getenv("BN")
out <- sprintf("<scratch>/prof/%s_N%s", mod, bn)
rss <- function() as.numeric(sub(".*VmHWM:\\s*(\\d+).*", "\\1", paste(grep("VmHWM", readLines("/proc/self/status"), value = TRUE), collapse = ""))) / 1e6
d <- if (mod == "c") make_data_c() else make_data(mod)
dat <- d$dat
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
Rprof(paste0(out, "_fit.prof"), interval = 0.05)
t0 <- proc.time()[[3]]
fit <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = model_inits(mod, dat)))
t_fit <- proc.time()[[3]] - t0
Rprof(NULL)
cat(sprintf("STEP fit %.1f s | peak %.2f GB\n", t_fit, rss()))
step <- function(tag, expr) {
  Rprof(sprintf("%s_%s.prof", out, tag), interval = 0.05)
  t0 <- proc.time()[[3]]
  r <- tryCatch(force(expr), error = \(e) conditionMessage(e))
  Rprof(NULL)
  cat(sprintf("STEP %s %.1f s | peak %.2f GB%s\n", tag, proc.time()[[3]] - t0, rss(), if (is.character(r)) paste(" | ERROR", substr(r, 1, 200)) else ""))
  invisible(r)
}
step("ranef_plain", jaba_ranef(fit, tmc = FALSE, outer_uncertainty = FALSE))
step("ranef_tmc", jaba_ranef(fit, tmc = TRUE, outer_uncertainty = FALSE))
step("ranef_outer", jaba_ranef(fit, tmc = FALSE, outer_uncertainty = TRUE))
step("ranef_full", jaba_ranef(fit, tmc = TRUE, outer_uncertainty = TRUE))
for (tag in c("fit", "ranef_full", "ranef_outer", "ranef_tmc")) {
  s <- summaryRprof(sprintf("%s_%s.prof", out, tag))
  cat("\n== ", tag, " total ", s$sampling.time, "\n")
  bt <- s$by.total
  print(head(bt[!grepl("^\"(step|force|tryCatch|doTryCatch|eval|suppressWarnings|withCallingHandlers|lapply|FUN|vapply|do.call)", rownames(bt)), c("total.time", "total.pct", "self.time")], 45))
}
