# 2026-12-18：擬合階段的記憶體為何隨 N 成長。用法：BN=<N> CELLS=<格數> Rscript memn.R <model>
.libPaths(c("<scratch>/os/lib37", .libPaths()))
suppressMessages(library(jaba.torch))
torch::torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L, jaba.torch.sead_cells = as.numeric(Sys.getenv("CELLS", "2e5")))
setwd("<scratch>/b6")
source("models.R")
mod <- commandArgs(TRUE)[1]
st <- function(k) as.numeric(sub("\\D*(\\d+).*", "\\1", grep(k, readLines("/proc/self/status"), value = TRUE))) / 1e6
say <- function(tag) cat(sprintf("MEM %s | now %.2f GB | peak %.2f GB\n", tag, st("VmRSS"), st("VmHWM")))
say("start")
dat <- make_data(mod)$dat
say("data")
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
trace(stats::nlminb, quote(NULL), print = FALSE)
t0 <- proc.time()[[3]]
fit <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = model_inits(mod, dat), se = FALSE))
say(sprintf("fit without se (%.0f s, parts %s)", proc.time()[[3]] - t0, fit$objective$env$sead_parts %||% NA))
invisible(gc())
say("after gc")
o <- fit$objective
for (i in 1:3) invisible(o$gr(fit$par))
say("three more gradients")
