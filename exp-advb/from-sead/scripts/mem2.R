# 2026-12-18：擬合階段留住的記憶體在哪一步出現，各種求值各花多少時間。wk19 是加了量測的拋棄式複本
suppressMessages(pkgload::load_all("<scratch>/os/wk19", quiet = TRUE))
torch::torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
setwd("<scratch>/b6")
source("models.R")
mod <- commandArgs(TRUE)[1]
sead_rss("start")
dat <- make_data(mod)$dat
m <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
sead_rss("model built")
t0 <- proc.time()[[3]]
fit <- suppressWarnings(jaba_fit(m, dat, method = "map", inits = model_inits(mod, dat), se = FALSE)); if (!is.list(fit$opt)) fit$opt <- list()
el <- proc.time()[[3]] - t0
sead_rss("fit done")
st <- fit$objective$env$sead_state
cat(sprintf("TIME fit %.1f s | counts %s\n", el, paste(names(unlist(fit$opt[intersect(names(fit$opt), c("iterations", "evaluations", "counts"))])), unlist(fit$opt[intersect(names(fit$opt), c("iterations", "evaluations", "counts"))]), collapse = " ")))
for (k in names(st$n)) cat(sprintf("TIME mode %s | calls %d | total %.1f s | each %.3f s\n", k, st$n[[k]], st$t[[k]], st$t[[k]] / st$n[[k]]))
