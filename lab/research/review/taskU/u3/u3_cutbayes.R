# 任務 U3：cut bayes 的黃金案（g243、g285）在 a5f2cd6 與 5028497 快照下各跑一次，存後驗摘要，
# 看 newton_polish 是否改變 cut bayes 的輸出（黃金表只存 fn 探針，看不到摘要）
# 用法：Rscript u3_cutbayes.R <snapshot dir> <out.rds>
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
a <- commandArgs(TRUE)
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
g <- file.path(root, "checks/golden")
suppressMessages(pkgload::load_all(a[1], quiet = TRUE))
ns <- environment(jaba)
entry <- if (exists("jaba_build_code", envir = ns)) get("jaba_build_code", envir = ns) else jaba
reg <- read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
out <- lapply(c("g243", "g244", "g285"), \(id) {
  case <- readRDS(file.path(g, reg$path[reg$id == id]))
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  fit <- suppressWarnings(suppressMessages(do.call(entry, case$args, quote = TRUE)))
  list(id = id, class = class(fit), summary = fit$summary, log_ml = fit$log_ml, mode = fit$mode)
})
saveRDS(out, a[2])
for (o in out) cat(o$id, paste(o$class, collapse = "/"), "rows", NROW(o$summary), "\n")
