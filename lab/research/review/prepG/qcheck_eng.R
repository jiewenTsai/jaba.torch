# 任務 G：SR + Laplace 的 C1 案例，RTMB ML 的 quad_check（q 與 2q 的 nll 差）—— T1b 精度門檻的地板
Sys.setenv(NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(file.path(gdir, "jaba_a5f2cd6"), quiet = TRUE))
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
ids <- strsplit(commandArgs(TRUE)[1], ",")[[1]]
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(names(formals(jaba)), c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  unnamed <- which(nms == "" | is.na(nms))
  b <- c(a[unnamed], a[keep])
  b$bayes <- NULL
  b
}
extra <- list(x003 = list(control = list(laplace_engine = Sys.getenv("ENG", "louis"))), x005 = list(control = list(laplace_engine = Sys.getenv("ENG", "tmb"))))
out <- lapply(ids, \(id) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(gdir, r$path))
  a <- case$args
  m0 <- if (is.null(a$method)) NA_character_ else jaba:::match_method(a$method)
  if (is.na(m0) || m0 != "ml") a <- build_args(a)
  a$method <- "ml"
  for (nm in names(extra[[id]])) a[[nm]] <- extra[[id]][[nm]]
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  fit <- tryCatch(suppressWarnings(suppressMessages(do.call(jaba, a, quote = TRUE))), error = function(e) e)
  if (inherits(fit, "error")) return(data.frame(id = id, err = conditionMessage(fit)))
  qc <- fit$quad_check
  ref <- readRDS(file.path(gdir, "ml_ref", "full", paste0(id, ".rds")))
  d <- data.frame(id = id, engine = fit$laplace_engine %||% NA, nll = fit$nll, nll_ref = ref$nll,
    q = if (!is.null(qc)) qc[["q"]] else NA, nll_2q = if (!is.null(qc) && "nll_2q" %in% names(qc)) qc[["nll_2q"]] else NA,
    shift_se = if (!is.null(qc) && "shift_se" %in% names(qc)) qc[["shift_se"]] else NA, err = NA)
  d$d_2q <- d$nll_2q - d$nll
  print(d)
  d
})
res <- do.call(rbind, lapply(out, \(x) { for (nm in c("engine", "nll", "nll_ref", "q", "nll_2q", "shift_se", "d_2q")) if (is.null(x[[nm]])) x[[nm]] <- NA; x[, c("id", "engine", "nll", "nll_ref", "q", "nll_2q", "shift_se", "d_2q", "err")] }))
saveRDS(res, paste0("qcheck_", Sys.getenv("ENG", ""), "_", gsub(",", "_", commandArgs(TRUE)[1]), ".rds"))
print(res)
