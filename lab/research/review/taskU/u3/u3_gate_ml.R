# 任務 U3：freeze_5028497 裡 conv = 0 而沒有記 decrement 的 ML 案（nlminb 自己收斂，jaba 不跑 newton_check），
# 用 5028497 快照重跑，在 jaba 回傳的估計值上獨立算 Newton decrement，看眾數閘門（≤ 1e-5）是否過
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
g <- file.path(root, "checks/golden")
suppressMessages(pkgload::load_all(file.path(g, "jaba_5028497"), quiet = TRUE))
ns <- environment(jaba)
fp <- read.csv(file.path(g, "freeze_5028497.csv"), stringsAsFactors = FALSE)
reg <- read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
x <- merge(fp, reg[, c("id", "path", "replay", "method", "file")], by = "id")
todo <- x[!is.na(x$conv) & x$conv == 0 & is.na(x$nu_after) & x$replay == "fit", ]
cat("candidates:", nrow(todo), "\n")
ids <- if (length(commandArgs(TRUE))) strsplit(commandArgs(TRUE)[1], ",")[[1]] else todo$id
one <- function(id) {
  case <- readRDS(file.path(g, x$path[x$id == id]))
  a <- case$args
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  t0 <- proc.time()[["elapsed"]]
  r <- tryCatch({
    entry <- if (exists("jaba_build_code", envir = ns)) get("jaba_build_code", envir = ns) else jaba
    fit <- suppressWarnings(suppressMessages(do.call(entry, a, quote = TRUE)))
    obj <- if (!is.null(fit$obj)) fit$obj else fit$model$obj
    par <- if (!is.null(fit$opt$par)) fit$opt$par else obj$env$last.par.best[-obj$env$random]
    lo <- if (!is.null(fit$model$lower)) fit$model$lower else rep(-Inf, length(par))
    up <- if (!is.null(fit$model$upper)) fit$model$upper else rep(Inf, length(par))
    free <- !get("at_bound", ns)(par, lo, up, tol = 1e-4)
    h <- get("outer_hessian", ns)(obj, par, which(free))
    gr <- as.numeric(obj$gr(par))[free]
    nu <- get("newton_decrement", ns)(gr, h)
    c(n_par = length(par), n_free = sum(free), conv = fit$opt$convergence %||% NA, nu = nu, max_g = max(abs(gr)))
  }, error = function(e) {
    message(id, ": ", conditionMessage(e))
    c(n_par = NA, n_free = NA, conv = NA, nu = NA, max_g = NA)
  })
  out <- data.frame(id = id, method = x$method[x$id == id], t(r), sec = proc.time()[["elapsed"]] - t0)
  print(out, row.names = FALSE, digits = 3)
  out
}
`%||%` <- function(a, b) if (is.null(a)) b else a
res <- do.call(rbind, lapply(ids, one))
saveRDS(res, file.path(root, "lab/research/review/taskU/u3/u3_gate_ml_pass2.rds"))
cat("\njudged", sum(!is.na(res$nu)), " pass (nu <= 1e-5):", sum(res$nu <= 1e-5, na.rm = TRUE),
  " fail:", sum(res$nu > 1e-5, na.rm = TRUE), " error:", sum(is.na(res$nu)), "\n")
print(res[!is.na(res$nu) & res$nu > 1e-5, ], row.names = FALSE, digits = 3)
