# S2 step 4b: build (not fit) the models of snap/bench/books and classify their generated code.
# Each script is run statement by statement in its own environment; load_all() of the live worktree is skipped
# (the snapshot is loaded once), statements that write files or fit hand-written RTMB models are skipped,
# jaba() drops `method` (build only), and the fit functions stop right after their model is built.
Sys.setenv(OPENBLAS_NUM_THREADS = "1")
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap", quiet = TRUE))
suppressMessages(library(tidyverse))
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_lib.R")
out_file <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_books.csv"
book_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap/bench/books"

scan <- new.env()
scan$script <- NA_character_
scan$idx <- 0L
scan$rows <- list()
orig_jaba <- get("jaba", envir = asNamespace("jaba"))
orig_mob <- get("model_or_build", envir = asNamespace("jaba"))
wrapped <- function(...) {
  a <- list(...)
  a$method <- NULL
  t0 <- proc.time()[["elapsed"]]
  mod <- do.call(orig_jaba, a, quote = TRUE)
  scan$idx <- scan$idx + 1L
  cl <- tryCatch(classify_model(mod), error = function(e) NULL)
  if (!is.null(cl)) {
    scan$rows[[length(scan$rows) + 1]] <- cbind(data.frame(script = scan$script, call = scan$idx,
      sec_build = proc.time()[["elapsed"]] - t0), cl)
  }
  mod
}
mob_stop <- function(model, data, args, caller, bayes = FALSE) {
  if (!inherits(model, "jaba_model")) orig_mob(model, data, args, caller, bayes)
  stop("s2: fit skipped after build")
}
set_ns <- function(name, f) {
  assignInNamespace(name, f, "jaba")
  pkg_env <- as.environment("package:jaba")
  if (exists(name, envir = pkg_env, inherits = FALSE)) {
    unlockBinding(name, pkg_env)
    assign(name, f, envir = pkg_env)
    lockBinding(name, pkg_env)
  }
}
set_ns("jaba", wrapped)
set_ns("model_or_build", mob_stop)

skip_pat <- "load_all\\(|MakeADFun|nlminb|tmbstan|^source\\("
noop <- function(...) invisible(NULL)
writers <- c("write.csv", "write_csv", "saveRDS", "ggsave", "sink", "writeLines", "dir.create", "png", "pdf",
  "write_rds", "write.table", "capture.output")
scripts <- list.files(book_dir, pattern = "[.]R$", recursive = TRUE, full.names = TRUE)
scripts <- scripts[grepl("/(bugs|depaoli|inla_book|irt_extra|kaplan|kruschke|rethinking)/", scripts)]
log_rows <- list()
for (s in scripts) {
  scan$script <- sub(paste0(book_dir, "/"), "", s)
  scan$idx <- 0L
  n0 <- length(scan$rows)
  ex <- tryCatch(parse(s), error = function(e) NULL)
  env <- new.env(parent = globalenv())
  for (w in writers) assign(w, noop, envir = env)
  n_err <- 0L
  t0 <- proc.time()[["elapsed"]]
  for (e in ex) {
    txt <- paste(deparse(e, width.cutoff = 500), collapse = " ")
    if (grepl(skip_pat, txt)) next
    setTimeLimit(elapsed = 300, transient = TRUE)
    r <- tryCatch(eval(e, env), error = function(err) structure(conditionMessage(err), class = "s2err"))
    setTimeLimit(elapsed = Inf)
    if (inherits(r, "s2err")) n_err <- n_err + 1L
  }
  cat(sprintf("%-45s %2d models, %2d statements stopped, %6.1f s\n", scan$script, length(scan$rows) - n0, n_err,
    proc.time()[["elapsed"]] - t0))
  cur <- do.call(rbind, scan$rows)
  if (!is.null(cur)) utils::write.csv(cur, out_file, row.names = FALSE)
}
