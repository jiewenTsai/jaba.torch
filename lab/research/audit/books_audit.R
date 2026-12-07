# Evaluate one book script expression by expression, building models but never fitting:
# jaba() is wrapped (record + probe; method = is dropped and the call then stops), the estimators are stubs that
# build (model_or_build) and stop. Writes are disabled. Output: books_probe/<book>__<script>.rds
# usage: Rscript books_audit.R <script.R>
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
snap <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap"
out_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
suppressMessages(pkgload::load_all(snap, quiet = TRUE))
source(file.path(out_dir, "probe.R"))
script <- commandArgs(trailingOnly = TRUE)[1]
tag <- paste(basename(dirname(script)), sub("[.]R$", "", basename(script)), sep = "__")
dir.create(file.path(out_dir, "books_probe"), showWarnings = FALSE)
out_file <- file.path(out_dir, "books_probe", paste0(tag, ".rds"))

rec <- new.env()
rec$rows <- list()
rec$codes <- list()
rec$expr <- NA_character_
save_rec <- function() saveRDS(list(rows = rec$rows, codes = rec$codes), out_file)

code_text <- function(model) {
  bugs <- model$source$bugs %||% model$code
  paste(deparse(bugs, width.cutoff = 200L), collapse = "\n")
}

orig_jaba <- get("jaba", envir = asNamespace("jaba"))
jaba_formals <- names(formals(orig_jaba))
wrapped <- function(...) {
  args <- list(...)
  meth <- args$method
  args$method <- NULL
  # estimator settings given with method = are not build arguments
  if (!is.null(names(args))) args <- args[names(args) == "" | names(args) %in% jaba_formals]
  t0 <- proc.time()[["elapsed"]]
  mod <- do.call(orig_jaba, args, quote = TRUE)
  sec <- proc.time()[["elapsed"]] - t0
  t1 <- proc.time()[["elapsed"]]
  r <- tryCatch({
    if (is.null(mod$obj)) stop("no model object (", paste(class(mod), collapse = "/"), ")")
    probe_model(mod)
  }, error = function(e) list(err = conditionMessage(e)))
  r$probe_sec <- proc.time()[["elapsed"]] - t1
  r$build_sec <- sec
  r$class <- if (is.null(r$err)) class_of(r) else NA_character_
  i <- length(rec$rows) + 1
  rec$rows[[i]] <- c(list(file = tag, test = rec$expr, call = i), r)
  rec$codes[[paste(tag, rec$expr, i, sep = " | ")]] <- if (!is.null(mod$code)) code_text(mod) else NA_character_
  save_rec()
  cat(sprintf("AUDIT model %d: class %s, n_lap %s, max_block %s, build %.1f s\n", i, r$class,
    format(r$n_lap), format(r$max_block), sec))
  if (!is.null(meth)) stop("audit: fit skipped")
  mod
}
set_jaba <- function(f) {
  assignInNamespace("jaba", f, "jaba")
  pkg_env <- as.environment("package:jaba")
  unlockBinding("jaba", pkg_env)
  assign("jaba", f, envir = pkg_env)
  lockBinding("jaba", pkg_env)
}
set_jaba(wrapped)

# estimator stubs: build (records through jaba()) and stop
stub <- function(caller, bayes = FALSE) {
  function(model, data = NULL, ...) {
    args <- list(...)
    real <- get(caller, envir = asNamespace("jaba"))
    keep <- setdiff(names(formals(real)), c("model", "data", "..."))
    if (!is.null(names(args))) args <- args[!names(args) %in% keep]
    if (inherits(model, "jaba_fit")) model <- model$model
    if (!inherits(model, "jaba_model")) jaba:::model_or_build(model, data, args, caller, bayes = bayes)
    stop("audit: fit skipped")
  }
}
env <- new.env(parent = globalenv())
env$jaba_ml <- stub("jaba_ml")
env$jaba_elgm <- stub("jaba_elgm", bayes = TRUE)
env$jaba_mcmc <- stub("jaba_mcmc", bayes = TRUE)
env$jaba_vi <- stub("jaba_vi")
env$jaba_aghq <- function(...) stop("audit: fit skipped")
env$jaba_stan <- function(...) stop("audit: fit skipped")
env$jaba_mh <- function(...) stop("audit: fit skipped")
env$write.csv <- function(...) invisible(NULL)
env$write_csv <- function(...) invisible(NULL)
env$saveRDS <- function(...) invisible(NULL)

run_file <- function(path) {
  exprs <- parse(path, keep.source = FALSE)
  for (k in seq_along(exprs)) {
    e <- exprs[[k]]
    txt <- paste(deparse(e, width.cutoff = 120L), collapse = " ")
    if (grepl("load_all", txt)) next
    if (is.call(e) && identical(e[[1]], as.name("source"))) {
      src <- eval(e[[2]], env)
      src <- file.path(snap, "bench/books", basename(dirname(src)), basename(src))
      cat("AUDIT source ", src, "\n")
      run_file(src)
      next
    }
    rec$expr <- paste0(path_tag(path), "#", k, ": ", substr(txt, 1, 100))
    res <- tryCatch(withCallingHandlers(eval(e, env), warning = function(w) invokeRestart("muffleWarning")),
      error = function(err) err)
    if (inherits(res, "error") && !grepl("audit: fit skipped", conditionMessage(res))) {
      cat(sprintf("AUDIT expr %d error: %s\n", k, substr(conditionMessage(res), 1, 200)))
    }
  }
}
path_tag <- function(p) sub("[.]R$", "", basename(p))
t0 <- proc.time()[["elapsed"]]
run_file(script)
save_rec()
cat(sprintf("AUDIT done %s: %d models, %.0f s\n", tag, length(rec$rows), proc.time()[["elapsed"]] - t0))
