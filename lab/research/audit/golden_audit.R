# Run the snapshot's test suite (as bench/golden/golden.R does) and probe every model jaba() builds.
# Single process (no fork). Output: golden_probe.rds (rows + code texts)
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
snap <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap"
out_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
suppressMessages(pkgload::load_all(snap, quiet = TRUE))
source(file.path(out_dir, "probe.R"))
only <- commandArgs(trailingOnly = TRUE)

gold <- new.env()
gold$file <- NA_character_
gold$test <- NA_character_
gold$idx <- 0L
gold$rows <- list()
gold$codes <- list()

GoldenReporter <- R6::R6Class("GoldenReporter", inherit = testthat::Reporter, public = list(
  start_file = function(filename) {
    gold$file <- basename(filename)
  },
  start_test = function(context, test) {
    gold$test <- test
    gold$idx <- 0L
    set.seed(20261205)
  }
))

code_text <- function(model) {
  bugs <- model$source$bugs %||% model$code
  paste(deparse(bugs, width.cutoff = 200L), collapse = "\n")
}

orig_jaba <- get("jaba", envir = asNamespace("jaba"))
wrapped <- function(...) {
  mod <- orig_jaba(...)
  gold$idx <- gold$idx + 1L
  model <- if (!is.null(mod$obj)) mod else mod$model
  t0 <- proc.time()[["elapsed"]]
  r <- tryCatch({
    if (is.null(model) || is.null(model$obj)) stop("no model object (", paste(class(mod), collapse = "/"), ")")
    probe_model(model)
  }, error = function(e) list(err = conditionMessage(e)))
  r$probe_sec <- proc.time()[["elapsed"]] - t0
  r$class <- if (is.null(r$err)) class_of(r) else NA_character_
  key <- paste(gold$file, gold$test, gold$idx, sep = " | ")
  gold$rows[[length(gold$rows) + 1]] <- c(list(file = gold$file, test = gold$test, call = gold$idx), r)
  gold$codes[[key]] <- if (!is.null(model$code)) code_text(model) else NA_character_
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
rep <- testthat::MultiReporter$new(list(testthat::SilentReporter$new(), GoldenReporter$new()))
test_files <- list.files(file.path(snap, "tests/testthat"), pattern = "^test.*[.][rR]$", full.names = TRUE)
if (length(only) > 0) test_files <- test_files[basename(test_files) %in% only]
t_all <- proc.time()[["elapsed"]]
for (path in test_files) {
  t0 <- proc.time()[["elapsed"]]
  res <- tryCatch(testthat::test_file(path, reporter = rep, stop_on_failure = FALSE, load_package = "none"),
    error = function(e) {
      message("FILE ERROR ", basename(path), ": ", conditionMessage(e))
      NULL
    })
  cat(sprintf("%-40s %4d models so far, %.0f s\n", basename(path), length(gold$rows), proc.time()[["elapsed"]] - t0))
  saveRDS(list(rows = gold$rows, codes = gold$codes), file.path(out_dir, "golden_probe.rds"))
}
cat(sprintf("done: %d models, %.0f s\n", length(gold$rows), proc.time()[["elapsed"]] - t_all))
