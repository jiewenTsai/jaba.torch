# S2 step 4: run the snapshot's test suite (as bench/golden/golden.R does) and classify every model built by
# jaba(). Single process. Run with cwd = the snapshot root. Output: s2/scan_golden.csv
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
suppressMessages(pkgload::load_all(".", quiet = TRUE))
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_lib.R")
out_file <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/scan_golden.csv"

gold <- new.env()
gold$file <- NA_character_
gold$test <- NA_character_
gold$idx <- 0L
gold$rows <- list()
GoldenReporter <- R6::R6Class("GoldenReporter", inherit = testthat::Reporter, public = list(
  start_file = function(filename) gold$file <- basename(filename),
  start_test = function(context, test) {
    gold$test <- test
    gold$idx <- 0L
    set.seed(20261205)
  }
))
orig_jaba <- get("jaba", envir = asNamespace("jaba"))
wrapped <- function(...) {
  mod <- orig_jaba(...)
  gold$idx <- gold$idx + 1L
  m <- if (!is.null(mod$obj)) mod else mod$model
  cl <- tryCatch(classify_model(m), error = function(e) NULL)
  if (!is.null(cl)) {
    gold$rows[[length(gold$rows) + 1]] <- cbind(data.frame(file = gold$file, test = gold$test, call = gold$idx), cl)
  }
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
t0 <- proc.time()[["elapsed"]]
rep <- testthat::MultiReporter$new(list(testthat::SilentReporter$new(), GoldenReporter$new()))
test_files <- list.files("tests/testthat", pattern = "^test.*[.][rR]$", full.names = TRUE)
rows <- list()
for (path in test_files) {
  gold$rows <- list()
  t1 <- proc.time()[["elapsed"]]
  res <- tryCatch(testthat::test_file(path, reporter = rep, stop_on_failure = FALSE, load_package = "none"),
    error = function(e) NULL)
  rows <- c(rows, gold$rows)
  cat(sprintf("%-40s %3d models %6.1f s\n", basename(path), length(gold$rows), proc.time()[["elapsed"]] - t1))
  cur <- do.call(rbind, rows)
  utils::write.csv(cur, out_file, row.names = FALSE)
}
set_jaba(orig_jaba)
cat(sprintf("%d models in %.0f s\n", nrow(cur), proc.time()[["elapsed"]] - t0))
