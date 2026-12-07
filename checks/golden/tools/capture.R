# 從 jaba a5f2cd6 的測試組抽出每一次 jaba() 呼叫，存成可以單獨重跑的案例。
# 做法同 bench/golden/golden.R：包住 jaba()，每個測試開頭 set.seed(20261205)。多做的是把這次呼叫
# 已求值的引數與呼叫前的 .Random.seed 存起來，並當場算 golden 的兩個點（自我核對用）。
# 用法（cwd = a5f2cd6 的快照根目錄）：Rscript capture.R <out_dir> <part> <n_part>
args_cmd <- commandArgs(trailingOnly = TRUE)
out_dir <- args_cmd[1]
part <- as.integer(args_cmd[2])
n_part <- as.integer(args_cmd[3])
Sys.setenv(OPENBLAS_NUM_THREADS = "1", NOT_CRAN = "true")
suppressMessages(pkgload::load_all(".", quiet = TRUE))
dir.create(file.path(out_dir, "raw"), recursive = TRUE, showWarnings = FALSE)

gold <- new.env()
gold$file <- NA_character_
gold$test <- NA_character_
gold$idx <- 0L
gold$n <- 0L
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
probe <- function(obj) {
  p0 <- obj$par
  f0 <- tryCatch(as.numeric(obj$fn(p0)), error = function(e) NA_real_)
  f1 <- tryCatch(as.numeric(obj$fn(1.01 * p0 + 0.01)), error = function(e) NA_real_)
  invisible(obj$fn(p0))
  c(n_par = length(p0), fn_start = f0, fn_moved = f1)
}
tags_of <- function(mod) {
  m <- if (!is.null(mod$obj)) mod else mod$model
  lay <- m$layers
  data.frame(
    sr = paste(lay$sr, collapse = " "), random = paste(lay$random, collapse = " "),
    marginalize = paste(lay$marginalize, collapse = " "), bayes = isTRUE(m$bayes),
    quad_tape = paste(as.character(m$quad_tape %||% ""), collapse = " "),
    laplace_engine = paste(as.character(m$laplace_engine %||% ""), collapse = " "),
    is_cut = inherits(mod, "jaba_cut"), returned = class(mod)[1])
}
wrapped <- function(...) {
  a <- list(...)
  seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
  t0 <- proc.time()[["elapsed"]]
  mod <- orig_jaba(...)
  sec <- proc.time()[["elapsed"]] - t0
  gold$idx <- gold$idx + 1L
  gold$n <- gold$n + 1L
  obj <- if (!is.null(mod$obj)) mod$obj else mod$model$obj
  pr <- tryCatch(probe(obj), error = function(e) c(n_par = NA, fn_start = NA, fn_moved = NA))
  tg <- tryCatch(tags_of(mod), error = function(e) data.frame(returned = class(mod)[1]))
  raw <- sprintf("p%d_%04d.rds", part, gold$n)
  ok_save <- tryCatch({
    saveRDS(list(file = gold$file, test = gold$test, call = gold$idx, args = a, seed = seed,
      probe = pr, sec_call = sec, source_commit = "a5f2cd6"), file.path(out_dir, "raw", raw))
    TRUE
  }, error = function(e) FALSE)
  gold$rows[[length(gold$rows) + 1]] <- cbind(data.frame(file = gold$file, test = gold$test, call = gold$idx,
    raw = raw, saved = ok_save, n_par = pr[["n_par"]], fn_start = pr[["fn_start"]], fn_moved = pr[["fn_moved"]],
    sec_call = sec, method = if (is.null(a$method)) NA_character_ else as.character(a$method)[1]), tg)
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
test_files <- list.files("tests/testthat", pattern = "^test.*[.][rR]$", full.names = TRUE)
test_files <- test_files[order(file.size(test_files), decreasing = TRUE)]
test_files <- test_files[seq_along(test_files) %% n_part == (part - 1L)]
t0 <- proc.time()[["elapsed"]]
rows <- list()
for (path in test_files) {
  gold$rows <- list()
  t1 <- proc.time()[["elapsed"]]
  res <- tryCatch(testthat::test_file(path, reporter = rep, stop_on_failure = FALSE, load_package = "none"),
    error = function(e) NULL)
  rows <- c(rows, gold$rows)
  cat(sprintf("%-40s %3d calls %6.1f s\n", basename(path), length(gold$rows), proc.time()[["elapsed"]] - t1))
}
idx <- do.call(rbind, lapply(rows, \(r) {
  for (nm in setdiff(c("sr", "random", "marginalize", "bayes", "quad_tape", "laplace_engine", "is_cut"), names(r))) {
    r[[nm]] <- NA
  }
  r
}))
utils::write.csv(idx, file.path(out_dir, sprintf("capture_p%d.csv", part)), row.names = FALSE)
cat(sprintf("part %d: %d calls in %.0f s\n", part, nrow(idx), proc.time()[["elapsed"]] - t0))
