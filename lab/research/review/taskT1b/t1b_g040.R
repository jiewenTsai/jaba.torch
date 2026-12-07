cargs <- character()
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
# TE28：readRDS 會載入已安裝的 jaba、蓋掉分叉版的 S3 方法（SE 被污染）；每讀一案就登記回去
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
ns <- environment(jaba)
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

# ---- 重播（同 checks/golden/tools/ml_ref.R）----
is_cut_call <- function(x) is.call(x) && identical(x[[1]], as.name("cut"))
any_cut_se <- function(x) {
  if (!is.call(x)) return(FALSE)
  if (is_cut_call(x) && "se" %in% names(x)) return(TRUE)
  any(vapply(as.list(x)[-1], \(y) !is.null(y) && any_cut_se(y), logical(1)))
}
force_cut_se <- function(x, se) {
  if (!is.call(x)) return(x)
  if (is_cut_call(x)) x$se <- se
  for (i in seq_along(x)[-1]) if (!is.null(x[[i]])) x[[i]] <- force_cut_se(x[[i]], se)
  x
}
with_cut_se <- function(code, se) {
  if (!inherits(code, "jaba_dsl") || !is.call(code$expr) || any_cut_se(code$expr)) return(code)
  code$expr <- force_cut_se(code$expr, se)
  code
}
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$bayes <- NULL
  b
}
ml_args <- function(case, engine) {
  a <- case$args
  a[[1]] <- with_cut_se(a[[1]], "corrected")
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") a <- build_args(a)
  a$method <- "ml"
  ctrl <- a$control %||% list()
  ctrl$laplace_engine <- engine
  a$control <- ctrl
  a
}
run_case <- function(case, a) {
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  do.call(jaba_build_code, a, quote = TRUE)
}
rel <- function(a, b) abs(a - b) / max(1, abs(b))
`%||%` <- function(a, b) if (is.null(a)) b else a
# g040：torch 的 nll 比 TMB 低 163。兩邊的配適、眾數閘門、參數；在彼此的估計值上互相求 fn
r <- reg[reg$id == "g040", ]
case <- read_case(file.path(gdir, r$path), "g040", ns_fork)
print(case$args[[1]])
ft <- suppressWarnings(run_case(case, ml_args(case, "tmb")))
fo <- suppressWarnings(run_case(case, ml_args(case, "torch")))
for (f in list(ft, fo)) {
  cat("engine", f$model$laplace_engine %||% "tmb", "nll", sprintf("%.6f", f$nll), "conv", f$convergence, "max_grad", f$max_grad, "\n")
  print(round(f$par, 5))
  pol <- tryCatch(newton_polish(f$model, f$par), error = function(e) NULL)
  if (!is.null(pol)) cat("polish nu", pol$nu, "\n")
}
cat("TMB obj at torch par:", ft$model$obj$fn(fo$par), " torch obj at TMB par:", fo$model$obj$fn(ft$par), "\n")
cat("TMB obj at TMB par:", ft$model$obj$fn(ft$par), " torch obj at torch par:", fo$model$obj$fn(fo$par), "\n")
print(ft$quad_check); print(fo$quad_check)
r <- reg[reg$id == "x001", ]
case <- read_case(file.path(gdir, r$path), "x001", ns_fork)
e <- tryCatch(run_case(case, ml_args(case, "torch")), error = function(e) conditionMessage(e))
cat("\nx001 message:\n", e, "\n")
print(case$args[[1]])
