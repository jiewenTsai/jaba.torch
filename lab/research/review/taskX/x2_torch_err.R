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
# 任務 X 第 2 項：g015、g016、g023、g319 的 torch 求值錯誤，在固定 φ 直接呼叫 torch 物件，取原始錯誤與呼叫堆疊
for (id in c("g015", "g319")) {
  case <- read_case(file.path(gdir, reg$path[reg$id == id]), id, ns_fork)
  a <- ml_args(case, "tmb")
  a$method <- NULL
  a$control <- NULL
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE)))
  m$obj <- m$tmb_obj %||% m$obj
  p <- m$obj$par
  cat("\n==", id, " n_par", length(p), " random:", paste(unique(names(m$obj$env$par[m$obj$env$random])), collapse = " "),
    " layers$random:", paste(m$layers$random, collapse = " "), "\n")
  cat("data names:", paste(names(m$obj$env$data), collapse = " "), "\n")
  cat("data classes:", paste(vapply(m$obj$env$data, \(x) class(x)[1], ""), collapse = " "), "\n")
  r <- tryCatch(withCallingHandlers({
    o <- torch_laplace_obj(m, p)
    c(fn = as.numeric(o$fn(p)), tmb = as.numeric(m$obj$fn(p)))
  }, error = function(e) {
    cs <- sys.calls()
    cat("R calls (innermost last):\n")
    for (cl in tail(cs, 14)) cat("  ", substr(paste(deparse(cl), collapse = " "), 1, 170), "\n")
  }), error = function(e) {
    cat("ERROR:", substr(conditionMessage(e), 1, 200), "\n")
    NULL
  })
  print(r)
}
