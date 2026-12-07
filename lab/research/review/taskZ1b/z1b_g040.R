# 任務 Z1b 稽核第 4 項：g040 的 20 點停點不穩，是 torch 還是模式本身？(a) 兩個引擎各從 4 個起點以 20 點配適；(b) 同一個中心、同一個 φ，兩個引擎的 20 點 AGHQ 目標函數值
# 探測點：建模時的 obj$par 與 1.01 p + 0.01；cut 案例在 TMB 兩步配適的模組 1、第二步模式上各一次。內層 1e-12 判定、1e-8 記錄。
cargs <- commandArgs(trailingOnly = TRUE)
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
r <- reg[reg$id == "g040", ]
case <- read_case(file.path(gdir, r$path), "g040", ns_fork)
code <- case$args[[1]]
dat <- case$args$data
m20 <- suppressWarnings(suppressMessages(jaba_build_code(code, dat, sr_adaptive = 20)))
p0 <- m20$obj$par
cat("parameters:", paste(names(p0), collapse = " "), "\n")
set.seed(40)
starts <- c(list(p0), lapply(1:3, function(i) p0 + rnorm(length(p0), 0, 0.5)))
fits <- list()
for (eng in c("tmb", "torch")) for (s in seq_along(starts)) {
  msgs <- character()
  f <- tryCatch(withCallingHandlers(suppressWarnings(jaba_ml(m20, start = starts[[s]], control = list(laplace_engine = eng))),
    message = function(mm) { msgs <<- c(msgs, conditionMessage(mm)); invokeRestart("muffleMessage") }),
    error = function(e) e)
  if (inherits(f, "error")) {
    cat(sprintf("%s start %d: ERROR %s\n", eng, s, substr(conditionMessage(f), 1, 400)))
  } else {
    fits[[paste(eng, s)]] <- f
    cat(sprintf("%s start %d: nll %.4f gate %s | par %s\n", eng, s, f$nll, mode_gate(f$opt$polish),
      paste(sprintf("%s=%.3f", names(f$par), f$par), collapse = " ")))
  }
  if (length(msgs)) cat("   msgs:", substr(paste(msgs, collapse = " || "), 1, 600), "\n")
}
# (b) 同中心同 φ 的 20 點目標函數
centers <- list(start = p0)
tf <- Filter(function(f) grepl("^tmb", names(fits)[match(list(f), fits)]), fits)
if (length(fits)) {
  k1 <- names(fits)[grepl("^tmb", names(fits))]
  if (length(k1)) centers$tmb_fit <- fits[[k1[1]]]$par[names(p0)]
}
low <- p0
for (nm in names(low)) if (grepl("tau|sw", nm)) low[nm] <- -3
centers$low_var <- low
for (cn in names(centers)) {
  cpar <- centers[[cn]]
  vals <- c()
  for (eng in c("tmb", "torch")) {
    mm <- m20
    mm$laplace_engine <- eng
    o <- tryCatch(adaptive_obj(mm, cpar, 20), error = function(e) e)
    if (inherits(o, "error")) { vals[eng] <- NA; cat("  ", cn, eng, "obj error:", substr(conditionMessage(o), 1, 200), "\n"); next }
    pts <- list(cpar, cpar + 0.05, cpar - 0.05)
    vals <- c(vals, setNames(vapply(pts, function(p) as.numeric(o$fn(p)), 0), paste(eng, 1:3)))
  }
  cat(sprintf("center %-8s: %s\n", cn, paste(sprintf("%s=%.6f", names(vals), vals), collapse = " ")))
}
