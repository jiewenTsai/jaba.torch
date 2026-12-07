# 任務 Z1 審查第 4 項：R1（TD37）獨立重跑 5 案，用 179d956 之後的預設（自動批數）；另跑 g040 一次。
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
probe <- function(model, label, id) {
  p0 <- model$obj$par
  out <- NULL
  for (pn in c("p1", "p2")) {
    p <- if (pn == "p1") p0 else 1.01 * p0 + 0.01
    gt <- as.numeric(model$obj$gr(p))
    ft <- as.numeric(model$obj$fn(p))
    for (tol in c(1e-12, 1e-8)) {
      options(jaba.torch_inner_tol = tol)
      o <- torch_laplace_obj(model, p)
      nch <- length(get("chunks", environment(o$fn)))
      go <- as.numeric(o$gr(p))
      fo <- as.numeric(o$fn(p))
      d <- abs(go - gt)
      out <- rbind(out, data.frame(id = id, module = label, point = pn, tol = tol, n_chunk = nch,
        fn_rel = abs(fo - ft) / max(1, abs(ft)), c1 = max(d) / max(max(abs(gt)), 1), c2 = max(d / pmax(abs(gt), 1))))
    }
  }
  options(jaba.torch_inner_tol = NULL)
  out
}
res <- NULL
for (id in c("g023", "g098", "g238", "g319", "g408")) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case, "tmb")
  if (isTRUE(r$is_cut)) {
    fr <- suppressWarnings(suppressMessages(run_case(case, a)))
    res <- rbind(res, probe(fr$modular$stage1$model, "stage1", id), probe(fr$model, "stage2", id))
  } else {
    b <- a
    b$method <- NULL
    b$control <- NULL
    if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
    m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
    res <- rbind(res, probe(m, "m", id))
  }
}
print(res, digits = 3)
agg <- aggregate(cbind(c1, c2, fn_rel) ~ id + tol, res, max)
print(agg, digits = 3)
cat("TD37 verdict (inner 1e-12): c1 > 1e-10 in", sum(agg$c1[agg$tol == 1e-12] > 1e-10), "cases; c2 > 1e-6 in",
  sum(agg$c2[agg$tol == 1e-12] > 1e-6), "cases\n")
utils::write.csv(res, "lab/research/review/taskZ1/z1_r1_5.csv", row.names = FALSE)

# g040 一次：TMB 與 torch 各 ML 重播
r <- reg[reg$id == "g040", ]
case <- read_case(file.path(gdir, r$path), "g040", ns_fork)
for (eng in c("tmb", "torch")) {
  msgs <- character()
  f <- tryCatch(withCallingHandlers(suppressWarnings(run_case(case, ml_args(case, eng))),
    message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") }),
    error = function(e) e)
  cat("\ng040", eng, ":", if (inherits(f, "error")) paste("ERROR:", conditionMessage(f)) else
    sprintf("nll %.6f conv %s gate %s", f$nll, f$convergence, mode_gate(f$opt$polish)), "\n")
  cat("  messages:", paste(msgs, collapse = " || "), "\n")
}
