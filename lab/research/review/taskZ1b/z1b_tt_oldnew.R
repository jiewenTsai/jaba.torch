# 任務 Z1b 稽核第 1 項：舊 tt()（不 clone）與新 tt() 在同一串 φ 上的 fn、gr、眾數、內層步數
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
tt_new <- ns$tt
tt_old <- function(x) torch::torch_tensor(x, dtype = dt64())
environment(tt_old) <- ns
set_tt <- function(f) { unlockBinding("tt", ns); assign("tt", f, envir = ns); lockBinding("tt", ns) }
build_model <- function(id) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case, "tmb")
  if (isTRUE(r$is_cut)) {
    fr <- suppressWarnings(suppressMessages(run_case(case, a)))
    return(fr$model)
  }
  b <- a
  b$method <- NULL
  b$control <- NULL
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}
run_seq <- function(m, n_pts = 25L) {
  p0 <- m$obj$par
  o <- torch_laplace_obj(m, p0)
  e <- environment(o$fn)
  out <- NULL
  for (i in seq_len(n_pts)) {
    p <- p0 * (1 + 0.004 * sin(i)) + 0.004 * cos(i * seq_along(p0))
    junk <- lapply(1:200, function(z) runif(500))  # GC 壓力
    f <- tryCatch(as.numeric(o$fn(p)), error = function(err) NA_real_)
    g <- tryCatch(as.numeric(o$gr(p)), error = function(err) rep(NA_real_, length(p)))
    bb <- e$memo$b
    out[[i]] <- list(f = f, g = g, b = bb)
  }
  st <- e$stats
  list(pts = out, n_newton = st$n_newton, n_fail = st$n_fail, n_stall = st$n_stall_stop, n_inner = st$n_inner)
}
cmp <- function(A, B) {
  df <- abs(vapply(A$pts, `[[`, 0, "f") - vapply(B$pts, `[[`, 0, "f")) / pmax(1, abs(vapply(B$pts, `[[`, 0, "f")))
  dg <- vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$g - B$pts[[i]]$g)) / max(1, max(abs(B$pts[[i]]$g))), 0)
  db <- vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$b - B$pts[[i]]$b)), 0)
  c(f = max(df, na.rm = FALSE), g = max(dg), b = max(db))
}
ids <- if (length(cargs)) strsplit(cargs[1], ",")[[1]] else c("g024", "g098", "g219", "g243", "g318", "g235", "g244", "g408")
res <- NULL
for (id in ids) {
  m <- build_model(id)
  set_tt(tt_new)
  A <- run_seq(m)
  for (rep in 1:3) {
    set_tt(tt_old)
    B <- run_seq(m)
    set_tt(tt_new)
    d <- cmp(B, A)
    res <- rbind(res, data.frame(id = id, rep = rep, n_unit = length(m$obj$env$random), f_rel = d[["f"]], g_rel = d[["g"]], b_abs = d[["b"]],
      newton_new = A$n_newton, newton_old = B$n_newton, stall_new = A$n_stall, stall_old = B$n_stall))
  }
  print(tail(res, 3), digits = 3)
}
write.csv(res, "z1b_tt_oldnew.csv", row.names = FALSE)
cat("max f_rel", max(res$f_rel, na.rm = TRUE), " max g_rel", max(res$g_rel, na.rm = TRUE), " NA", sum(is.na(res$f_rel)), "\n")
cat("cases with newton-count difference:", sum(res$newton_new != res$newton_old), "of", nrow(res), "\n")
