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
# 任務 X 第 1 項：R1 g098 的第一個探測點（TMB 配適後物件上的 obj$par），量 TMB 的 |gr| 與 torch 對 TMB 的相對差
case <- read_case(file.path(gdir, reg$path[reg$id == "g098"]), "g098", ns_fork)
fr <- suppressWarnings(suppressMessages(run_case(case, ml_args(case, "tmb"))))
md <- fr$model
md$obj <- md$tmb_obj %||% md$obj
p <- md$obj$par
cat("p (obj$par after the TMB fit):", signif(p, 6), "\n")
cat("same as fit$par?", isTRUE(all.equal(unname(p), unname(fr$par))), " max|p - fit$par|", signif(max(abs(p - fr$par)), 3), "\n")
for (rep_i in 1:2) {
  o <- torch_laplace_obj(md, md$obj$par, n_chunk = 8L)
  for (pt in list(first = p, second = 1.01 * p + 0.01)) {
    fr_v <- as.numeric(md$obj$fn(pt))
    g_r <- as.numeric(md$obj$gr(pt))
    g_t <- as.numeric(o$gr(pt))
    d <- abs(g_t - g_r)
    cat(sprintf("rep %d: |gr tmb| max %.4g min %.4g; max abs diff %.4g (at element %d, |g| there %.4g); rel to max|g| %.3g; max elementwise rel %.3g; fn rel %.3g\n",
      rep_i, max(abs(g_r)), min(abs(g_r)), max(d), which.max(d), abs(g_r[which.max(d)]), max(d) / max(abs(g_r)),
      max(d / pmax(abs(g_r), 1e-300)), abs(as.numeric(o$fn(pt)) - fr_v) / abs(fr_v)))
    print(signif(rbind(tmb = g_r, torch = g_t, diff = g_t - g_r), 6))
  }
}
