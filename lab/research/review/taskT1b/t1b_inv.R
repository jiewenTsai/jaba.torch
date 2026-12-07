# prep_T1b 第 1 項：golden 裡「求積 + Laplace」（registry torch_layers == "laplace+quad"）的案例，現在指定 torch 實際走哪條路。
# 每案：ML 重播（同 d1_check.R），TMB 一次、torch 一次；記下 torch 的錯誤、是否用到 torch（torch_state$used）、nll、時間、
# 求積是否適應性（model$sr_adaptive）、Laplace 元素數。用法：Rscript t1b_inv.R <id> <out.csv>（逐案一個行程，外面加 timeout）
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
id <- cargs[1]
out_csv <- cargs[2]
r <- reg[reg$id == id, ]
case <- read_case(file.path(gdir, r$path), id, ns_fork)
fit_one <- function(engine) {
  a <- ml_args(case, engine)
  torch_state$used <- FALSE
  t0 <- proc.time()[[3]]
  f <- tryCatch(suppressWarnings(suppressMessages(run_case(case, a))), error = function(e) e)
  sec <- proc.time()[[3]] - t0
  if (inherits(f, "error")) {
    return(list(ok = FALSE, msg = substr(strsplit(conditionMessage(f), "\n")[[1]][1], 1, 200), sec = sec,
      used = isTRUE(torch_state$used)))
  }
  m <- f$model
  ob <- m$obj
  list(ok = TRUE, msg = "", sec = sec, used = isTRUE(torch_state$used), nll = f$nll,
    adaptive = !is.null(m$sr_adaptive), n_lap = length(m$layers$random), lap = paste(m$layers$random, collapse = " "),
    sr = paste(m$layers$sr, collapse = " "), obj_class = paste0(paste(class(ob), collapse = "/"), ":backend=", ob$jaba_louis$backend %||% "none", ":k=", ob$jaba_louis$k %||% NA),
    louis = isTRUE(tryCatch(is_louis(ob), error = function(e) FALSE)),
    torch_obj = isTRUE(tryCatch(is_torch_laplace(ob), error = function(e) FALSE)) ||
      grepl("torch", paste(class(ob), names(ob), collapse = " ")),
    k_rand = length(ob$env$random %||% integer(0)), is_cut = !is.null(f$modular))
}
tm <- fit_one("tmb")
to <- fit_one("torch")
row <- data.frame(id = id, test = substr(r$test, 1, 70), is_cut = isTRUE(r$is_cut),
  tmb_ok = tm$ok, tmb_sec = tm$sec, tmb_nll = tm$nll %||% NA, adaptive = tm$adaptive %||% NA,
  lap = tm$lap %||% NA, sr = tm$sr %||% NA, k_rand_tmb = tm$k_rand %||% NA,
  torch_ok = to$ok, torch_used = to$used, torch_sec = to$sec, torch_nll = to$nll %||% NA,
  torch_louis = to$louis %||% NA, torch_class = to$obj_class %||% NA, torch_msg = to$msg,
  tmb_msg = tm$msg)
row$dnll <- row$torch_nll - row$tmb_nll
cat(sprintf("%s tmb %s %.1fs nll %.6f adaptive %s | torch %s used %s %.1fs dnll %.2e | %s\n", id, tm$ok, tm$sec,
  row$tmb_nll, row$adaptive, to$ok, to$used, to$sec, row$dnll, to$msg))
utils::write.table(row, out_csv, sep = ",", append = file.exists(out_csv), col.names = !file.exists(out_csv),
  row.names = FALSE)
