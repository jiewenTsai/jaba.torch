# 任務 Z1 審查第 1 項：golden 的求積案例（registry 有 sr 的）用 TMB 做 ML 重播，記下 adaptive_ml 的 q 與 2q 檢查：
# 沒重配時讀 fit$quad_check；重配時從訊息 "(-logLik a with q, b with 2q)" 抓。看 |nll_2q − nll| 的分布（0.01–1 的灰色帶）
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
ids <- c("g040", "g168", "g194", "g195", "g197", "g361")
rows <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  msgs <- character()
  t0 <- proc.time()[[3]]
  f <- tryCatch(withCallingHandlers({
    case <- read_case(file.path(gdir, r$path), id, ns_fork)
    suppressWarnings(run_case(case, ml_args(case, "tmb")))
  }, message = function(m) {
    msgs <<- c(msgs, conditionMessage(m))
    invokeRestart("muffleMessage")
  }), error = function(e) e)
  sec <- proc.time()[[3]] - t0
  qc <- if (!inherits(f, "error")) f$quad_check else NULL
  cat(id, "MSG:", paste(msgs, collapse = " || "), "\n")
  hit <- grep("quadrature points per dimension the estimate would move", msgs, value = TRUE)
  q <- nll <- nll2 <- sse <- NA_real_
  refit <- length(hit) > 0
  if (refit) {
    v <- as.numeric(regmatches(hit[1], gregexpr("-?[0-9]+\\.?[0-9]*", sub(".*-logLik ", "", hit[1])))[[1]])
    nll <- v[1]; q <- v[2]; nll2 <- v[3]
    sse <- as.numeric(sub(".*would move ([-0-9.eNA+]+) joint.*", "\\1", hit[1]))
  } else if (!is.null(qc)) {
    gq <- function(nm) if (nm %in% names(qc)) qc[[nm]] else NA_real_
    q <- gq("q"); nll <- gq("nll"); nll2 <- gq("nll_2q"); sse <- gq("shift_se")
    msgs <- c(msgs, paste("qc names:", paste(names(qc), collapse = ","), paste(signif(unlist(qc), 8), collapse = ",")))
  }
  other <- grep("q/2|fewer|half|qc names", msgs, value = TRUE)
  rows[[id]] <- data.frame(id = id, layers = r$torch_layers, err = if (inherits(f, "error")) substr(conditionMessage(f), 1, 80) else "",
    q = q, nll = nll, nll_2q = nll2, dnll = abs(nll2 - nll), shift_se = sse, refit = refit,
    note = substr(paste(other, collapse = " | "), 1, 120), sec = sec)
  cat(sprintf("%s %-13s q %s dnll %.3g shift_se %.3g refit %s %s\n", id, r$torch_layers, q, abs(nll2 - nll), sse, refit,
    rows[[id]]$err))
}
out <- do.call(rbind, rows)
utils::write.csv(out, "lab/research/review/taskZ1/z1a_refit.csv", row.names = FALSE)
