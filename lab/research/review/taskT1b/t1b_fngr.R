# prep_T1b 第 2 項：D1 範圍內（d1_inventory.csv scope == "D1"）純 Laplace golden 的 fn + gr 時間，torch 對 TMB。
# 每案在兩個點（建模時的 obj$par，與 obj$par + 1e-3）交替求 fn 再求 gr（nlminb 的呼叫順序），重複 7 次取中位數。
# cut 案例：在 TMB 兩步配適後的第二步模式上量（模組 1 另量一次）。用法：Rscript t1b_fngr.R <ids 逗號分隔> <out.csv>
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
ids <- strsplit(cargs[1], ",")[[1]]
out_csv <- cargs[2]
n_rep <- 7L
# 一個樣本 = 連續 m 次 (fn, gr) 的平均；m 讓每個樣本至少約 50 ms（proc.time 的解析度是 1 ms）
time_pair <- function(o, p, m = 1L) {
  tf <- tg <- 0
  for (i in seq_len(m)) {
    t0 <- proc.time()[[3]]
    f <- o$fn(p)
    t1 <- proc.time()[[3]]
    g <- o$gr(p)
    t2 <- proc.time()[[3]]
    tf <- tf + t1 - t0
    tg <- tg + t2 - t1
  }
  c(fn = tf / m, gr = tg / m)
}
calib <- function(o, p) {
  t0 <- proc.time()[[3]]
  k <- 0L
  while (proc.time()[[3]] - t0 < 0.05) {
    o$fn(p)
    o$gr(p)
    k <- k + 1L
  }
  max(1L, k)
}
bench <- function(model, label, id) {
  p0 <- model$obj$par
  pts <- list(p0, p0 + 1e-3)
  tob <- torch_laplace_obj(model, p0)
  tmb <- model$obj
  # 暖身一次（torch 建圖、TMB 第一次內層）
  for (p in pts) { time_pair(tob, p); time_pair(tmb, p) }
  m_tmb <- calib(tmb, p0)
  m_tor <- calib(tob, p0)
  tt <- tm <- NULL
  for (r in seq_len(n_rep)) for (k in 1:2) {
    tm <- rbind(tm, time_pair(tmb, pts[[k]], m_tmb))
    tt <- rbind(tt, time_pair(tob, pts[[k]], m_tor))
  }
  sm <- rowSums(tm)
  st <- rowSums(tt)
  d <- data.frame(id = id, part = label, n_par = length(p0), n_rand = length(tmb$env$random),
    n_obs_rows = NA,
    tmb_ms = 1000 * median(sm), torch_ms = 1000 * median(st),
    tmb_fn_ms = 1000 * median(tm[, "fn"]), tmb_gr_ms = 1000 * median(tm[, "gr"]),
    torch_fn_ms = 1000 * median(tt[, "fn"]), torch_gr_ms = 1000 * median(tt[, "gr"]),
    tmb_ms_iqr = 1000 * IQR(sm), torch_ms_iqr = 1000 * IQR(st))
  d$ratio <- d$torch_ms / d$tmb_ms
  cat(sprintf("%s %-6s n_par %3d k %5d | TMB %8.2f ms  torch %8.2f ms  ratio %7.1f\n", id, label, d$n_par,
    d$n_rand, d$tmb_ms, d$torch_ms, d$ratio))
  d
}
rows <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case, "tmb")
  res <- tryCatch({
    if (isTRUE(r$is_cut)) {
      fr <- suppressWarnings(suppressMessages(run_case(case, a)))
      rbind(bench(fr$modular$stage1$model, "stage1", id), bench(fr$model, "stage2", id))
    } else {
      b <- a
      b$method <- NULL
      b$control <- NULL
      if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
      m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
      bench(m, "model", id)
    }
  }, error = function(e) { cat(id, "ERROR", conditionMessage(e), "\n"); NULL })
  if (!is.null(res)) rows[[id]] <- res
}
out <- do.call(rbind, rows)
utils::write.csv(out, out_csv, row.names = FALSE)
