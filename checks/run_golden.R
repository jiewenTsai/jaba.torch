# golden 檢核的 runner（草稿）：逐案重建模式，在兩個點算目標函數，和凍結的參考值比。
# 用法：Rscript checks/run_golden.R <backend: rtmb|torch> [ids 或 n:<抽幾案>] [tol] [ref=<版本>]
#   ref=：參考值的版本。預設 fork（TD30 V3：分叉版自己的 RTMB 引擎凍結的值，見下）；
#     ref=a5f2cd6（registry.csv 的值）與 ref=5028497 留作歷史對照。
#     ref=5028497：用 checks/golden/golden_5028497.csv（只換了受 newton_polish 影響的案例，見 tools/build_ref.R），
#     JABA_SRC 沒設時用 checks/golden/jaba_5028497 快照。印出每案的值來源與眾數閘門
#   rtmb：和 golden.csv（jaba a5f2cd6）比。重建用 JABA_SRC 指向的 jaba；要重現 golden 值，JABA_SRC 要是 a5f2cd6。
#   torch：golden 的值是 RTMB 建模物件（model$obj：SR 固定格點或 TMB Laplace）的值，torch 原型算的是 louis
#          （適應求積、固定中心）的值，兩者是不同的近似，不能直接比（見 lab/research/review/golden_port.md §3）。
#          所以 torch 模式比的是同一個中心、同一個點的 RTMB louis 物件與 torch 物件（第二層參考），草稿。
# 門檻：相對差 |a - b| / max(1, |a|) ≤ tol（預設 1e-10，design.md §6），和 golden.R 的相對差同一個定義。
# 規則：R 一律單執行緒 BLAS；由呼叫者用 taskset 綁核心、ulimit -v 限記憶體。
args_cmd <- commandArgs(trailingOnly = TRUE)
ref_arg <- grep("^ref=", args_cmd, value = TRUE)
ref_tag <- if (length(ref_arg) > 0) sub("^ref=", "", ref_arg[1]) else "fork"
# ref=fork（TD30 V3）：分叉版自己的 RTMB 引擎凍結的參考值，資料夾寫在 checks/golden/ref_fork_current.txt
# （tools/freeze_fork.R、tools/merge_fork.R）。JABA_SRC 沒設時用分叉版本身。numeric = FALSE 的案（g159）不比數值
args_cmd <- args_cmd[!grepl("^ref=", args_cmd)]
backend <- args_cmd[1]
sel_arg <- if (length(args_cmd) >= 2) args_cmd[2] else "all"
tol <- if (length(args_cmd) >= 3) as.numeric(args_cmd[3]) else 1e-10
if (is.na(backend) || !backend %in% c("rtmb", "torch")) stop("usage: Rscript run_golden.R rtmb|torch [ids|n:K] [tol]")
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch")
gdir <- file.path(root, "checks", "golden")
jaba_src <- Sys.getenv("JABA_SRC", if (ref_tag == "fork") root else file.path(root, "checks/golden", paste0("jaba_", ref_tag)))
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
cat("namespace of jaba():", environmentName(environment(jaba)), "from", jaba_src, "\n")
# BUGS 前端移除之後（jaba 07d6907，分叉版 TD-O）：使用者端的 jaba() 只收 jaba_model()。golden 多數案是 BUGS 碼，
# 照 jaba 測試的做法打開內部入口，並用 jaba_build_code() 的引數表（舊的 jaba() 引數）挑 build 用的引數。
# a5f2cd6 快照沒有 jaba_build_code，就照舊用 jaba
options(jaba.internal_bugs = TRUE)
ns_jaba <- environment(jaba)
# TE28：readRDS 會載入已安裝的 jaba、蓋掉分叉版的 S3 方法；每讀一案就登記回去（只在分叉版上做）
if (exists("mode_gate", envir = ns_jaba)) {
  source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
  read_golden_case <- function(path, id) {
    case <- read_case(path, id, ns_jaba)
    if (!fork_s3_intact(ns_jaba)) stop("run_golden: the fork's S3 methods were not restored after reading ", id)
    case
  }
} else {
  read_golden_case <- function(path, id) readRDS(path)
}
build_formals <- names(formals(if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba))
# golden 裡有 jaba_cut() 內部的模組呼叫（jaba(<jaba_model>, constants = list(), ...)，g235 到 g303 等 60 案）。
# jaba 07d6907 之後 jaba() 拒收內嵌語法配 constants 等建模引數，jaba_cut() 自己改呼叫 jaba_build_code()；
# 重播也照做：有 jaba_build_code 就直接呼叫它（jaba() 收到 BUGS 碼時本來就轉給它，其餘引數相同）
jaba_entry <- if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba
if (backend == "torch") {
  source(file.path(root, "lab", "jaba_torch", "jt_load.R"))
  torch::torch_set_num_threads(1L)
}

reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
reg$ref_source <- "a5f2cd6"
reg$gate <- NA_character_
reg$numeric <- TRUE
if (ref_tag == "fork") {
  fork_dir <- file.path(gdir, readLines(file.path(gdir, "ref_fork_current.txt"))[1])
  rv <- utils::read.csv(file.path(fork_dir, "golden.csv"), stringsAsFactors = FALSE)
  k <- match(reg$id, rv$id)
  if (anyNA(k)) stop(fork_dir, "/golden.csv does not cover every registry id")
  reg[, c("n_par", "fn_start", "fn_moved")] <- rv[k, c("n_par", "fn_start", "fn_moved")]
  reg$ref_source <- basename(fork_dir)
  reg$gate <- rv$gate[k]
  reg$numeric <- rv$numeric[k]
} else if (ref_tag != "a5f2cd6") {
  rv <- utils::read.csv(file.path(gdir, sprintf("golden_%s.csv", ref_tag)), stringsAsFactors = FALSE)
  k <- match(reg$id, rv$id)
  if (anyNA(k)) stop("golden_", ref_tag, ".csv does not cover every registry id")
  reg[, c("n_par", "fn_start", "fn_moved")] <- rv[k, c("n_par", "fn_start", "fn_moved")]
  reg$ref_source <- rv$source[k]
  reg$gate <- rv$gate[k]
}
cat("reference values:", ref_tag, "\n")
pick <- if (identical(sel_arg, "all")) {
  reg$id
} else if (startsWith(sel_arg, "n:")) {
  # 抽樣：固定種子，跨檔案分層（每個測試檔先各抽一案，再補到 K 案）
  k <- as.integer(sub("^n:", "", sel_arg))
  set.seed(20261207)
  first <- vapply(split(reg$id, reg$file), \(v) v[sample.int(length(v), 1)], character(1))
  rest <- setdiff(reg$id, first)
  ids <- if (length(first) >= k) sample(first, k) else c(first, sample(rest, k - length(first)))
  sort(ids)
} else {
  strsplit(sel_arg, ",")[[1]]
}

rel <- function(a, b) ifelse(is.na(a) & is.na(b), 0, abs(a - b) / pmax(1, abs(a)))
probe <- function(obj) {
  p0 <- obj$par
  f0 <- tryCatch(as.numeric(obj$fn(p0)), error = function(e) NA_real_)
  f1 <- tryCatch(as.numeric(obj$fn(1.01 * p0 + 0.01)), error = function(e) NA_real_)
  invisible(obj$fn(p0))
  c(n_par = length(p0), fn_start = f0, fn_moved = f1)
}

# 重建一案：引數原樣，呼叫前的 .Random.seed 還原。replay = "fit"（原呼叫有 method 或是 cut）整個照跑，
# 和 golden.R 記錄時相同。replay = "build" 時拿掉估計（method 與估計設定），只給 torch 模式建模用；
# 貝氏方法照 jaba() 的規則改成 bayes = TRUE；replay = "fit"（cut 模式）照原呼叫整個跑
replay <- function(case, mode) {
  a <- case$args
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  if (mode == "build" && !is.null(a$method)) {
    # 從已載入的套件取：JABA_SRC 是 jaba.torch 時命名空間叫 jaba.torch，`jaba:::` 會默默載入另外安裝的 jaba
    mm <- get("match_method", envir = ns_jaba)(a$method)
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    unnamed <- which(nms == "" | is.na(nms))
    a <- c(a[unnamed], a[keep])
    if (mm %in% c("bayes", "mcmc", "stan")) a$bayes <- TRUE
  }
  do.call(jaba_entry, a, quote = TRUE)
}

one_rtmb <- function(r) {
  case <- read_golden_case(file.path(gdir, r$path), r$id)
  t0 <- proc.time()[["elapsed"]]
  out <- tryCatch({
    mod <- suppressWarnings(suppressMessages(replay(case, r$replay)))
    obj <- if (!is.null(mod$obj)) mod$obj else mod$model$obj
    probe(obj)
  }, error = function(e) {
    message(r$id, ": ", conditionMessage(e))
    c(n_par = NA, fn_start = NA, fn_moved = NA)
  })
  data.frame(id = r$id, n_par_ref = r$n_par, n_par_now = out[["n_par"]],
    rel_start = rel(r$fn_start, out[["fn_start"]]), rel_moved = rel(r$fn_moved, out[["fn_moved"]]),
    sec = proc.time()[["elapsed"]] - t0)
}

# torch（草稿，只支援原型能接的模式：一個求積變數、一維單位、identity 變換、有 Laplace 層）：
# 在建模時的外層起點，RTMB louis 物件與 torch 物件用同一個中心（聯合眾數）比 fn 與 gr
one_torch <- function(r) {
  case <- read_golden_case(file.path(gdir, r$path), r$id)
  t0 <- proc.time()[["elapsed"]]
  res <- tryCatch({
    mod <- suppressWarnings(suppressMessages(replay(case, "build")))
    model <- if (!is.null(mod$obj)) mod else mod$model
    p0 <- model$obj$par
    q <- 10L
    lo_t <- jt_adaptive_obj(model, p0, q, 4L)
    lap <- model$obj
    lap$fn(p0)
    lp <- eng_last_par(lap)
    rnd <- eng_random_index(lap)
    hess <- eng_inner_hessian(lap, lp)
    start <- eng_par_list(lap, p0)
    rnd_names <- names(lp)[rnd]
    pos <- unlist(lapply(model$layers$sr, \(v) which(rnd_names == v)))
    model$sr_units <- sr_unit_info(model)
    old <- model$laplace_engine
    model$laplace_engine <- "louis"
    lo_r <- louis_dispatch(model, p0, q, lap, lp, hess, start, pos, lp[rnd][pos])
    model$laplace_engine <- old
    pts <- list(p0, 1.01 * p0 + 0.01)
    fr <- vapply(pts, \(p) as.numeric(lo_r$fn(p)), numeric(1))
    ft <- vapply(pts, \(p) as.numeric(lo_t$fn(p)), numeric(1))
    gr_r <- as.vector(lo_r$gr(p0))
    gr_t <- as.vector(lo_t$gr(p0))
    c(rel_start = rel(fr[1], ft[1]), rel_moved = rel(fr[2], ft[2]), gr_abs = max(abs(gr_r - gr_t)))
  }, error = function(e) {
    message(r$id, ": ", conditionMessage(e))
    c(rel_start = NA, rel_moved = NA, gr_abs = NA)
  })
  data.frame(id = r$id, rel_start = res[["rel_start"]], rel_moved = res[["rel_moved"]], gr_abs = res[["gr_abs"]],
    sec = proc.time()[["elapsed"]] - t0)
}

rows <- reg[match(pick, reg$id), , drop = FALSE]
out <- do.call(rbind, lapply(seq_len(nrow(rows)), \(i) {
  r <- rows[i, ]
  res <- if (backend == "rtmb") one_rtmb(r) else one_torch(r)
  res$pass <- !is.na(res$rel_start) & !is.na(res$rel_moved) & res$rel_start <= tol & res$rel_moved <= tol
  if (backend == "rtmb") res$pass <- res$pass & identical(as.numeric(r$n_par), as.numeric(res$n_par_now))
  # 參考值本身是 NA（重播報錯）而現在也報錯：照樣算過（行為相同），另記
  res$numeric <- isTRUE(r$numeric)
  if (!res$numeric) res$pass <- NA
  note <- if (r$ref_source != "a5f2cd6") sprintf(" [ref %s, gate %s]", r$ref_source, r$gate) else ""
  cat(sprintf("%-6s %-5s start %.2e moved %.2e %6.1f s  %s%s\n", r$id,
    if (is.na(res$pass)) "skip" else if (isTRUE(res$pass)) "ok" else "FAIL",
    res$rel_start, res$rel_moved, res$sec, substr(r$test, 1, 70), note))
  res
}))
cat(sprintf("%s: %d of %d pass (tol %.0e)%s\n", backend, sum(out$pass, na.rm = TRUE), sum(!is.na(out$pass)), tol,
  if (any(is.na(out$pass))) sprintf("; %d not compared (numeric = FALSE: %s)", sum(is.na(out$pass)),
    paste(out$id[is.na(out$pass)], collapse = ", ")) else ""))
out_file <- file.path(gdir, sprintf("result_%s%s_%s.csv", backend, if (ref_tag != "a5f2cd6") paste0("_ref", ref_tag) else "",
  format(Sys.time(), "%Y%m%d_%H%M%S")))
utils::write.csv(out, out_file, row.names = FALSE)
cat("written", out_file, "\n")
cat("namespace jaba loaded:", "jaba" %in% loadedNamespaces(), "\n")
