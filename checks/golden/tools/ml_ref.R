# ML 參考值（第二層參考）：逐案在 RTMB（jaba a5f2cd6）上跑 jaba(..., method = "ml")，存 nll、par、SE、收斂碼、
# 時間、峰值記憶體。用法（cwd 任意）：
#   Rscript ml_ref.R <run_tag> <ids 逗號分隔 | part:k/n> [summary 檔名，預設 summary.csv]
#   part:k/n：registry 的第 k 份（共 n 份，依列號輪流分），給兩個行程分攤全部案例用
# 環境變數（預設值就是 run1 到 run3 用的設定）：
#   ML_TIMEOUT：每案的 elapsed 上限秒數（setTimeLimit；預設不設）。逾時記成「不適用：逾時」
#   ML_START_SHIFT：起點平移（校準用）。先只建模取 obj$par，再以 start = par + shift 跑 ML。預設 0 = 不給 start
#   ML_RESUME：1 時已有 <id>.rds 的案例跳過（行程被外層 timeout 砍掉後可以接著跑）
# 輸出：checks/golden/ml_ref/<run_tag>/<id>.rds 與 summary 檔
# 每案的呼叫：引數原樣、還原呼叫前的 .Random.seed；method 一律改成 "ml"，原本給貝氏方法的估計設定拿掉；
# 原本就是 method = "ml" 的保留估計設定。extra 裡指定的案例另加估計設定（x003：強制 louis 引擎）
args_cmd <- commandArgs(trailingOnly = TRUE)
run_tag <- args_cmd[1]
sel <- args_cmd[2]
summary_name <- if (length(args_cmd) >= 3) args_cmd[3] else "summary.csv"
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch")
gdir <- file.path(root, "checks", "golden")
jaba_src <- Sys.getenv("JABA_SRC", file.path(gdir, "jaba_a5f2cd6"))
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
# BUGS 前端移除之後（jaba 07d6907，TD-O、TD-P）：打開內部入口，build 引數從 jaba_build_code() 的引數表取，
# match_method 從已載入的套件取（`jaba:::` 在分叉版會默默載入另外安裝的 jaba）。a5f2cd6 快照照舊用 jaba
options(jaba.internal_bugs = TRUE)
ns_jaba <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
build_formals <- names(formals(if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba))
# golden 裡有 jaba_cut() 內部的模組呼叫（jaba(<jaba_model>, constants = list(), ...)，g235 到 g303 等 60 案）。
# jaba 07d6907 之後 jaba() 拒收內嵌語法配 constants 等建模引數，jaba_cut() 自己改呼叫 jaba_build_code()；
# 重播也照做：有 jaba_build_code 就直接呼叫它（jaba() 收到 BUGS 碼時本來就轉給它，其餘引數相同）
jaba_entry <- if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba
# ML_OUT_DIR（TD30 V3）：輸出資料夾，預設 checks/golden/ml_ref/<run_tag>
out_dir <- Sys.getenv("ML_OUT_DIR", file.path(gdir, "ml_ref", run_tag))
# 分叉版（有 mode_gate()）：記每一次補步與眾數閘門（TD29；cut 按模組判，見 freeze_fork.R）
has_gate <- exists("mode_gate", envir = ns_jaba)
if (has_gate) {
  options(jaba.polish_trace = TRUE)
  mode_gate <- get("mode_gate", envir = ns_jaba)
  polish_trace_take <- get("polish_trace_take", envir = ns_jaba)
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
time_limit <- as.numeric(Sys.getenv("ML_TIMEOUT", "Inf"))
start_shift <- as.numeric(Sys.getenv("ML_START_SHIFT", "0"))
resume <- identical(Sys.getenv("ML_RESUME"), "1")

ids <- if (startsWith(sel, "part:")) {
  kn <- as.integer(strsplit(sub("^part:", "", sel), "/")[[1]])
  reg$id[seq_len(nrow(reg)) %% kn[2] == (kn[1] - 1L)]
} else {
  strsplit(sel, ",")[[1]]
}

extra <- list(x003 = list(control = list(laplace_engine = "louis")))

status_kb <- function(key) {
  ln <- grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", ln))
}
reset_hwm <- function() try(writeLines("5", "/proc/self/clear_refs"), silent = TRUE)

build_args <- function(a) {
  keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  unnamed <- which(nms == "" | is.na(nms))
  b <- c(a[unnamed], a[keep])
  b$bayes <- NULL
  b
}
# 環境變數 CUT_SE（TD-Q，跟進 jaba adc85fa）：cut 的 SE 預設從 "corrected" 改成 "auto"。設 CUT_SE=corrected 時，
# 模式碼裡的 cut(...) 都沒寫 se 時一律補上 se = "corrected"，好和 a5f2cd6 的舊參考值比；已有任何一個 cut 寫了 se
# （g289 "sandwich"、g293 "md"）就不動：jaba 要求每個 cut 的 se 相同，沒寫的跟著寫了的走，預設改了也不影響。
# 內嵌語法的 |> cut() 解析後就是 cut(分配)
cut_se <- Sys.getenv("CUT_SE", "")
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
# BUGS 碼的 cut(x) 沒有 se 引數（cut_modules() 的 BUGS 分支一律用預設），所以只改內嵌語法；BUGS 的 cut 案例（g234）
# 改不回 "corrected"，列在 FORK.md
with_cut_se <- function(code, se) {
  if (!inherits(code, "jaba_dsl") || !is.call(code$expr) || any_cut_se(code$expr)) return(code)
  code$expr <- force_cut_se(code$expr, se)
  code
}
ml_args <- function(case, id) {
  a <- case$args
  if (nzchar(cut_se)) a[[1]] <- with_cut_se(a[[1]], cut_se)
  m0 <- if (is.null(a$method)) NA_character_ else get("match_method", envir = ns_jaba)(a$method)
  if (is.na(m0) || m0 != "ml") a <- build_args(a)
  a$method <- "ml"
  for (nm in names(extra[[id]])) a[[nm]] <- extra[[id]][[nm]]
  a
}
# 失敗原因的粗分類（寫進 summary 的 na_class）
classify_error <- function(msg) {
  if (grepl("reached elapsed time limit|time limit", msg)) return("逾時")
  if (grepl("uses vi\\(\\)", msg)) return("模式指定 vi，ML 不適用")
  if (grepl("could not parse the BUGS model text", msg)) return("案例不獨立：模式是暫存檔路徑")
  if (grepl("could not find function|jaba_register", msg)) return("案例不獨立：測試裡 jaba_register 的狀態沒存")
  if (grepl("start", msg, ignore.case = TRUE)) return("起點不適用")
  if (grepl("cut\\(\\)|module", msg)) return("cut 不適用")
  if (grepl("no free parameters|nothing to estimate|no parameters", msg, ignore.case = TRUE)) return("沒有可估參數")
  if (grepl("NaN|non-finite|not finite|Inf", msg)) return("目標函數非有限")
  if (grepl("bayes|prior|improper", msg, ignore.case = TRUE)) return("只適用貝氏")
  "其他錯誤"
}

rows <- list()
for (id in ids) {
  rds <- file.path(out_dir, paste0(id, ".rds"))
  if (resume && file.exists(rds)) next
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_jaba)
  a <- ml_args(case, id)
  gc()
  reset_hwm()
  if (has_gate) invisible(polish_trace_take())
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch({
    setTimeLimit(elapsed = time_limit, transient = TRUE)
    if (start_shift != 0) {
      if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
      b <- suppressWarnings(suppressMessages(do.call(jaba_entry, build_args(case$args), quote = TRUE)))
      a$start <- unname(b$obj$par) + start_shift
    }
    if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
    suppressWarnings(suppressMessages(do.call(jaba_entry, a, quote = TRUE)))
  }, error = function(e) e)
  setTimeLimit(elapsed = Inf)
  sec_fit <- proc.time()[["elapsed"]] - t0
  res <- list(id = id, run = run_tag, sec_fit = sec_fit, start_shift = start_shift)
  se <- NULL
  sec_se <- NA_real_
  if (inherits(fit, "error")) {
    res$error <- conditionMessage(fit)
  } else if (is.null(fit$nll) || !is.finite(fit$nll)) {
    res$error <- "the fit returned a non-finite nll"
  } else {
    t1 <- proc.time()[["elapsed"]]
    se <- tryCatch({
      setTimeLimit(elapsed = time_limit, transient = TRUE)
      sqrt(diag(vcov(fit)))
    }, error = function(e) structure(NA_real_, msg = conditionMessage(e)))
    setTimeLimit(elapsed = Inf)
    sec_se <- proc.time()[["elapsed"]] - t1
    res$nll <- fit$nll
    res$par <- fit$par
    res$se <- se
    res$convergence <- fit$convergence
    res$laplace_engine <- fit$laplace_engine %||% NA_character_
    res$class <- class(fit)
    if (has_gate) {
      res$polish <- fit$opt$polish
      res$gate <- mode_gate(fit$opt$polish)
      if (inherits(fit, "jaba_cut")) {
        res$polish_m1 <- fit$modular$stage1$opt$polish
        res$gate_m1 <- mode_gate(res$polish_m1)
        res$gate_m2 <- res$gate
        res$gate <- res$gate_m1 && res$gate_m2
      }
    }
  }
  if (has_gate) res$polish_calls <- polish_trace_take()
  res$sec_se <- sec_se
  res$peak_gb <- status_kb("VmHWM") / 1e6
  res$na_class <- if (is.null(res$error)) NA_character_ else classify_error(res$error)
  saveRDS(res, rds)
  rows[[length(rows) + 1]] <- data.frame(id = id, mplus = r$mplus, lap_class = r$lap_class,
    ok = is.null(res$error), nll = res$nll %||% NA_real_, n_par = length(res$par), convergence = res$convergence %||% NA,
    se_finite = if (is.null(se)) NA else all(is.finite(se)), engine = res$laplace_engine %||% NA_character_,
    sec_fit = sec_fit, sec_se = sec_se, peak_gb = res$peak_gb, na_class = res$na_class,
    gate = if (is.null(res$gate)) NA else res$gate, gate_m1 = if (is.null(res$gate_m1)) NA else res$gate_m1,
    gate_m2 = if (is.null(res$gate_m2)) NA else res$gate_m2,
    nu_after = if (is.null(res[["polish"]])) NA_real_ else res[["polish"]]$nu,
    n_polish = if (is.null(res$polish_calls)) NA_integer_ else nrow(res$polish_calls),
    error = substr(res$error %||% NA_character_, 1, 300), jaba_loaded_here = id %in% guard_state$loaded_by,
    fork_s3_intact = fork_s3_intact(ns_jaba))
  cat(sprintf("%s %-5s nll %.10f conv %s gate %s (m1 %s) nu %.2e fit %.1f s se %.1f s peak %.2f GB %s\n", id,
    if (is.null(res$error)) "ok" else "NA", res$nll %||% NA_real_, format(res$convergence %||% NA),
    format(res$gate %||% NA), format(res$gate_m1 %||% NA), res[["polish"]]$nu %||% NA_real_, sec_fit, sec_se,
    res$peak_gb, substr(res$error %||% "", 1, 120)))
}
if (length(rows) > 0) {
  sm <- do.call(rbind, rows)
  f <- file.path(out_dir, summary_name)
  if (resume && file.exists(f)) sm <- rbind(utils::read.csv(f, stringsAsFactors = FALSE), sm)
  utils::write.csv(sm, f, row.names = FALSE)
}
