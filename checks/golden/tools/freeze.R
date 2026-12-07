# golden 的參考值重新凍結（TD26：jaba 5028497 的 newton_polish）。逐案照 run_golden.R 的規則重播，
# 在兩個點算目標函數，另外記眾數品質：配適的收斂碼，以及每次 newton_polish() 前後的 Newton decrement。
# 用法（cwd 任意）：Rscript freeze.R <tag> [ids 逗號分隔 | all | fit]
#   JABA_SRC：重播用的 jaba（例如 checks/golden/jaba_5028497）
#   NO_POLISH=1：把 newton_polish() 換成什麼都不做（不求值、moved = FALSE），等於 5028497 之前的行為，用來分辨
#     哪些案例的改變來自這一步
# 輸出：checks/golden/freeze_<tag>.csv（id、n_par、fn_start、fn_moved、conv、n_polish、nu_before、nu_after、n_moved、sec）
args_cmd <- commandArgs(trailingOnly = TRUE)
tag <- args_cmd[1]
sel <- if (length(args_cmd) >= 2) args_cmd[2] else "all"
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch")
gdir <- file.path(root, "checks", "golden")
jaba_src <- Sys.getenv("JABA_SRC", file.path(gdir, "jaba_5028497"))
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
ns_jaba <- environment(jaba)
cat("namespace of jaba():", environmentName(ns_jaba), "from", jaba_src, "\n")
options(jaba.internal_bugs = TRUE)
build_formals <- names(formals(if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba))
jaba_entry <- if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba
no_polish <- identical(Sys.getenv("NO_POLISH"), "1")

# newton_polish() 的記錄版：計算和 jaba 5028497 的 converge.R 逐行相同，只多記下前後的 decrement。
# 不另外呼叫 gr（另外求值會改變 TMB 內層的暖啟動）
polish_log <- list()
if (exists("newton_polish", envir = ns_jaba)) {
  newton_decrement <- get("newton_decrement", envir = ns_jaba)
  polish_rec <- function(fn, gr, par, h, free = rep(TRUE, length(par))) {
    out <- list(par = par, objective = NA_real_, nu = NA_real_, moved = FALSE)
    if (no_polish) return(out)
    g <- tryCatch(gr(par), error = function(e) NULL)
    if (is.null(g)) return(out)
    nu_old <- newton_decrement(g, h)
    out$nu <- nu_old
    step <- tryCatch(as.numeric(solve(h, g)), error = function(e) NULL)
    rec <- list(nu_before = nu_old, nu_after = nu_old, moved = FALSE)
    on.exit(polish_log[[length(polish_log) + 1]] <<- rec)
    if (!is.finite(nu_old) || is.null(step) || !all(is.finite(step))) return(out)
    p_new <- par
    p_new[free] <- p_new[free] - step
    f_new <- tryCatch(as.numeric(fn(p_new)), error = function(e) NaN)
    g_new <- tryCatch(gr(p_new), error = function(e) NULL)
    if (!is.finite(f_new) || is.null(g_new)) return(out)
    nu_new <- newton_decrement(g_new, h)
    if (is.finite(nu_new) && nu_new < nu_old) {
      out$par <- p_new
      out$objective <- f_new
      out$nu <- nu_new
      out$moved <- TRUE
      rec$nu_after <- nu_new
      rec$moved <- TRUE
    }
    out
  }
  unlockBinding("newton_polish", ns_jaba)
  assign("newton_polish", polish_rec, envir = ns_jaba)
  lockBinding("newton_polish", ns_jaba)
} else if (!no_polish) {
  stop("this jaba has no newton_polish(); use NO_POLISH=1")
}

reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
ids <- switch(sel, all = reg$id, fit = reg$id[reg$replay == "fit"], strsplit(sel, ",")[[1]])

probe <- function(obj) {
  p0 <- obj$par
  f0 <- tryCatch(as.numeric(obj$fn(p0)), error = function(e) NA_real_)
  f1 <- tryCatch(as.numeric(obj$fn(1.01 * p0 + 0.01)), error = function(e) NA_real_)
  invisible(obj$fn(p0))
  c(n_par = length(p0), fn_start = f0, fn_moved = f1)
}
replay <- function(case, mode) {
  a <- case$args
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  if (mode == "build" && !is.null(a$method)) {
    mm <- get("match_method", envir = ns_jaba)(a$method)
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    a <- c(a[which(nms == "" | is.na(nms))], a[keep])
    if (mm %in% c("bayes", "mcmc", "stan")) a$bayes <- TRUE
  }
  do.call(jaba_entry, a, quote = TRUE)
}
# 收斂碼：配適物件的 $convergence，或 $opt、$checks 裡的（貝氏配適的 $mode 是數值向量，不能用 $ 取）
conv_of <- function(mod) {
  pick <- function(x, nm) if (is.list(x)) x[[nm]] else NULL
  for (x in list(pick(mod, "convergence"), pick(pick(mod, "opt"), "convergence"), pick(pick(mod, "checks"), "convergence"))) {
    if (length(x) == 1 && !is.na(x)) return(as.integer(x))
  }
  NA_integer_
}

rows <- lapply(ids, \(id) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(gdir, r$path))
  polish_log <<- list()
  t0 <- proc.time()[["elapsed"]]
  conv <- NA_integer_
  out <- tryCatch({
    mod <- suppressWarnings(suppressMessages(replay(case, r$replay)))
    conv <- conv_of(mod)
    probe(if (!is.null(mod$obj)) mod$obj else mod$model$obj)
  }, error = function(e) {
    message(id, ": ", conditionMessage(e))
    c(n_par = NA, fn_start = NA, fn_moved = NA)
  })
  nb <- vapply(polish_log, `[[`, numeric(1), "nu_before")
  na <- vapply(polish_log, `[[`, numeric(1), "nu_after")
  mv <- vapply(polish_log, `[[`, logical(1), "moved")
  res <- data.frame(id = id, n_par = out[["n_par"]], fn_start = out[["fn_start"]], fn_moved = out[["fn_moved"]],
    conv = conv, n_polish = length(polish_log), nu_before = if (length(nb)) max(nb) else NA_real_,
    nu_after = if (length(na)) max(na) else NA_real_, n_moved = sum(mv),
    calls = paste(sprintf("%.2e>%.2e%s", nb, na, ifelse(mv, "*", "")), collapse = " "), sec = proc.time()[["elapsed"]] - t0)
  cat(sprintf("%-6s n_par %3s start %.13g moved %.13g conv %s polish %d (moved %d) nu %.2e -> %.2e %5.1f s %s\n", id,
    res$n_par, res$fn_start, res$fn_moved, res$conv, res$n_polish, res$n_moved, res$nu_before, res$nu_after, res$sec,
    substr(res$calls, 1, 200)))
  res
})
out <- do.call(rbind, rows)
f <- file.path(gdir, sprintf("freeze_%s.csv", tag))
utils::write.csv(out, f, row.names = FALSE)
cat("written", f, "\n")
