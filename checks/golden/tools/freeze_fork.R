# golden 參考值用分叉版自己的 RTMB 引擎重新凍結（使用者 TD30 任務 V3）。逐案照 run_golden.R 的規則重播，
# 在兩個點算目標函數，另外記眾數閘門與每一次補步（V4：不只最後一次）。
# 用法（cwd 任意）：Rscript freeze_fork.R <out_dir> [ids 逗號分隔 | all | part:k/n]
#   JABA_SRC：重播用的套件，預設分叉版本身（JT_ROOT）
# 輸出（<out_dir> 底下）：
#   golden_<part>.csv：id、n_par、fn_start、fn_moved、kind、conv、gate、gate_m1、gate_m2、n_polish、n_moved、
#     nu_after_max、numeric（FALSE = 不做數值比較，例如 g159）、note、sec
#   polish_<part>.csv：每一次 newton_polish() 一列（id、k、nu_before、nu_after、moved、grad_finite）
#   summary/<id>.rds：貝氏配適（ELGM、cut bayes）的後驗摘要、log p(y)、眾數
# 眾數閘門（TD29）：補步被接受、補步後 decrement ≤ 1e-5、梯度是有限值（converge.R 的 mode_gate()）；conv 只記錄。
# cut 的閘門按模組判（研究組 U3、TD30 補充）：cut 的估計值本來就不是完整模式的眾數。
#   ML（兩步）：模組 1 在自己的目標函數上判（stage1 的補步），模組 2 在 ψ₁ 固定時的條件目標函數上判（第二步的補步）；
#   cut bayes：模組 1 是第一步的配適，模組 2 是每一個 ψ 抽樣上的 ELGM，全部都要過。gate = 兩個模組都過
args_cmd <- commandArgs(trailingOnly = TRUE)
out_dir <- args_cmd[1]
sel <- if (length(args_cmd) >= 2) args_cmd[2] else "all"
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch")
gdir <- file.path(root, "checks", "golden")
jaba_src <- Sys.getenv("JABA_SRC", root)
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
ns_jaba <- environment(jaba)
cat("namespace of jaba():", environmentName(ns_jaba), "from", jaba_src, "\n")
options(jaba.internal_bugs = TRUE, jaba.polish_trace = TRUE)
build_formals <- names(formals(get("jaba_build_code", envir = ns_jaba)))
jaba_entry <- get("jaba_build_code", envir = ns_jaba)
mode_gate <- get("mode_gate", envir = ns_jaba)
polish_trace_take <- get("polish_trace_take", envir = ns_jaba)
dir.create(file.path(out_dir, "summary"), recursive = TRUE, showWarnings = FALSE)

reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
part <- "all"
ids <- if (identical(sel, "all")) {
  reg$id
} else if (startsWith(sel, "part:")) {
  kn <- as.integer(strsplit(sub("^part:", "", sel), "/")[[1]])
  part <- sprintf("p%dof%d", kn[1], kn[2])
  reg$id[seq_len(nrow(reg)) %% kn[2] == (kn[1] - 1L)]
} else {
  part <- "sel"
  strsplit(sel, ",")[[1]]
}
# 不做數值比較的案例（只留行為檢核）
no_numeric <- c(g159 = paste0("behaviour test: adaptive rounds are made to diverge and fall back to the fixed grid; ",
  "the last point is 7e-4 SE from that objective's mode (research U3 §1.3)"))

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
conv_of <- function(mod) {
  pick <- function(x, nm) if (is.list(x)) x[[nm]] else NULL
  for (x in list(pick(mod, "convergence"), pick(pick(mod, "opt"), "convergence"), pick(pick(mod, "checks"), "convergence"))) {
    if (length(x) == 1 && !is.na(x)) return(as.integer(x))
  }
  NA_integer_
}
# 一個配適的補步紀錄：ML 在 $opt$polish，ELGM 在 $polish
pol_of <- function(f) if (inherits(f, "jaba_bayes")) f[["polish"]] else f$opt[["polish"]]
gate_str <- function(x) if (is.na(x)) NA_character_ else if (x) "pass" else "fail"
# 回傳 list(kind, gate, gate_m1, gate_m2)
judge <- function(mod) {
  if (inherits(mod, "jaba_model")) return(list(kind = "build", gate = NA, gate_m1 = NA, gate_m2 = NA))
  if (inherits(mod, "jaba_cut_bayes")) {
    s1 <- mod$modular$stage1
    g1 <- mode_gate(pol_of(s1))
    g2 <- all(vapply(mod$modular$stage2, \(s) mode_gate(s[["polish"]]), logical(1)))
    return(list(kind = "cut_bayes", gate = g1 && g2, gate_m1 = g1, gate_m2 = g2))
  }
  if (inherits(mod, "jaba_cut")) {
    g1 <- mode_gate(pol_of(mod$modular$stage1))
    g2 <- mode_gate(pol_of(mod))
    return(list(kind = "cut_ml", gate = g1 && g2, gate_m1 = g1, gate_m2 = g2))
  }
  if (inherits(mod, "jaba_bayes")) return(list(kind = "bayes", gate = mode_gate(pol_of(mod)), gate_m1 = NA, gate_m2 = NA))
  if (inherits(mod, "jaba_fit")) return(list(kind = "ml", gate = mode_gate(pol_of(mod)), gate_m1 = NA, gate_m2 = NA))
  list(kind = class(mod)[1], gate = NA, gate_m1 = NA, gate_m2 = NA)
}

rows <- list()
pcalls <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(gdir, r$path))
  invisible(polish_trace_take())
  t0 <- proc.time()[["elapsed"]]
  conv <- NA_integer_
  jd <- list(kind = "error", gate = NA, gate_m1 = NA, gate_m2 = NA)
  note <- ""
  out <- tryCatch({
    mod <- suppressWarnings(suppressMessages(replay(case, r$replay)))
    conv <- conv_of(mod)
    jd <- judge(mod)
    if (inherits(mod, "jaba_bayes")) {
      saveRDS(list(id = id, class = class(mod), summary = mod$summary, log_ml = mod$log_ml, mode = mod$mode,
        method = mod$method), file.path(out_dir, "summary", paste0(id, ".rds")))
    }
    probe(if (!is.null(mod$obj)) mod$obj else mod$model$obj)
  }, error = function(e) {
    note <<- substr(conditionMessage(e), 1, 200)
    message(id, ": ", conditionMessage(e))
    c(n_par = NA, fn_start = NA, fn_moved = NA)
  })
  pt <- polish_trace_take()
  if (nrow(pt) > 0) pcalls[[length(pcalls) + 1]] <- cbind(data.frame(id = id, k = seq_len(nrow(pt))), pt)
  numeric_ok <- !id %in% names(no_numeric)
  if (!numeric_ok) note <- no_numeric[[id]]
  res <- data.frame(id = id, n_par = out[["n_par"]], fn_start = out[["fn_start"]], fn_moved = out[["fn_moved"]],
    kind = jd$kind, conv = conv, gate = gate_str(jd$gate), gate_m1 = gate_str(jd$gate_m1),
    gate_m2 = gate_str(jd$gate_m2), n_polish = nrow(pt), n_moved = sum(pt$moved),
    nu_after_max = if (nrow(pt)) max(pt$nu_after) else NA_real_, numeric = numeric_ok, note = note,
    sec = proc.time()[["elapsed"]] - t0)
  cat(sprintf("%-6s %-9s n_par %3s start %.13g moved %.13g conv %s gate %s (m1 %s, m2 %s) polish %d (moved %d, max nu %.2e) %5.1f s %s\n",
    id, res$kind, res$n_par, res$fn_start, res$fn_moved, res$conv, res$gate, res$gate_m1, res$gate_m2, res$n_polish,
    res$n_moved, res$nu_after_max, res$sec, substr(note, 1, 80)))
  rows[[length(rows) + 1]] <- res
}
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(out_dir, sprintf("golden_%s.csv", part)), row.names = FALSE)
pc <- if (length(pcalls)) do.call(rbind, pcalls) else data.frame()
utils::write.csv(pc, file.path(out_dir, sprintf("polish_%s.csv", part)), row.names = FALSE)
cat("written", file.path(out_dir, sprintf("golden_%s.csv", part)), "\n")
