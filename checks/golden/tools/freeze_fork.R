# golden 參考值用分叉版自己的 RTMB 引擎重新凍結（使用者 TD30 任務 V3）。逐案照 run_golden.R 的規則重播，
# 在兩個點算目標函數，另外記眾數閘門與每一次補步（V4：不只最後一次）。
# 用法（cwd 任意）：Rscript freeze_fork.R <out_dir> [ids 逗號分隔 | all | part:k/n]
#   JABA_SRC：重播用的套件，預設分叉版本身（JT_ROOT）
# 輸出（<out_dir> 底下）：
#   golden_<part>.csv：id、n_par、fn_start、fn_moved、kind、conv、gate、gate_m1、gate_m2、n_polish、n_moved、
#     nu_after_max、numeric（FALSE = 不做數值比較，例如 g159）、note、sec
#   polish_<part>.csv：每一次 newton_polish() 一列（id、k、nu_before、nu_after、moved、grad_finite）
#   summary/<id>.rds：貝氏配適（ELGM、cut bayes）的後驗摘要、log p(y)、眾數
# 眾數閘門（TD29，2026-12-07 協調者澄清）：補步後 decrement ≤ 1e-5、梯度是有限值（converge.R 的 mode_gate()）；
#   補步因為已在浮點的底而被拒時，用補步前那一點的 decrement 判，≤ 1e-5 就算通過。decrement 是 NA 或 > 1e-5 才不過。
#   conv 只記錄。jaba_vi() 的配適（kind = vi）不是眾數，不判閘門。
# 每案另記各模組補步的 decrement（nu_m1、nu_m2：補步後的值，cut bayes 的 m2 取各抽樣的最大值）與是否都接受（moved_all），
#   之後換閘門規則時不用重跑。
# jaba_env_refs：dsl 的 env 帶著已安裝 jaba 的 closure 的 29 案（lab/jaba_torch/v3_jaba_ns_audit.csv，TE28）。
#   readRDS 會載入已安裝的 jaba；guard_jaba_ns.R 每讀一案就把分叉版的 S3 方法登記回去。已查核（1b13564）：
#   移除那些變數重播（FREEZE_STRIP_JABA=1），29 案的 fn 與每次補步的 decrement 逐位元相同，所以只是記錄，不是待查。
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
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
cat("namespace of jaba():", environmentName(ns_jaba), "from", jaba_src, "\n")
cat(paste0("mode gate (TD29, clarified 2026-12-07): decrement after the polish <= 1e-5 and a finite gradient; a polish ",
  "rejected at the floating-point floor is judged by the decrement before it; NA or > 1e-5 fails; conv only recorded. ",
  "cut: module 1 on its own objective, module 2 on the conditional objective with psi_1 fixed (bayes: every psi draw). ",
  "jaba_vi fits: no gate. sec is wall time on a shared machine, not a timing.\n"))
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
  if (inherits(mod, "jaba_model")) {
    return(list(kind = "build", gate = NA, gate_m1 = NA, gate_m2 = NA, nu_m1 = NA_real_, nu_m2 = NA_real_, moved_all = NA))
  }
  nu_of <- function(p) if (is.null(p) || !is.finite(p$nu %||% NA_real_)) NA_real_ else p$nu
  one <- function(kind, p) list(kind = kind, gate = mode_gate(p), gate_m1 = NA, gate_m2 = NA, nu_m1 = nu_of(p),
    nu_m2 = NA_real_, moved_all = isTRUE(p$moved))
  if (inherits(mod, "jaba_cut_bayes")) {
    s1 <- pol_of(mod$modular$stage1)
    p2 <- lapply(mod$modular$stage2, \(s) s[["polish"]])
    g1 <- mode_gate(s1)
    g2 <- all(vapply(p2, mode_gate, logical(1)))
    nu2 <- vapply(p2, nu_of, numeric(1))
    return(list(kind = "cut_bayes", gate = g1 && g2, gate_m1 = g1, gate_m2 = g2, nu_m1 = nu_of(s1),
      nu_m2 = if (anyNA(nu2)) NA_real_ else max(nu2),
      moved_all = isTRUE(s1$moved) && all(vapply(p2, \(p) isTRUE(p$moved), logical(1)))))
  }
  if (inherits(mod, "jaba_cut")) {
    p1 <- pol_of(mod$modular$stage1)
    p2 <- pol_of(mod)
    g1 <- mode_gate(p1)
    g2 <- mode_gate(p2)
    return(list(kind = "cut_ml", gate = g1 && g2, gate_m1 = g1, gate_m2 = g2, nu_m1 = nu_of(p1), nu_m2 = nu_of(p2),
      moved_all = isTRUE(p1$moved) && isTRUE(p2$moved)))
  }
  if (inherits(mod, "jaba_vi")) {
    return(list(kind = "vi", gate = NA, gate_m1 = NA, gate_m2 = NA, nu_m1 = NA_real_, nu_m2 = NA_real_, moved_all = NA))
  }
  if (inherits(mod, "jaba_bayes")) return(one("bayes", pol_of(mod)))
  if (inherits(mod, "jaba_fit")) return(one("ml", pol_of(mod)))
  list(kind = class(mod)[1], gate = NA, gate_m1 = NA, gate_m2 = NA, nu_m1 = NA_real_, nu_m2 = NA_real_, moved_all = NA)
}

# FREEZE_STRIP_JABA=1（查核用，TE28；lab/jaba_torch/v3_jaba_ns_audit.R）：jaba_dsl 的 env 裡帶著已安裝 jaba 的
# closure 的變數（查核表的 top_var：測試留下的 fit 等）先移除再重播。數值和不移除時相同，就表示參考值不是已安裝的
# jaba 算的。變數名單取自查核表（逐一走 TMB 物件的環境太慢）
strip_jaba <- identical(Sys.getenv("FREEZE_STRIP_JABA"), "1")
strip_tab <- if (strip_jaba) utils::read.csv(file.path(root, "lab/jaba_torch/v3_jaba_ns_audit.csv")) else NULL
strip_jaba_vars <- function(case, id) {
  bad_all <- unique(stats::na.omit(strip_tab$top_var[strip_tab$id == id]))
  for (i in seq_along(case$args)) {
    a <- case$args[[i]]
    if (inherits(a, "jaba_dsl") && is.environment(a$env)) {
      bad <- intersect(bad_all, ls(a$env, all.names = TRUE))
      if (length(bad)) {
        rm(list = bad, envir = a$env)
        cat("  stripped from the dsl env:", bad, "\n")
      }
    }
  }
  case
}
audit_csv <- file.path(root, "lab/jaba_torch/v3_jaba_ns_audit.csv")
pending_ids <- if (file.exists(audit_csv)) unique(utils::read.csv(audit_csv)$id) else character()
rows <- list()
pcalls <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_jaba)
  if (strip_jaba) case <- strip_jaba_vars(case, id)
  invisible(polish_trace_take())
  t0 <- proc.time()[["elapsed"]]
  conv <- NA_integer_
  jd <- list(kind = "error", gate = NA, gate_m1 = NA, gate_m2 = NA, nu_m1 = NA_real_, nu_m2 = NA_real_, moved_all = NA)
  note <- ""
  out <- tryCatch({
    mod <- suppressWarnings(suppressMessages(replay(case, r$replay)))
    conv <- conv_of(mod)
    jd <- judge(mod)
    if (inherits(mod, "jaba_bayes")) {
      saveRDS(list(id = id, class = class(mod), summary = mod$summary, log_ml = mod$log_ml, mode = mod$mode,
        method = mod$method), file.path(out_dir, "summary", paste0(id, ".rds")))
    }
    pobj <- if (!is.null(mod$obj)) mod$obj else mod$model$obj
    # cut bayes 的物件沒有單一的目標函數（g285：attempt to apply non-function），不算 fn
    if (is.list(pobj) && is.function(pobj$fn)) probe(pobj) else c(n_par = NA, fn_start = NA, fn_moved = NA)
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
    sec = proc.time()[["elapsed"]] - t0, jaba_loaded_here = id %in% guard_state$loaded_by,
    fork_s3_intact = fork_s3_intact(ns_jaba), nu_m1 = jd$nu_m1, nu_m2 = jd$nu_m2, moved_all = jd$moved_all,
    jaba_env_refs = id %in% pending_ids)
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
