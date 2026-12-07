# D1 的檢核（eng_D1.md §2、§3.1、§3.2）：R1–R5 與 R7 的逐案部分。
# 用法：bash run.sh d1_check.R <out_dir> <ids 逗號分隔>（JABA_SRC：分叉版）
# 每案：
#   - 重播方式同 ml_ref：method 一律 "ml"；cut 案例沒寫 se 的補 se = "corrected"（CUT_SE=corrected），
#     g289（sandwich）、g293（md）照原樣，預期 torch 報錯（R4）
#   - TMB 與 torch 各配適一次（control$laplace_engine），各自的眾數閘門（TD29；cut 按模組判，§3.2）
#   - R1：固定 φ（建模時的 obj$par 與 1.01 p + 0.01）兩個物件的 fn、gr。cut 案例在兩個模組的模式上各比一次
#     （模式取自 TMB 的兩步配適：模組 1 的模式、ψ̂ 固定的模組 2 模式）
#   - R2：同一個眾數（TMB 的 p̂）兩個物件的 fn、gr；各自 ML 的 nll、par
#   - R3：SE（vcov()；torch 的差分在內層 1e-12 下算）；另在 1e-8 下算一次 torch 的 SE 當對照
#   - R5：torch 每次內層求解的步數、浮點極限停止；最後眾數那一次
#   - R7：兩邊的配適時間（只報告）
# 輸出：<out_dir>/<id>.rds 與 <out_dir>/summary_<第一個 id>.csv
args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]
ids <- strsplit(args[2], ",")[[1]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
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
gate_of <- function(f) {
  if (inherits(f, "jaba_cut")) {
    g1 <- mode_gate(f$modular$stage1$opt$polish)
    g2 <- mode_gate(f$opt$polish)
    return(list(gate = g1 && g2, m1 = g1, m2 = g2, nu = c(f$modular$stage1$opt$polish$nu, f$opt$polish$nu),
      moved = c(f$modular$stage1$opt$polish$moved, f$opt$polish$moved)))
  }
  list(gate = mode_gate(f$opt$polish), m1 = NA, m2 = NA, nu = f$opt$polish$nu, moved = f$opt$polish$moved)
}
# 一個模式（TMB 物件）在固定 φ 的比較：torch 物件新建
probe_fixed <- function(model, pts, tc = list(chunks = 8L, threads = NULL)) {
  o <- torch_laplace_obj(model, model$obj$par, n_chunk = tc$chunks)
  out <- lapply(pts, \(p) {
    fr <- as.numeric(model$obj$fn(p))
    gr_r <- as.numeric(model$obj$gr(p))
    ft <- as.numeric(o$fn(p))
    gr_t <- as.numeric(o$gr(p))
    c(fn_rel = rel(ft, fr), gr_abs = max(abs(gr_t - gr_r)), fn_tmb = fr)
  })
  list(tab = do.call(rbind, out), itrace = do.call(rbind, o$torch_stats$itrace))
}
itrace_of <- function(f) {
  st <- f$model$obj$torch_stats
  if (is.null(st)) return(NULL)
  do.call(rbind, st$itrace)
}
# SE：cut 是配適時算好的修正 SE（fit$cov）；其他是 vcov()。tol：torch 差分時的內層停止條件（對照用，cut 不重算）
se_of <- function(f, tol = NULL) {
  if (inherits(f, "jaba_cut")) return(if (is.null(tol)) sqrt(diag(f$cov)) else NULL)
  if (!is.null(tol)) {
    old <- options(jaba.torch_se_tol = tol)
    on.exit(options(old))
  }
  tryCatch(sqrt(diag(vcov(f))), error = function(e) rep(NA_real_, length(f$par)))
}

rows <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  res <- list(id = id, is_cut = isTRUE(r$is_cut))
  t0 <- proc.time()[["elapsed"]]
  fr <- tryCatch(suppressWarnings(suppressMessages(run_case(case, ml_args(case, "tmb")))), error = function(e) e)
  res$sec_tmb <- proc.time()[["elapsed"]] - t0
  t0 <- proc.time()[["elapsed"]]
  ft <- tryCatch(suppressWarnings(suppressMessages(run_case(case, ml_args(case, "torch")))), error = function(e) e)
  res$sec_torch <- proc.time()[["elapsed"]] - t0
  res$err_tmb <- if (inherits(fr, "error")) conditionMessage(fr)
  res$err_torch <- if (inherits(ft, "error")) conditionMessage(ft)
  if (is.null(res$err_tmb)) {
    res$gate_tmb <- gate_of(fr)
    res$nll_tmb <- fr$nll
    res$par_tmb <- fr$par
    # R1：固定 φ。cut 案例在兩個模組的模式上各比一次
    mods <- if (res$is_cut) list(m1 = fr$modular$stage1$model, m2 = fr$model) else list(m = fr$model)
    res$r1 <- lapply(mods, \(md) tryCatch({
      md$obj <- md$tmb_obj %||% md$obj
      probe_fixed(md, list(md$obj$par, 1.01 * md$obj$par + 0.01))
    }, error = function(e) conditionMessage(e)))
    # R2：同一個眾數（TMB 的 p̂），兩個物件。cut 案例：模組 2 在 TMB 的 ψ̂ 下
    pm <- if (res$is_cut) list(m1 = list(fr$modular$stage1$model, fr$modular$stage1$par), m2 = list(fr$model, fr$par)) else
      list(m = list(fr$model, fr$par))
    res$r2_same <- lapply(pm, \(x) tryCatch(probe_fixed(x[[1]], list(x[[2]]))$tab, error = function(e) conditionMessage(e)))
    res$se_tmb <- se_of(fr)
    if (res$is_cut) res$se1_tmb <- sqrt(diag(vcov(fr$modular$stage1)))
  }
  if (is.null(res$err_torch)) {
    res$gate_torch <- gate_of(ft)
    res$nll_torch <- ft$nll
    res$par_torch <- ft$par
    res$engine_torch <- ft$laplace_engine
    res$itrace <- itrace_of(ft)
    if (res$is_cut) res$itrace_m1 <- itrace_of(ft$modular$stage1)
    # 最後眾數那一次：在 p̂ 再求一次（記憶的 key 相同就是同一次）
    res$final_solve <- tryCatch({
      ft$model$obj$fn(ft$par)
      tail(do.call(rbind, ft$model$obj$torch_stats$itrace), 1)
    }, error = function(e) NULL)
    res$se_torch <- se_of(ft)
    res$se_torch_tol8 <- se_of(ft, 1e-8)
    if (res$is_cut) res$se1_torch <- sqrt(diag(vcov(ft$modular$stage1)))
  }
  saveRDS(res, file.path(out_dir, paste0(id, ".rds")))
  r1max <- function(col) {
    v <- unlist(lapply(res$r1, \(x) if (is.list(x)) x$tab[, col] else NA))
    if (length(v) == 0) NA else max(v)
  }
  same <- unlist(lapply(res$r2_same, \(x) if (is.matrix(x)) x[, "fn_rel"] else NA))
  srow <- data.frame(id = id, is_cut = res$is_cut,
    err_tmb = substr(res$err_tmb %||% "", 1, 100), err_torch = substr(res$err_torch %||% "", 1, 160),
    r1_fn_rel = r1max("fn_rel"), r1_gr_abs = r1max("gr_abs"),
    gate_tmb = res$gate_tmb$gate %||% NA, gate_torch = res$gate_torch$gate %||% NA,
    nu_tmb = max(res$gate_tmb$nu %||% NA), nu_torch = max(res$gate_torch$nu %||% NA),
    moved_tmb = all(res$gate_tmb$moved %||% NA), moved_torch = all(res$gate_torch$moved %||% NA),
    same_fn_rel = if (length(same)) max(same) else NA,
    nll_rel = if (!is.null(res$nll_torch) && !is.null(res$nll_tmb)) rel(res$nll_torch, res$nll_tmb) else NA,
    par_abs = if (!is.null(res$par_torch) && !is.null(res$par_tmb)) max(abs(res$par_torch - res$par_tmb)) else NA,
    se_rel = if (!is.null(res$se_torch) && !is.null(res$se_tmb)) max(abs(res$se_torch / res$se_tmb - 1)) else NA,
    se_rel_tol8 = if (!is.null(res$se_torch_tol8) && !is.null(res$se_tmb)) max(abs(res$se_torch_tol8 / res$se_tmb - 1)) else NA,
    steps_mean = if (!is.null(res$itrace)) mean(res$itrace[, "steps"], na.rm = TRUE) else NA,
    steps_max = if (!is.null(res$itrace)) max(c(res$itrace[, "steps"], res$itrace_m1[, "steps"]), na.rm = TRUE) else NA,
    n_floor_all = if (!is.null(res$itrace)) sum(res$itrace[, "n_floor"], na.rm = TRUE) else NA,
    floor_final = if (!is.null(res$final_solve)) res$final_solve[1, "n_floor"] else NA,
    sec_tmb = res$sec_tmb, sec_torch = res$sec_torch)
  rows[[length(rows) + 1]] <- srow
  with(srow, cat(sprintf(paste0("%s cut %d | R1 fn %.1e gr %.1e | gate tmb %s torch %s (nu %.1e / %.1e) | same %.1e nll %.1e ",
    "par %.1e | SE %.1e (1e-8: %.1e) | steps %.2f max %s floor %s/%s | %.1f s vs %.1f s %s%s\n"), id, is_cut, r1_fn_rel,
    r1_gr_abs, gate_tmb, gate_torch, nu_tmb, nu_torch, same_fn_rel, nll_rel, par_abs, se_rel, se_rel_tol8, steps_mean,
    steps_max, n_floor_all, floor_final, sec_tmb, sec_torch, err_tmb, if (nzchar(err_torch)) paste(" TORCH ERR:", err_torch) else "")))
}
utils::write.csv(do.call(rbind, rows), file.path(out_dir, sprintf("summary_%s.csv", ids[1])), row.names = FALSE)
