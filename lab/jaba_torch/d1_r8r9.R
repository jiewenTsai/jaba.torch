# D1 R8（可重現）與 R9（torch 配適的 fit$model 用 tmb 重估）。eng_D1 §3、§3.1。
# 用法：bash run.sh d1_r8r9.R <out.rds>（JABA_SRC：分叉版）。R8 的兩個行程：同一個指令跑兩次，比兩個 out.rds
# R8：5 案（g238 與隨機抽的 4 個非 cut 案：g244、g257、g275、g276，random.seed(8)），同一個行程裡新建物件各跑兩次 torch
# R9：同 5 案，jaba_ml(fit_torch$model, control = tmb) 對 jaba_ml(<重建>, control = tmb)：逐位元比 nll、par；
#     torch 物件數（options(jaba.torch_trace)）不增加；fit 標成 tmb
out_rds <- commandArgs(trailingOnly = TRUE)[1]
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
options(jaba.internal_bugs = TRUE, jaba.torch_trace = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))
force_cut_se <- function(x) {
  if (!is.call(x)) return(x)
  if (identical(x[[1]], as.name("cut")) && !"se" %in% names(x)) x$se <- "corrected"
  for (i in seq_along(x)[-1]) if (!is.null(x[[i]])) x[[i]] <- force_cut_se(x[[i]])
  x
}
ml_args <- function(case, engine) {
  a <- case$args
  if (inherits(a[[1]], "jaba_dsl")) a[[1]]$expr <- force_cut_se(a[[1]]$expr)
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") {
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    a <- c(a[which(nms == "" | is.na(nms))], a[keep])
    a$bayes <- NULL
  }
  a$method <- "ml"
  a$control <- utils::modifyList(a$control %||% list(), list(laplace_engine = engine))
  a
}
run <- function(id, engine) {
  case <- read_case(file.path(gdir, reg$path[reg$id == id]), id, ns_fork)
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  suppressWarnings(suppressMessages(do.call(jaba_build_code, ml_args(case, engine), quote = TRUE)))
}
res <- list()
for (id in c("g238", "g244", "g257", "g275", "g276")) {
  f1 <- run(id, "torch")
  f2 <- run(id, "torch")
  # R9：cut 的 fit$model 是第二步的模式；非 cut 是完整模式。重建用同一個 case 的 tmb 配適
  n0 <- length(torch_state$stats)
  fa <- suppressWarnings(suppressMessages(jaba_ml(f1$model, control = list(laplace_engine = "tmb"))))
  n_new <- length(torch_state$stats) - n0
  fb <- if (inherits(f1, "jaba_cut")) {
    suppressWarnings(suppressMessages(jaba_ml(run(id, "tmb")$model, control = list(laplace_engine = "tmb"))))
  } else {
    run(id, "tmb")
  }
  res[[id]] <- list(nll = c(f1$nll, f2$nll), par1 = f1$par, par2 = f2$par, gate = c(mode_gate(f1$opt$polish),
    mode_gate(f2$opt$polish)), r9_identical_nll = identical(fa$nll, fb$nll), r9_identical_par = identical(fa$par, fb$par),
    r9_nll_diff = fa$nll - fb$nll, r9_par_diff = max(abs(fa$par - fb$par)), r9_engine = fa$laplace_engine,
    r9_torch_objects = n_new, r9_is_torch = is_torch_laplace(fa$model$obj))
  with(res[[id]], cat(sprintf(paste0("%s R8 nll %.15f %.15f diff %.2e par %.2e gate %s | R9 identical nll %s par %s ",
    "(diff %.2e, %.2e) engine %s torch objects %d\n"), id, nll[1], nll[2], diff(nll), max(abs(par1 - par2)),
    paste(gate, collapse = "/"), r9_identical_nll, r9_identical_par, r9_nll_diff, r9_par_diff, r9_engine,
    r9_torch_objects)))
}
saveRDS(res, out_rds)
