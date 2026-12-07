# TD-R（D1 設計前的盤點）：golden 裡純 Laplace（torch_layers = "laplace"）的案例，逐案建模，記
#   k（Laplace 元素數）、單位數與最大單位維度（依 Laplace 變數的單位標記）、單位間有沒有耦合（全域的 Laplace 元素）、
#   逐單位函數能不能被 torch_prepare 的規則讀（敘述種類、變換）、TMB 物件 fn + gr 一次的時間。
# cut 案例跑整個配適，取第一步與第二步的模式各記一列。
# 用法：JABA_SRC=<jaba.torch> bash run.sh d1_scan.R [ids 逗號分隔，預設全部]
args <- commandArgs(trailingOnly = TRUE)
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
options(jaba.internal_bugs = TRUE)
ns <- environment(jaba)
build_formals <- names(formals(get("jaba_build_code", envir = ns)))
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
ids <- if (length(args) >= 1) strsplit(args[1], ",")[[1]] else reg$id[reg$torch_layers %in% "laplace"]

replay <- function(case, mode) {
  a <- case$args
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  if (mode == "build" && !is.null(a$method)) {
    mm <- get("match_method", envir = ns)(a$method)
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    a <- c(a[which(nms == "" | is.na(nms))], a[keep])
    if (mm %in% c("bayes", "mcmc", "stan")) a$bayes <- TRUE
  }
  do.call(get("jaba_build_code", envir = ns), a, quote = TRUE)
}

# torch_prepare() 的敘述檢查，換成以 Laplace 變數為單位（純 Laplace 沒有 sr）
readable <- function(model, ul) {
  fu <- model$make_unit_f(ul$unit_gid, ul$n_unit)
  stmts <- as.list(body(fu))[-1]
  is_llu <- vapply(stmts, \(s) is.call(s) && identical(s[[1]], as.name("<-")) &&
    identical(s[[2]], as.name(".llu")), logical(1))
  other_txt <- vapply(stmts[!is_llu], \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  skip <- grepl(paste0("^(\\.ll|\\.jac|\\.llu) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_identity|",
    "<- \\.tr\\$x$|\\.jac \\+ \\.tr\\$jac|\\.put_random|^\\.llu$"), other_txt)
  kinds <- vapply(model$ir$layer$transform, \(x) x$kind, character(1))
  why <- c(if (any(!skip)) paste("statements:", substr(other_txt[!skip][1], 1, 60)),
    if (any(kinds != "identity")) paste("transform:", paste(unique(kinds[kinds != "identity"]), collapse = "/")))
  if (length(why) == 0) "ok" else paste(why, collapse = "; ")
}

one_model <- function(id, part, model, r) {
  lay <- model$layers
  rnd <- lay$random
  k <- sum(lengths(model$idx[rnd]))
  ul <- tryCatch(unit_labels(model$ir, rnd, character(), model$idx), error = function(e) e)
  if (inherits(ul, "error")) {
    n_unit <- NA
    max_dim <- NA
    n_glob <- NA
    rd <- paste("unit_labels:", substr(conditionMessage(ul), 1, 60))
  } else {
    eu <- ul$elem_unit
    n_unit <- ul$n_unit
    dims <- tabulate(eu[!is.na(eu) & eu <= n_unit], n_unit)
    max_dim <- if (length(dims)) max(dims) else 0L
    n_glob <- sum(is.na(eu) | eu > n_unit)
    rd <- tryCatch(readable(model, ul), error = function(e) paste("make_unit_f:", substr(conditionMessage(e), 1, 60)))
  }
  obj <- model$obj
  p <- obj$par
  t0 <- proc.time()[["elapsed"]]
  for (i in 1:3) {
    obj$fn(p)
    obj$gr(p)
  }
  sec_fg <- (proc.time()[["elapsed"]] - t0) / 3
  data.frame(id = id, part = part, mplus = r$mplus, lap_class = r$lap_class, torch_scan = r$torch_scan,
    n_par = length(p), k = k, n_unit = n_unit, max_dim = max_dim, n_glob = n_glob,
    sr = length(lay$sr), marg = length(lay$marginalize), readable = rd, sec_fg_tmb = sec_fg)
}

rows <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(gdir, r$path))
  res <- tryCatch({
    if (isTRUE(r$is_cut)) {
      fit <- suppressWarnings(suppressMessages(replay(case, "fit")))
      rbind(one_model(id, "stage1", fit$modular$stage1$model, r), one_model(id, "stage2", fit$model, r))
    } else {
      m <- suppressWarnings(suppressMessages(replay(case, "build")))
      one_model(id, "model", m, r)
    }
  }, error = function(e) data.frame(id = id, part = "error", mplus = r$mplus, lap_class = r$lap_class,
    torch_scan = r$torch_scan, n_par = NA, k = NA, n_unit = NA, max_dim = NA, n_glob = NA, sr = NA, marg = NA,
    readable = paste("build:", substr(conditionMessage(e), 1, 80)), sec_fg_tmb = NA))
  rows[[length(rows) + 1]] <- res
  for (i in seq_len(nrow(res))) with(res[i, ], cat(sprintf("%s %-6s k %5s units %5s dim %2s glob %4s sr %s %s\n",
    id, part, k, n_unit, max_dim, n_glob, sr, readable)))
}
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab", "jaba_torch", "d1_scan.csv"), row.names = FALSE)
