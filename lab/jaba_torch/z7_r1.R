# 任務 Z7-1、Z7-2（eng_Z7 §3）：D1 範圍的 golden 案例上，單一 ELGM 樣板對 TMB 的 R1（TD37，內層 1e-12）、fn 相對差，
# 與每次 fn+gr 的時間（D1 對樣板，p₀ + 1e-4·i 依序 5 點的中位數）。範圍外（建不起來或驗證不過）照實記下原因。
# 用法：JABA_SRC=<分叉版> Rscript z7_r1.R → z7_r1.csv、z7_time.csv。重播部分抄自 d1_r1rel_td37.R
# 任務 Y（研究組 audit_X §2.3）：D1 盤點改成實際求值。對每個純 Laplace 的 golden 案例（d1_cases.csv 的 124 案），
# 用 ML 重播的模式（同 d1_check.R：method = "ml"，cut 沒寫 se 的補 "corrected"）在 φ₀ 上建 torch 物件、求一次 fn 與 gr，
# 和 TMB 在同一點比。範圍內 = 建得起來、求值沒出錯、fn 相對差 ≤ 1e-8，而且呼叫裡沒有 jaba_ml() 不支援的設定
# （weights；cut 的 se 是 sandwich／md）。cut 案例：先用 TMB 配適兩步，在模組 1 與第二步的模式上各求一次。
# 用法：bash run.sh d1_inventory.R（JABA_SRC：分叉版）→ d1_inventory.csv
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
ids <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_cases.csv"), stringsAsFactors = FALSE)$id
build_formals <- names(formals(jaba_build_code))
is_cut_call <- function(x) is.call(x) && identical(x[[1]], as.name("cut"))
cut_se_of <- function(x) {
  if (!is.call(x)) return(character())
  out <- if (is_cut_call(x) && "se" %in% names(x)) as.character(x$se) else character()
  unique(c(out, unlist(lapply(as.list(x)[-1], \(y) if (is.null(y)) character() else cut_se_of(y)))))
}
force_cut_se <- function(x) {
  if (!is.call(x)) return(x)
  if (is_cut_call(x) && !"se" %in% names(x)) x$se <- "corrected"
  for (i in seq_along(x)[-1]) if (!is.null(x[[i]])) x[[i]] <- force_cut_se(x[[i]])
  x
}
ml_args <- function(case) {
  a <- case$args
  if (inherits(a[[1]], "jaba_dsl") && !length(cut_se_of(a[[1]]$expr))) a[[1]]$expr <- force_cut_se(a[[1]]$expr)
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") {
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    a <- c(a[which(nms == "" | is.na(nms))], a[keep])
    a$bayes <- NULL
  }
  a$method <- "ml"
  a$control <- utils::modifyList(a$control %||% list(), list(laplace_engine = "tmb"))
  a
}
ids <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_cases.csv"), stringsAsFactors = FALSE)
ids <- ids$id[ids$scope == "D1"]
rows <- list()
scope <- list()
times <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case)
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  fr <- tryCatch(suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE))), error = function(e) e)
  if (inherits(fr, "error")) {
    cat(id, "TMB error", conditionMessage(fr), "\n")
    next
  }
  mods <- if (inherits(fr, "jaba_cut")) list(m1 = fr$modular$stage1$model, m2 = fr$model) else list(m = fr$model)
  for (mn in names(mods)) {
    md <- mods[[mn]]
    oe <- tryCatch(torch_elgm_obj(md, md$obj$par), error = function(e) e)
    if (inherits(oe, "error")) {
      cat(id, mn, "OUT:", conditionMessage(oe), "\n")
      scope[[length(scope) + 1]] <- data.frame(id = id, module = mn, in_scope = FALSE, why = conditionMessage(oe))
      next
    }
    scope[[length(scope) + 1]] <- data.frame(id = id, module = mn, in_scope = TRUE, why = "")
    pts <- list(p1 = md$obj$par, p2 = 1.01 * md$obj$par + 0.01)
    for (pn in names(pts)) {
      p <- pts[[pn]]
      gr <- as.numeric(md$obj$gr(p))
      fv <- as.numeric(md$obj$fn(p))
      g12 <- oe$with_tol(1e-12, as.numeric(oe$gr(p)))
      f12 <- oe$with_tol(1e-12, oe$fn(p))
      s <- max(1, max(abs(gr)))
      rows[[length(rows) + 1]] <- data.frame(id = id, module = mn, point = pn, elem = seq_along(gr), par = names(p),
        g_tmb = gr, d12 = abs(g12 - gr), c1_12 = max(abs(g12 - gr)) / s, c2_12 = abs(g12 - gr) / pmax(abs(gr), 1),
        fn_rel = abs(f12 - fv) / max(1, abs(fv)))
    }
    o1 <- torch_laplace_obj(md, md$obj$par, n_chunk = 1L)
    p0 <- md$obj$par
    tm <- function(o) {
      o$fn(p0)
      o$gr(p0)
      stats::median(vapply(1:5, \(i) system.time({
        q <- p0 + 1e-4 * i
        o$fn(q)
        o$gr(q)
      })[["elapsed"]], numeric(1)))
    }
    t1 <- tm(o1)
    t2 <- tm(oe)
    times[[length(times) + 1]] <- data.frame(id = id, module = mn, sec_d1 = t1, sec_elgm = t2,
      speedup = t1 / max(t2, 1e-4), n_unit = oe$jaba_torch_laplace$n_unit, d = oe$jaba_torch_laplace$max_dim)
    x <- do.call(rbind, rows[vapply(rows, \(z) z$id[1] == id && z$module[1] == mn, logical(1))])
    cat(sprintf("%s %s | c1 %.1e c2 %.1e fn_rel %.1e | D1 %.4f s elgm %.4f s x%.1f\n", id, mn, max(x$c1_12),
      max(x$c2_12), max(x$fn_rel), t1, t2, t1 / max(t2, 1e-4)))
  }
}
out <- do.call(rbind, rows)
sc <- do.call(rbind, scope)
tt_ <- do.call(rbind, times)
utils::write.csv(out, file.path(root, "lab/jaba_torch/z7_r1.csv"), row.names = FALSE)
utils::write.csv(sc, file.path(root, "lab/jaba_torch/z7_scope.csv"), row.names = FALSE)
utils::write.csv(tt_, file.path(root, "lab/jaba_torch/z7_time.csv"), row.names = FALSE)
agg <- aggregate(cbind(c1_12, c2_12, fn_rel) ~ id, out, max)
cat(sprintf("in scope: %d of %d cases (%d of %d modules); R1 fails: c1 > 1e-10 in %d, c2 > 1e-6 in %d; max c1 %.2e (%s), max fn_rel %.2e\n",
  length(unique(sc$id[sc$in_scope])), length(unique(sc$id)), sum(sc$in_scope), nrow(sc), sum(agg$c1_12 > 1e-10),
  sum(agg$c2_12 > 1e-6), max(agg$c1_12), agg$id[which.max(agg$c1_12)], max(agg$fn_rel)))
cat(sprintf("speedup (D1 / elgm, fn+gr): median %.2f, range %.2f to %.2f over %d modules\n", stats::median(tt_$speedup),
  min(tt_$speedup), max(tt_$speedup), nrow(tt_)))
