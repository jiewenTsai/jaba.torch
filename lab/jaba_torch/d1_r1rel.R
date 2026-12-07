# （改寫自 d1_inventory.R 的重播部分）
# 任務 Y（TE34）：R1 的新門檻 ‖Δgr‖∞ / max(‖gr‖∞, 1) ≤ 1e-10，且每個元素的絕對差 ≤ 1e-6。d1_check 的探測點
# （TMB 配適後模式的 obj$par 與 1.01 p + 0.01；cut 兩個模組各一次）上重算，torch 用預設內層停止條件 1e-8 與 1e-12 各一次。
# 用法：bash run.sh d1_r1rel.R（JABA_SRC：分叉版）→ d1_r1rel.csv。下面原檔頭的說明是盤點用的：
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
  mods <- if (inherits(fr, "jaba_cut")) list(fr$modular$stage1$model, fr$model) else list(fr$model)
  for (md in mods) {
    o <- torch_laplace_obj(md, md$obj$par)
    for (p in list(md$obj$par, 1.01 * md$obj$par + 0.01)) {
      gr <- as.numeric(md$obj$gr(p))
      g8 <- as.numeric(o$gr(p))
      g12 <- o$with_tol(1e-12, as.numeric(o$gr(p)))
      s <- max(1, max(abs(gr)))
      rows[[length(rows) + 1]] <- data.frame(id = id, abs8 = max(abs(g8 - gr)), rel8 = max(abs(g8 - gr)) / s,
        abs12 = max(abs(g12 - gr)), rel12 = max(abs(g12 - gr)) / s, gmax = max(abs(gr)))
    }
  }
  x <- do.call(rbind, rows[vapply(rows, \(z) z$id == id, logical(1))])
  cat(sprintf("%s rel8 %.1e abs8 %.1e | rel12 %.1e abs12 %.1e | max|g| %.3g\n", id, max(x$rel8), max(x$abs8), max(x$rel12),
    max(x$abs12), max(x$gmax)))
}
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab/jaba_torch/d1_r1rel.csv"), row.names = FALSE)
agg <- aggregate(cbind(rel8, abs8, rel12, abs12) ~ id, out, max)
cat(sprintf("cases %d; inner 1e-8: rel > 1e-10 in %d (%s), abs > 1e-6 in %d; inner 1e-12: rel > 1e-10 in %d, abs > 1e-6 in %d\n",
  nrow(agg), sum(agg$rel8 > 1e-10), paste(agg$id[agg$rel8 > 1e-10], collapse = " "), sum(agg$abs8 > 1e-6),
  sum(agg$rel12 > 1e-10), sum(agg$abs12 > 1e-6)))
cat(sprintf("max rel8 %.2e (%s), max rel12 %.2e (%s)\n", max(agg$rel8), agg$id[which.max(agg$rel8)], max(agg$rel12),
  agg$id[which.max(agg$rel12)]))
