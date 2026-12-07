# 任務 Z1b：同 z1_r1_fngr.R，輸出改成 z1b_r1*.csv（commit 1951ecf 之後重跑）
# 任務 Z1（eng_Z1 §3 Z1-c、Z1-e）：自動批數之後重跑 d1_r1rel_td37.R 的 R1，另記 fn + gr 的時間（φ₀，TMB 與 torch 各 5 次取中位數）
# 與 torch 實際的批數。輸出 z1b_r1.csv、z1b_r1_time.csv。下面是原檔頭：
# 任務 Y2（使用者 TD37）：R1 的新門檻，兩條都要成立：
#   1. ‖Δgr‖∞ / max(‖gr‖∞, 1) ≤ 1e-10；2. 每個元素 |Δg_i| ≤ 1e-6 × max(|g_i|, 1)（g_i 取 TMB）。
# 主判定用 torch 內層 1e-12；預設內層 1e-8 只記錄。探測點、範圍同 d1_r1rel.R。每個元素存一列。
# 用法：bash run.sh d1_r1rel_td37.R（JABA_SRC：分叉版）→ d1_r1rel_td37.csv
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
    o <- torch_laplace_obj(md, md$obj$par)
    p0 <- md$obj$par
    tm <- function(f) stats::median(vapply(1:5, \(i) system.time({f$fn(p0); f$gr(p0)})[["elapsed"]], numeric(1)))
    times[[length(times) + 1]] <- data.frame(id = id, module = mn, sec_tmb = tm(md$obj), sec_torch = tm(o),
      n_chunk = o$jaba_torch_laplace$n_chunk)
    pts <- list(p1 = md$obj$par, p2 = 1.01 * md$obj$par + 0.01)
    for (pn in names(pts)) {
      p <- pts[[pn]]
      gr <- as.numeric(md$obj$gr(p))
      # 先算預設內層（1e-8），再收緊到 1e-12：反過來的話 1e-8 那次會從 1e-12 的解暖啟動，量不到預設內層的誤差
      g8 <- as.numeric(o$gr(p))
      g12 <- o$with_tol(1e-12, as.numeric(o$gr(p)))
      s <- max(1, max(abs(gr)))
      rows[[length(rows) + 1]] <- data.frame(id = id, module = mn, point = pn, elem = seq_along(gr), par = names(p),
        g_tmb = gr, d12 = abs(g12 - gr), d8 = abs(g8 - gr),
        c1_12 = max(abs(g12 - gr)) / s, c2_12 = abs(g12 - gr) / pmax(abs(gr), 1),
        c1_8 = max(abs(g8 - gr)) / s, c2_8 = abs(g8 - gr) / pmax(abs(gr), 1))
    }
  }
  x <- do.call(rbind, rows[vapply(rows, \(z) z$id[1] == id, logical(1))])
  cat(sprintf("%s | 1e-12: c1 %.1e c2 %.1e | 1e-8: c1 %.1e c2 %.1e\n", id, max(x$c1_12), max(x$c2_12), max(x$c1_8),
    max(x$c2_8)))
}
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab/jaba_torch/z1b_r1.csv"), row.names = FALSE)
tt_ <- do.call(rbind, times)
utils::write.csv(tt_, file.path(root, "lab/jaba_torch/z1b_r1_time.csv"), row.names = FALSE)
ratio <- tt_$sec_torch / pmax(tt_$sec_tmb, 1e-4)
cat(sprintf("time fn+gr torch/tmb: median %.1f, range %.1f to %.1f; chunks used: %s\n", stats::median(ratio), min(ratio),
  max(ratio), paste(names(table(tt_$n_chunk)), table(tt_$n_chunk), sep = ":", collapse = " ")))
agg <- aggregate(cbind(c1_12, c2_12, c1_8, c2_8) ~ id, out, max)
fail <- out[out$c1_12 > 1e-10 | out$c2_12 > 1e-6, ]
cat(sprintf("cases %d, rows %d; inner 1e-12 (verdict): c1 > 1e-10 in %d cases, c2 > 1e-6 in %d cases\n", nrow(agg),
  nrow(out), sum(agg$c1_12 > 1e-10), sum(agg$c2_12 > 1e-6)))
cat(sprintf("inner 1e-12: max c1 %.2e (%s), max c2 %.2e (%s)\n", max(agg$c1_12), agg$id[which.max(agg$c1_12)],
  max(agg$c2_12), agg$id[which.max(agg$c2_12)]))
cat(sprintf("inner 1e-8 (record only): max c1 %.2e (%s), max c2 %.2e (%s); c1 > 1e-10 in %d, c2 > 1e-6 in %d\n",
  max(agg$c1_8), agg$id[which.max(agg$c1_8)], max(agg$c2_8), agg$id[which.max(agg$c2_8)], sum(agg$c1_8 > 1e-10),
  sum(agg$c2_8 > 1e-6)))
g <- out[out$id == "g098", ]
cat(sprintf("g098 inner 1e-12: c1 %.2e, c2 %.2e\n", max(g$c1_12), max(g$c2_12)))
if (nrow(fail) > 0) {
  cat("FAIL rows (inner 1e-12):\n")
  print(fail[, c("id", "module", "point", "elem", "par", "g_tmb", "d12", "c1_12", "c2_12")], digits = 3)
}
