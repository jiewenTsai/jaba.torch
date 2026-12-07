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
first_line <- function(e) substr(strsplit(conditionMessage(e), "\n")[[1]][1], 1, 160)
probe <- function(model) {
  o <- torch_laplace_obj(model, model$obj$par)
  p <- model$obj$par
  fr <- as.numeric(model$obj$fn(p))
  ft <- as.numeric(o$fn(p))
  g <- max(abs(as.numeric(o$gr(p)) - as.numeric(model$obj$gr(p)))) / max(1, max(abs(as.numeric(model$obj$gr(p)))))
  c(fn_rel = abs(ft - fr) / max(1, abs(fr)), gr_rel = g)
}
rows <- list()
for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case)
  code <- a[[1]]
  ses <- if (inherits(code, "jaba_dsl")) cut_se_of(code$expr) else character()
  why <- ""
  fn_rel <- NA_real_
  gr_rel <- NA_real_
  if (!is.null(a$weights) || !is.null(a$control$weights)) why <- "weights（jaba_ml() 的 torch 不做加權）"
  if (why == "" && any(ses %in% c("sandwich", "md", "auto"))) {
    why <- sprintf("cut(se = \"%s\") 要逐單位分數（T4）", ses[ses %in% c("sandwich", "md", "auto")][1])
  }
  if (why == "") {
    if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
    res <- tryCatch({
      if (isTRUE(r$is_cut)) {
        fr <- suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE)))
        rbind(probe(fr$modular$stage1$model), probe(fr$model))
      } else {
        b <- a
        b$method <- NULL
        b$control <- NULL
        m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
        rbind(probe(m))
      }
    }, error = function(e) e)
    if (inherits(res, "error")) {
      why <- paste("torch 建物件或求值出錯：", sub("^jaba\\.torch: ", "", first_line(res)))
    } else {
      fn_rel <- max(res[, "fn_rel"])
      gr_rel <- max(res[, "gr_rel"])
      if (!is.finite(fn_rel) || fn_rel > 1e-8) why <- sprintf("φ₀ 的 fn 和 TMB 不合（相對差 %.2g）", fn_rel)
    }
  }
  rows[[id]] <- data.frame(id = id, scope = if (why == "") "D1" else "out", why = why, fn_rel = fn_rel, gr_rel = gr_rel)
  cat(sprintf("%s %-4s fn %.1e gr %.1e %s\n", id, rows[[id]]$scope, fn_rel, gr_rel, why))
}
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab/jaba_torch/d1_inventory.csv"), row.names = FALSE)
print(table(out$scope))
