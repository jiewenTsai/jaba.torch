# 任務 Z7-4（Mac mini 可攜版）：重跑 D1 R1 87 案回歸（TD37 門檻，內層 1e-12），
# 並記錄是否觸發浮點底警告（驗證正常 87 案 0 誤報）與對照 z1b_r1.csv。
root <- Sys.getenv("JABA_SRC", getwd())
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(root, quiet = TRUE))
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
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
  for (i in seq_along(x)[-1]) {
    if (!is.null(x[[i]])) x[[i]] <- force_cut_se(x[[i]])
  }
  x
}
ml_args <- function(case) {
  a <- case$args
  if (inherits(a[[1]], "jaba_dsl") && !length(cut_se_of(a[[1]]$expr))) {
    a[[1]]$expr <- force_cut_se(a[[1]]$expr)
  }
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

ids_df <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_cases.csv"), stringsAsFactors = FALSE)
ids <- ids_df$id[ids_df$scope == "D1"]

rows <- list()
times <- list()
warn_msgs <- character()

capture_eval <- function(expr, tag) {
  withCallingHandlers(
    expr,
    warning = function(w) {
      warn_msgs <<- c(warn_msgs, paste0(tag, ": ", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }
  )
}

for (id in ids) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  a <- ml_args(case)
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  fr <- tryCatch(
    suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE))),
    error = function(e) e
  )
  if (inherits(fr, "error")) {
    cat(id, "TMB error", conditionMessage(fr), "\n")
    next
  }
  mods <- if (inherits(fr, "jaba_cut")) {
    list(m1 = fr$modular$stage1$model, m2 = fr$model)
  } else {
    list(m = fr$model)
  }
  for (mn in names(mods)) {
    md <- mods[[mn]]
    o <- capture_eval(torch_laplace_obj(md, md$obj$par), paste(id, mn, "build"))
    p0 <- md$obj$par
    tm_tmb <- stats::median(vapply(1:5, \(i) {
      system.time({
        md$obj$fn(p0)
        md$obj$gr(p0)
      })[["elapsed"]]
    }, numeric(1)))
    tm_torch <- stats::median(vapply(1:5, \(i) {
      system.time({
        capture_eval(o$fn(p0), paste(id, mn, "time_fn"))
        capture_eval(o$gr(p0), paste(id, mn, "time_gr"))
      })[["elapsed"]]
    }, numeric(1)))
    times[[length(times) + 1L]] <- data.frame(
      id = id,
      module = mn,
      sec_tmb = tm_tmb,
      sec_torch = tm_torch,
      n_chunk = o$jaba_torch_laplace$n_chunk
    )
    pts <- list(p1 = md$obj$par, p2 = 1.01 * md$obj$par + 0.01)
    for (pn in names(pts)) {
      p <- pts[[pn]]
      gr <- as.numeric(md$obj$gr(p))
      g8 <- capture_eval(as.numeric(o$gr(p)), paste(id, mn, pn, "tol1e-8"))
      g12 <- capture_eval(o$with_tol(1e-12, as.numeric(o$gr(p))), paste(id, mn, pn, "tol1e-12"))
      s <- max(1, max(abs(gr)))
      rows[[length(rows) + 1L]] <- data.frame(
        id = id,
        module = mn,
        point = pn,
        elem = seq_along(gr),
        par = names(p),
        g_tmb = gr,
        d12 = abs(g12 - gr),
        d8 = abs(g8 - gr),
        c1_12 = max(abs(g12 - gr)) / s,
        c2_12 = abs(g12 - gr) / pmax(abs(gr), 1),
        c1_8 = max(abs(g8 - gr)) / s,
        c2_8 = abs(g8 - gr) / pmax(abs(gr), 1)
      )
    }
  }
  x <- do.call(rbind, rows[vapply(rows, \(z) z$id[1] == id, logical(1))])
  cat(sprintf(
    "%s | 1e-12: c1 %.1e c2 %.1e | 1e-8: c1 %.1e c2 %.1e\n",
    id, max(x$c1_12), max(x$c2_12), max(x$c1_8), max(x$c2_8)
  ))
}

out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab/jaba_torch/z7_d1_r1_mac.csv"), row.names = FALSE)
tt_ <- do.call(rbind, times)
utils::write.csv(tt_, file.path(root, "lab/jaba_torch/z7_d1_r1_mac_time.csv"), row.names = FALSE)

ratio <- tt_$sec_torch / pmax(tt_$sec_tmb, 1e-4)
cat(sprintf(
  "time fn+gr torch/tmb: median %.1f, range %.1f to %.1f; chunks used: %s\n",
  stats::median(ratio), min(ratio), max(ratio),
  paste(names(table(tt_$n_chunk)), table(tt_$n_chunk), sep = ":", collapse = " ")
))
agg <- aggregate(cbind(c1_12, c2_12, c1_8, c2_8) ~ id, out, max)
fail <- out[out$c1_12 > 1e-10 | out$c2_12 > 1e-6, ]
cat(sprintf(
  "cases %d, rows %d; inner 1e-12 (verdict): c1 > 1e-10 in %d cases, c2 > 1e-6 in %d cases\n",
  nrow(agg), nrow(out), sum(agg$c1_12 > 1e-10), sum(agg$c2_12 > 1e-6)
))
cat(sprintf(
  "inner 1e-12: max c1 %.2e (%s), max c2 %.2e (%s)\n",
  max(agg$c1_12), agg$id[which.max(agg$c1_12)],
  max(agg$c2_12), agg$id[which.max(agg$c2_12)]
))
cat(sprintf(
  "inner 1e-8 (record only): max c1 %.2e (%s), max c2 %.2e (%s); c1 > 1e-10 in %d, c2 > 1e-6 in %d\n",
  max(agg$c1_8), agg$id[which.max(agg$c1_8)],
  max(agg$c2_8), agg$id[which.max(agg$c2_8)],
  sum(agg$c1_8 > 1e-10), sum(agg$c2_8 > 1e-6)
))
g <- out[out$id == "g098", ]
cat(sprintf("g098 inner 1e-12: c1 %.2e, c2 %.2e\n", max(g$c1_12), max(g$c2_12)))

floor_warns <- grep("floating-point floor", warn_msgs, value = TRUE)
cat(sprintf("warnings total: %d, floating-point floor warnings: %d\n", length(warn_msgs), length(floor_warns)))
if (length(warn_msgs) > 0) {
  cat("WARNING DETAILS:\n")
  cat(paste(warn_msgs, collapse = "\n"), "\n")
}

ref_path <- file.path(root, "lab/jaba_torch/z1b_r1.csv")
if (file.exists(ref_path)) {
  ref <- utils::read.csv(ref_path, stringsAsFactors = FALSE)
  if (nrow(ref) == nrow(out) && identical(ref$id, out$id) && identical(ref$module, out$module) &&
      identical(ref$point, out$point) && identical(ref$elem, out$elem)) {
    cat(sprintf(
      "vs z1b_r1.csv: max |c1_12 diff| %.2e, max |c2_12 diff| %.2e\n",
      max(abs(out$c1_12 - ref$c1_12)), max(abs(out$c2_12 - ref$c2_12))
    ))
  } else {
    cat("vs z1b_r1.csv: row alignment mismatch\n")
  }
}

if (nrow(fail) > 0) {
  cat("FAIL rows (inner 1e-12):\n")
  print(fail[, c("id", "module", "point", "elem", "par", "g_tmb", "d12", "c1_12", "c2_12")], digits = 3)
}
cat("D1R1MACDONE\n")
