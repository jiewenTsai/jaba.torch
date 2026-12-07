# 整理 ML 參考值：
#   Rscript ml_ref_summarize.R full                 # 由 full/*.rds 重建 full/summary.csv，印出不適用的分類與時間
#   Rscript ml_ref_summarize.R calib <calib_tag> <ref_tag>   # 校準：同一引擎、起點平移後和參考比
root <- Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch")
mdir <- file.path(root, "checks", "golden", "ml_ref")
reg <- utils::read.csv(file.path(root, "checks", "golden", "registry.csv"), stringsAsFactors = FALSE)
args_cmd <- commandArgs(trailingOnly = TRUE)
read_run <- function(tag) {
  fs <- list.files(file.path(mdir, tag), "^[gx][0-9]+[.]rds$", full.names = TRUE)
  stats::setNames(lapply(fs, readRDS), sub("[.]rds$", "", basename(fs)))
}

if (args_cmd[1] == "full") {
  rr <- read_run("full")
  sm <- do.call(rbind, lapply(rr, \(x) data.frame(id = x$id, ok = is.null(x$error), nll = x$nll %||% NA_real_,
    n_par = length(x$par), convergence = x$convergence %||% NA,
    n_se_nonfinite = if (is.null(x$se)) NA else sum(!is.finite(x$se)), engine = x$laplace_engine %||% NA_character_,
    sec_fit = x$sec_fit, sec_se = x$sec_se, peak_gb = x$peak_gb, na_class = x$na_class %||% NA_character_,
    error = substr(x$error %||% NA_character_, 1, 300))))
  sm <- merge(reg[c("id", "file", "test", "mplus", "lap_class", "replay")], sm, by = "id", all.y = TRUE)
  utils::write.csv(sm, file.path(mdir, "full", "summary.csv"), row.names = FALSE)
  cat(sprintf("cases %d of %d in registry; ok %d; not applicable %d\n", nrow(sm), nrow(reg), sum(sm$ok), sum(!sm$ok)))
  cat(sprintf("fit %.0f s, se %.0f s, total %.0f s; max peak %.2f GB\n", sum(sm$sec_fit), sum(sm$sec_se, na.rm = TRUE),
    sum(sm$sec_fit) + sum(sm$sec_se, na.rm = TRUE), max(sm$peak_gb)))
  print(table(sm$na_class, useNA = "ifany"))
  cat("convergence among ok:\n")
  print(table(sm$convergence[sm$ok], useNA = "ifany"))
  cat("ok cases with some non-finite SE:", sum(sm$ok & sm$n_se_nonfinite > 0, na.rm = TRUE), "\n")
  na <- sm[!sm$ok, c("id", "na_class", "error")]
  na$error <- substr(na$error, 1, 110)
  print(na, row.names = FALSE)
  print(utils::head(sm[order(-sm$sec_fit), c("id", "file", "sec_fit", "sec_se")], 8), row.names = FALSE)
} else if (args_cmd[1] == "calib") {
  cr <- read_run(args_cmd[2])
  rf <- read_run(args_cmd[3])
  ids <- intersect(names(cr), names(rf))
  out <- do.call(rbind, lapply(ids, \(i) {
    a <- rf[[i]]
    b <- cr[[i]]
    both <- is.null(a$error) && is.null(b$error) && length(a$par) == length(b$par)
    if (!both) {
      return(data.frame(id = i, both_ok = FALSE, same_conv = NA, d_nll = NA, d_par_se = NA, d_par_rel = NA,
        d_se_rel = NA, identical = NA, ref_err = a$na_class %||% NA, calib_err = b$na_class %||% NA))
    }
    se <- a$se
    fin <- is.finite(se) & is.finite(b$se) & se > 0
    data.frame(id = i, both_ok = TRUE, same_conv = identical(a$convergence, b$convergence),
      d_nll = abs(a$nll - b$nll),
      d_par_se = if (any(fin)) max(abs(a$par - b$par)[fin] / se[fin]) else NA_real_,
      d_par_rel = max(abs(a$par - b$par) / pmax(1, abs(a$par))),
      d_se_rel = if (any(fin)) max(abs(a$se[fin] - b$se[fin]) / a$se[fin]) else NA_real_,
      identical = identical(a$par, b$par), ref_err = NA, calib_err = NA)
  }))
  out <- merge(reg[c("id", "mplus", "lap_class")], out, by = "id")
  utils::write.csv(out, file.path(mdir, args_cmd[2], sprintf("compare_%s.csv", args_cmd[3])), row.names = FALSE)
  ok <- out[out$both_ok & !out$identical, ]
  cat(sprintf("compared %d; both ok %d; start shift had no effect (identical) %d; different conv code %d\n",
    nrow(out), sum(out$both_ok), sum(out$identical, na.rm = TRUE), sum(!out$same_conv, na.rm = TRUE)))
  q <- function(x) stats::quantile(x, c(0.5, 0.9, 0.95, 0.99, 1), na.rm = TRUE)
  print(rbind(d_nll = q(ok$d_nll), d_par_se = q(ok$d_par_se), d_par_rel = q(ok$d_par_rel), d_se_rel = q(ok$d_se_rel)))
  cat("exceed proposed thresholds (dnll > 1e-6, dpar > 1e-3 SE, dSE > 1e-3):",
    sum(ok$d_nll > 1e-6, na.rm = TRUE), sum(ok$d_par_se > 1e-3, na.rm = TRUE), sum(ok$d_se_rel > 1e-3, na.rm = TRUE), "\n")
  big <- ok[(ok$d_nll > 1e-6) | (ok$d_par_se > 1e-3) | (ok$d_se_rel > 1e-3), ]
  if (nrow(big) > 0) print(big[order(-big$d_par_se), c("id", "mplus", "lap_class", "same_conv", "d_nll", "d_par_se",
    "d_se_rel")], row.names = FALSE)
}
