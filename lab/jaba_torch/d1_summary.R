# D1 R1–R5、R7 的彙總（d1_check.R 的輸出 d1_out/*.rds）。eng_D1 §3、§3.1、§3.3。
# 用法：Rscript d1_summary.R（cwd = lab/jaba_torch）
d1 <- utils::read.csv("d1_cases.csv", stringsAsFactors = FALSE)
d1 <- d1[d1$scope == "D1", ]
reg <- utils::read.csv("../../checks/golden/registry.csv", stringsAsFactors = FALSE)
unident <- c("g237", "g288", "g292", "g303")
rows <- lapply(d1$id, \(id) {
  r <- readRDS(file.path("d1_out", paste0(id, ".rds")))
  r1 <- unlist(lapply(r$r1, \(x) if (is.list(x)) x$tab[, "fn_rel"] else NA))
  g1 <- unlist(lapply(r$r1, \(x) if (is.list(x)) x$tab[, "gr_abs"] else NA))
  same <- unlist(lapply(r$r2_same, \(x) if (is.matrix(x)) x[, "fn_rel"] else NA))
  se_rel <- function(a, b) {
    if (is.null(a) || is.null(b)) return(NA_real_)
    ok <- is.finite(a) & is.finite(b)
    if (!any(ok)) return(NA_real_)
    max(abs(a[ok] / b[ok] - 1))
  }
  it <- rbind(r$itrace, r$itrace_m1)
  data.frame(id = id, is_cut = r$is_cut, dens = reg$torch_dens[reg$id == id],
    err_torch = !is.null(r$err_torch), err_tmb = !is.null(r$err_tmb),
    r1_fn = if (length(r1)) max(r1) else NA, r1_gr = if (length(g1)) max(g1) else NA,
    gate_tmb = r$gate_tmb$gate %||% NA, gate_torch = r$gate_torch$gate %||% NA,
    same_fn = if (length(same)) max(same) else NA,
    nll_rel = if (!is.null(r$nll_torch) && !is.null(r$nll_tmb)) abs(r$nll_torch - r$nll_tmb) / max(1, abs(r$nll_tmb)) else NA,
    par_abs = if (!is.null(r$par_torch) && !is.null(r$par_tmb)) max(abs(r$par_torch - r$par_tmb)) else NA,
    se_rel = se_rel(r$se_torch, r$se_tmb), se_rel8 = se_rel(r$se_torch_tol8, r$se_tmb),
    se_na = if (!is.null(r$se_tmb)) sum(!is.finite(r$se_tmb)) else NA,
    steps_mean = if (!is.null(it)) mean(it[, "steps"]) else NA, steps_max = if (!is.null(it)) max(it[, "steps"]) else NA,
    floor_any = if (!is.null(it)) sum(it[, "n_floor"]) else NA,
    floor_final = if (!is.null(r$final_solve)) r$final_solve[1, "n_floor"] else NA,
    sec_tmb = r$sec_tmb, sec_torch = r$sec_torch, unident = id %in% unident)
})
x <- do.call(rbind, rows)
utils::write.csv(x, "d1_summary.csv", row.names = FALSE)
both <- x[!x$err_torch & x$gate_tmb %in% TRUE & x$gate_torch %in% TRUE, ]
cat(sprintf("cases %d; torch errors %d (%s)\n", nrow(x), sum(x$err_torch), paste(x$id[x$err_torch], collapse = " ")))
cat(sprintf("R1: max fn rel %.3g (id %s), max gr abs %.3g (id %s); fn > 1e-12: %d, gr > 1e-8: %d\n",
  max(x$r1_fn, na.rm = TRUE), x$id[which.max(x$r1_fn)], max(x$r1_gr, na.rm = TRUE), x$id[which.max(x$r1_gr)],
  sum(x$r1_fn > 1e-12, na.rm = TRUE), sum(x$r1_gr > 1e-8, na.rm = TRUE)))
cat(sprintf("R2 gate: tmb pass %d; torch pass %d; tmb pass & torch fail: %s; tmb fail: %s (torch on those: %s)\n",
  sum(x$gate_tmb %in% TRUE & !x$err_torch), sum(x$gate_torch %in% TRUE),
  paste(x$id[x$gate_tmb %in% TRUE & !x$err_torch & !(x$gate_torch %in% TRUE)], collapse = " "),
  paste(x$id[!(x$gate_tmb %in% TRUE)], collapse = " "),
  paste(x$gate_torch[!(x$gate_tmb %in% TRUE)], collapse = " ")))
cat(sprintf("R2 same mode (both pass, n = %d): max fn rel %.3g; nll rel max %.3g; par abs max %.3g (excluding unidentified)\n",
  nrow(both), max(both$same_fn, na.rm = TRUE), max(both$nll_rel, na.rm = TRUE), max(both$par_abs[!both$unident], na.rm = TRUE)))
cat(sprintf("     par abs in [1e-6, 1e-5]: %d; > 1e-5: %d\n", sum(both$par_abs >= 1e-6 & both$par_abs <= 1e-5),
  sum(both$par_abs > 1e-5)))
cat(sprintf("     unidentified on torch: same fn %s; gate torch %s; par abs %s\n",
  paste(signif(x$same_fn[x$unident], 2), collapse = " "), paste(x$gate_torch[x$unident], collapse = " "),
  paste(signif(x$par_abs[x$unident], 2), collapse = " ")))
cat(sprintf("R3 SE (both pass, finite SE): max rel %.3g (id %s); at inner 1e-8: max %.3g; SE NA on both sides in %d cases\n",
  max(both$se_rel[!both$unident], na.rm = TRUE), both$id[!both$unident][which.max(both$se_rel[!both$unident])],
  max(both$se_rel8[!both$unident], na.rm = TRUE), sum(both$se_na > 0, na.rm = TRUE)))
cat(sprintf("R5 inner: steps mean max %.3g, steps max %s; solves with floor stops: %d cases; final solve with floor stop: %d\n",
  max(x$steps_mean, na.rm = TRUE), max(x$steps_max, na.rm = TRUE), sum(x$floor_any > 0, na.rm = TRUE),
  sum(x$floor_final > 0, na.rm = TRUE)))
cat(sprintf("R7 time: torch/tmb median %.1f, max extra %.1f s (id %s); extra > 60 s: %s\n",
  stats::median(x$sec_torch / pmax(x$sec_tmb, 0.01), na.rm = TRUE), max(x$sec_torch - x$sec_tmb, na.rm = TRUE),
  x$id[which.max(x$sec_torch - x$sec_tmb)], paste(x$id[x$sec_torch - x$sec_tmb > 60], collapse = " ")))
print(x[order(-x$r1_gr), c("id", "r1_fn", "r1_gr", "same_fn", "par_abs", "se_rel", "sec_tmb", "sec_torch")][1:8, ], digits = 3)
# R3 依模式類別（§3.1）：常態 = 密度只有 .d_dnorm（與 .d_dunif 先驗）；其他是非常態
both$cls <- ifelse(grepl("bern|bin|ord|pois", both$dens), "non-normal", "normal")
for (k in c("normal", "non-normal")) {
  b <- both[both$cls == k & !both$unident, ]
  cat(sprintf("R3 %s: n %d, SE rel max %.3g (inner 1e-12), %.3g (inner 1e-8)\n", k, nrow(b), max(b$se_rel, na.rm = TRUE),
    max(b$se_rel8, na.rm = TRUE)))
}
