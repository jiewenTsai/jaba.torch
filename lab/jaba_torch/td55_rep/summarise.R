# 彙整 rep.R 的結果：偏誤、經驗 SD、平均 SE、95% 涵蓋率
a <- commandArgs(TRUE); dir <- a[1]; case <- a[2]
fs <- list.files(dir, sprintf("^%s_N\\d+_r\\d+\\.rds$", case), full.names = TRUE)
rs <- lapply(fs, readRDS); ok <- vapply(rs, \(r) is.null(r$error) && identical(r$conv, 0L) || identical(r$conv, 0), logical(1))
cat(sprintf("%s: %d reps, %d converged, %d errors; median time %.1f s\n", case, length(rs), sum(ok),
  sum(vapply(rs, \(r) !is.null(r$error), logical(1))), median(vapply(rs, \(r) r$time, numeric(1)))))
rs <- rs[ok]
tab <- function(nm, truth_fn) {
  est <- vapply(rs, \(r) unname(r$par[nm]), numeric(1)); se <- vapply(rs, \(r) unname(r$se[match(nm, names(r$par))]), numeric(1))
  tru <- vapply(rs, truth_fn, numeric(1))
  data.frame(param = nm, truth = mean(tru), mean_est = mean(est), bias = mean(est - tru), mcse_bias = sd(est - tru) / sqrt(length(est)),
             emp_sd = sd(est), mean_se = mean(se, na.rm = TRUE), cover95 = mean(abs(est - tru) <= 1.96 * se, na.rm = TRUE))
}
if (case == "mnlfa") {
  out <- rbind(tab("gm", \(r) 0.5), tab("gv", \(r) 0.4), tab("dif_b", \(r) 0.6), tab("dif_a", \(r) 0.3))
} else {
  # 無約束尺度：sd 類為 log；gam 的「真值」用 0.5 加上 τ 實現值對時間的斜率（τ 會被 gam 吸收）
  out <- rbind(tab("gam", \(r) 0.5 + r$real[["tau_slope"]]), tab("sd_t", \(r) log(0.4)))
  nm <- names(rs[[1]]$par); i_eta <- which(nm == "sd_eta"); i_S <- which(nm == "S_cpc")
  for (k in seq_along(i_eta)) { rs2 <- rs; for (j in seq_along(rs2)) names(rs2[[j]]$par)[i_eta[k]] <- paste0("sd_eta", k)
    rs_bak <- rs; rs <- rs2; out <- rbind(out, tab(paste0("sd_eta", k), \(r) log(c(1, 0.5)[k]))); rs <- rs_bak }
  if (length(i_S)) out <- rbind(out, tab("S_cpc", \(r) qlogis((1 + 0.3) / 2)))
}
print(format(out, digits = 3), row.names = FALSE)
