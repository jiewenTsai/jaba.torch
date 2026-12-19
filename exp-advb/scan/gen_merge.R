# 合併 gen_part_*.csv 成 gen_coverage.csv，rows_in_use 從各行程的 stderr（gen_part_*.log）讀
parts <- sort(list.files(".", "^gen_part_[0-9]+\\.csv$"))
res <- do.call(rbind, lapply(parts, read.csv, stringsAsFactors = FALSE))
rows_of <- list()
for (f in sub("csv$", "log", parts)) {
  ln <- readLines(f, warn = FALSE)
  id <- NA
  for (x in ln) {
    if (startsWith(x, "CASE ")) id <- trimws(sub("CASE ", "", x)) else if (grepl("unit marginal rows:", x) && !is.na(id)) rows_of[[id]] <- c(rows_of[[id]], sub(".*unit marginal rows: ", "", x))
  }
}
res$rows_in_use <- vapply(res$id, \(id) {
  m <- rows_of[[id]]
  if (is.null(m)) return(NA_character_)
  if (any(grepl("^in use", m)) && any(grepl("^accurate", m)) && all(grepl("^(in use|accurate)", m))) return("yes")
  paste("no:", substr(gsub("[,\"]", " ", paste(unique(m[!grepl("^(in use|accurate)", m)]), collapse = "; ")), 1, 120))
}, character(1))
# 有 ψ 層的案例另外用逐元素的 Hessian 比一次（gen_exact.csv）：逐列算法把節點固定，是近似，和產生器無關
ex <- if (file.exists("gen_exact.csv")) read.csv("gen_exact.csv", stringsAsFactors = FALSE) else data.frame(id = character())
res$rel_exact_1 <- ex$rel_diff_1[match(res$id, ex$id)]
res$rel_exact_2 <- ex$rel_diff_2[match(res$id, ex$id)]
res <- res[order(res$id), c("id", "supported", "why_not", "rel_diff_1", "rel_diff_2", "rows_in_use", "rel_exact_1", "rel_exact_2", "grad_diff", "n_psi", "sec")]
write.csv(res, "gen_coverage.csv", row.names = FALSE)
all_rows <- read.csv("rows_all.csv", stringsAsFactors = FALSE)
res$kind <- all_rows$kind[match(res$id, all_rows$id)]
sup <- res[which(res$supported), ]
bad <- sup[!(sup$rel_diff_1 < 1e-6 & sup$rel_diff_2 < 1e-6) | is.na(sup$rel_diff_1) | is.na(sup$rel_diff_2), ]
cat(sprintf("cases %d of %d | supported and equal %d | supported but different (wrong) %d | refused %d | error %d\n", nrow(res), sum(all_rows$kind %in% c("quad", "quad+laplace", "quad+enum")),
  nrow(sup) - nrow(bad), nrow(bad), sum(!res$supported, na.rm = TRUE), sum(is.na(res$supported))))
cat(sprintf("max rel diff among the equal ones: %.2e (point 1) %.2e (point 2) | max gradient diff %.2e\n", max(setdiff(sup$rel_diff_1, bad$rel_diff_1)), max(setdiff(sup$rel_diff_2, bad$rel_diff_2)),
  max(sup$grad_diff[!sup$id %in% bad$id], na.rm = TRUE)))
if (nrow(bad)) print(bad[, c("id", "kind", "rel_diff_1", "rel_diff_2", "rel_exact_1", "rel_exact_2")], row.names = FALSE)
pe <- sup[!is.na(sup$rel_exact_1), ]
cat(sprintf("psi layer, Hessian element by element (rows = FALSE): %d cases, max rel diff %.2e (point 1) %.2e (point 2)\n", nrow(pe), max(pe$rel_exact_1), max(pe$rel_exact_2)))
cat(sprintf("psi layer, row by row (rows = TRUE): max rel diff %.2e (point 1) %.2e (point 2)\n", max(sup$rel_diff_1[sup$kind == "quad+laplace"]), max(sup$rel_diff_2[sup$kind == "quad+laplace"])))
cat("by kind (supported):\n")
print(table(kind = res$kind, supported = ifelse(is.na(res$supported), "error", res$supported)))
cat("rows (cases with a psi layer that are supported):\n")
print(table(sup$rows_in_use[sup$kind == "quad+laplace"], useNA = "ifany"))
cat("reasons for refusing:\n")
why <- gsub("`[^`]*`", "`x`", res$why_not[which(!res$supported)])
print(sort(table(why), decreasing = TRUE))
if (any(is.na(res$supported))) {
  cat("errors:\n")
  print(res[is.na(res$supported), c("id", "why_not")], row.names = FALSE)
}
