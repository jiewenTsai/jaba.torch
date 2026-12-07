# TD26：freeze_5028497（有 newton_polish）對 registry（a5f2cd6）與 freeze_5028497_nopolish 的比較，
# 再對 jaba 自己在 5028497 重錄的 bench/golden/golden.csv（依 file、test、call 對應）。寫 t1_freeze_cmp.csv
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
g <- file.path(root, "checks/golden")
reg <- utils::read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
fp <- utils::read.csv(file.path(g, "freeze_5028497.csv"), stringsAsFactors = FALSE)
fn <- utils::read.csv(file.path(g, "freeze_5028497_nopolish.csv"), stringsAsFactors = FALSE)
jg <- utils::read.csv(file.path(g, "jaba_5028497/bench/golden/golden.csv"), stringsAsFactors = FALSE)
rel <- function(a, b) ifelse(is.na(a) & is.na(b), 0, abs(a - b) / pmax(1, abs(a)))
x <- merge(reg[, c("id", "file", "test", "call", "replay", "method", "n_par", "fn_start", "fn_moved")], fp, by = "id",
  suffixes = c("_ref", ""))
x$rel_ref <- pmax(rel(x$fn_start_ref, x$fn_start), rel(x$fn_moved_ref, x$fn_moved))
m <- match(x$id, fn$id)
x$rel_nopol <- pmax(rel(fn$fn_start[m], x$fn_start), rel(fn$fn_moved[m], x$fn_moved))
x$rel_nopol_ref <- pmax(rel(x$fn_start_ref, fn$fn_start[m]), rel(x$fn_moved_ref, fn$fn_moved[m]))
k <- match(paste(x$file, x$test, x$call), paste(jg$file, jg$test, jg$call))
x$rel_jaba <- pmax(rel(jg$fn_start[k], x$fn_start), rel(jg$fn_moved[k], x$fn_moved))
x$polish_effect <- !is.na(x$rel_nopol) & x$rel_nopol > 1e-10
utils::write.csv(x, file.path(root, "lab/jaba_torch/t1_freeze_cmp.csv"), row.names = FALSE)
cat("cases", nrow(x), " differ from a5f2cd6 (> 1e-10):", sum(x$rel_ref > 1e-10 | is.na(x$rel_ref)), "\n")
cat("changed by newton_polish (polish vs nopolish > 1e-10):", sum(x$polish_effect), "\n")
y <- x[x$polish_effect, ]
print(y[, c("id", "method", "rel_ref", "rel_nopol", "rel_nopol_ref", "rel_jaba", "conv", "n_polish", "n_moved", "nu_before", "nu_after")],
  digits = 3, row.names = FALSE)
cat("\nother cases differing from a5f2cd6 (not from the step):\n")
z <- x[!x$polish_effect & (x$rel_ref > 1e-10 | is.na(x$rel_ref)), ]
print(z[, c("id", "method", "rel_ref", "rel_nopol_ref", "rel_jaba", "test")], digits = 3, row.names = FALSE)
cat("\nfit cases with polish calls but no effect:", sum(!x$polish_effect & x$n_polish > 0), "\n")
cat("max rel to jaba golden.csv over matched cases:", format(max(x$rel_jaba, na.rm = TRUE), digits = 3),
  " unmatched:", sum(is.na(k)), "\n")
