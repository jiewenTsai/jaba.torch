# 任務 U3：抽查 5028497 重新凍結的參考值。(1) 眾數閘門（conv = 0 且 decrement ≤ 1e-5）；(2) 獨立重算 E1 重判的差
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
g <- file.path(root, "checks/golden")
fp <- read.csv(file.path(g, "freeze_5028497.csv"), stringsAsFactors = FALSE)
reg <- read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
cat("freeze_5028497 rows", nrow(fp), "; columns:", paste(names(fp), collapse = " "), "\n")
fit_rows <- !is.na(fp$conv)
cat("rows with a fit (conv not NA):", sum(fit_rows), "\n")
cat("conv table:\n"); print(table(conv = fp$conv, useNA = "ifany"))
cat("polish called (n_polish > 0):", sum(fp$n_polish > 0, na.rm = TRUE), "; moved (n_moved > 0):", sum(fp$n_moved > 0, na.rm = TRUE), "\n")
nu <- fp$nu_after
cat("nu_after summary over rows with polish:\n"); print(summary(nu[!is.na(nu)]))
gate <- fit_rows & fp$conv == 0 & (is.na(nu) | nu <= 1e-5)
fail <- fp[fit_rows & !gate, c("id", "conv", "n_polish", "nu_before", "nu_after", "n_moved")]
cat("gate fails:", nrow(fail), "\n"); print(fail, row.names = FALSE)
cat("rows where the gate cannot be judged (polish not called, so no decrement recorded):",
  sum(fit_rows & is.na(nu)), "\n")
m <- match(fp$id, reg$id)
cat("those by method:\n"); print(table(reg$method[m][fit_rows & is.na(nu)], useNA = "ifany"))

# (2) E1 重判：獨立重算
new <- readRDS(file.path(g, "elgm_5028497/tppcm400_louis.rds"))
cat("\nnew ref: conv", new$convergence, " decrement", new$checks$newton_decrement, " max_grad", new$checks$max_grad, "\n")
num <- c("mean", "sd", "q025", "q500", "q975")
one <- function(a) {
  stopifnot(identical(a$summary$par %||% rownames(a$summary), new$summary$par %||% rownames(new$summary)))
  c(log_ml = abs(a$log_ml - new$log_ml), sapply(num, \(k) max(abs(a$summary[[k]] - new$summary[[k]]))),
    mode = max(abs(a$mode - new$mode)))
}
`%||%` <- function(a, b) if (is.null(a)) b else a
src <- c(a5f2cd6 = file.path(root, "lab/research/review/prepG/elgm_ref/tppcm400_louis.rds"),
  setNames(file.path(root, sprintf("lab/jaba_torch/t2a1_%s.rds", c("louis_c1", "torch_c1", "torch_c1b", "torch_c2", "torch_tol12"))),
    c("louis_c1", "torch_c1", "torch_c1b", "torch_c2", "torch_tol12")))
tab <- t(sapply(src, \(f) one(readRDS(f))))
print(signif(tab, 2))
hp <- file.path(root, "lab/research/review/taskU/u3/tppcm400_louis_hpol.rds")
if (file.exists(hp)) {
  h <- readRDS(hp)
  cat("\nHessian recomputed after polish (research patch): log_ml", sprintf("%.15f", h$log_ml), "\n")
  vs <- function(a, b) c(log_ml = abs(a$log_ml - b$log_ml), sapply(num, \(k) max(abs(a$summary[[k]] - b$summary[[k]]))),
    mode = max(abs(a$mode - b$mode)))
  tab2 <- rbind(hpol_vs_new = vs(h, new), t(sapply(src, \(f) vs(readRDS(f), h))))
  print(signif(tab2, 2))
}
