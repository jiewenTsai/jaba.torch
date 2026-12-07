# TD26：T2a-1 的 E1 用 5028497 重新凍結的 ELGM 參考值重判（torch 不重跑，用已有的 t2a1_*.rds）
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
new <- readRDS(file.path(root, "checks/golden/elgm_5028497/tppcm400_louis.rds"))
old <- readRDS(file.path(root, "lab/research/review/prepG/elgm_ref/tppcm400_louis.rds"))
cat(sprintf("new ref (5028497): log_ml %.15f conv %d decrement %.3g max_grad %.3g elgm %.1f s peak %.2f GB\n", new$log_ml,
  new$convergence, new$checks$newton_decrement, new$checks$max_grad, new$sec_elgm, new$peak_gb))
cat("newton_polish at the outer mode:\n")
print(new$polish)
cat(sprintf("old ref (a5f2cd6): log_ml %.15f conv %d\n", old$log_ml, old$convergence))
num <- c("mean", "sd", "q025", "q500", "q975")
cmp <- function(a, nm) {
  d <- sapply(num, \(k) max(abs(a$summary[[k]] - new$summary[[k]])))
  cat(sprintf("%-24s log_ml %.3g  mean %.2g  sd %.2g  q025 %.2g  q500 %.2g  q975 %.2g  mode %.2g  max %.2g\n", nm,
    abs(a$log_ml - new$log_ml), d[1], d[2], d[3], d[4], d[5], max(abs(a$mode - new$mode)), max(c(abs(a$log_ml - new$log_ml), d))))
}
cmp(old, "a5f2cd6 ref (research)")
for (t in c("louis_c1", "torch_c1", "torch_c1b", "torch_c2", "torch_tol12")) {
  cmp(readRDS(file.path(root, sprintf("lab/jaba_torch/t2a1_%s.rds", t))), t)
}
