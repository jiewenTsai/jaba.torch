# freeze_fork.R 分批（part:k/n）的輸出合併成 <dir>/golden.csv、<dir>/polish.csv，並把 <dir> 寫進
# checks/golden/ref_fork_current.txt（run_golden.R 的 ref=fork 讀它）。用法：Rscript merge_fork.R <dir 名稱>
d <- commandArgs(trailingOnly = TRUE)[1]
g <- file.path(Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"), "checks/golden")
reg <- utils::read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
rd <- function(pat) {
  fs <- list.files(file.path(g, d), pattern = pat, full.names = TRUE)
  do.call(rbind, lapply(fs, \(f) if (file.size(f) > 3) utils::read.csv(f, stringsAsFactors = FALSE)))
}
gd <- rd("^golden_p[0-9]+of[0-9]+\\.csv$")
gd <- gd[match(reg$id, gd$id), ]
if (anyNA(gd$id)) stop("missing ids: ", paste(reg$id[is.na(gd$id)], collapse = ", "))
pc <- rd("^polish_p[0-9]+of[0-9]+\\.csv$")
pc <- pc[order(match(pc$id, reg$id), pc$k), ]
utils::write.csv(gd, file.path(g, d, "golden.csv"), row.names = FALSE)
utils::write.csv(pc, file.path(g, d, "polish.csv"), row.names = FALSE)
writeLines(d, file.path(g, "ref_fork_current.txt"))
cat("cases", nrow(gd), " polish calls", nrow(pc), "\n")
print(table(kind = gd$kind, gate = gd$gate, useNA = "ifany"))
