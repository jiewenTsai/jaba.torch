suppressMessages(library(tidyverse))
a <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
d <- readRDS(file.path(a, "all.rds"))
u <- d |> filter(row == dup_of)
sink(file.path(a, "dump_unique.txt"))
for (i in seq_len(nrow(u))) {
  r <- u[i, ]
  cat(sprintf("### row %d [%s] %s | %s | call %d | dup %d\n", r$row, r$source, r$file, r$test, r$call, r$n_dup))
  cat(sprintf("  class %s  lap {%s} sr {%s} marg {%s} adapt %s bayes %s n_lap %s n_sr %s path %s\n", r$class,
    r$laplace_vars, r$sr_vars, r$marg_vars, r$sr_adaptive, r$bayes, r$n_lap, r$n_sr, r$path))
  if (!is.na(r$n_lap) && r$n_lap > 0) {
    cat(sprintf("  blocks %s  nnz %s dens_max %.3f  tril %s L_amd %s L_nat %s n_sep %s elems %s\n", r$block_sizes, r$nnz,
      r$density_max, r$nnz_tril, r$nnz_L_amd, r$nnz_L_nat, r$n_sep, r$lap_elem))
  }
  if (!is.na(r$err)) cat("  ERR ", r$err, "\n")
  code <- gsub("\\s+", " ", r$code)
  cat("  code: ", substr(code, 1, 700), "\n")
}
sink()
