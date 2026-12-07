suppressMessages(library(tidyverse))
a <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
d <- readRDS(file.path(a, "all.rds"))
u <- d |> filter(row == dup_of)
line <- function(r) sprintf("%d|%s|%s|%s|%s|L{%s}|S{%s}|M{%s}|n%s|%s|d%.2f|sep%s", r$row, substr(r$file, 1, 26),
  substr(r$test, 1, 70), r$class, if (isTRUE(r$bayes)) "B" else "", r$laplace_vars, r$sr_vars, r$marg_vars, r$n_lap,
  r$block_sizes, r$density_max, r$n_sep)
lap <- u |> filter(is.na(class) | class != "C0")
writeLines(map_chr(seq_len(nrow(lap)), \(i) line(lap[i, ])), file.path(a, "brief_lap.txt"))
c0 <- u |> filter(class == "C0")
writeLines(map_chr(seq_len(nrow(c0)), \(i) sprintf("%d|%s|%s|S{%s}|M{%s}", c0$row[i], substr(c0$file[i], 1, 26),
  substr(c0$test[i], 1, 80), c0$sr_vars[i], c0$marg_vars[i])), file.path(a, "brief_c0.txt"))
