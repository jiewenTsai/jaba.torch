# Collect golden + books probes into one table (all.csv) and a deduplicated table (unique.csv) with code texts
suppressMessages(library(tidyverse))
a <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
read_probe <- function(f, source) {
  x <- readRDS(f)
  rows <- map(x$rows, \(r) {
    r <- map(r, \(v) if (length(v) == 0) NA else v)
    as_tibble(r)
  })
  d <- bind_rows(rows)
  if (nrow(d) == 0) return(NULL)
  d$key <- paste(d$file, d$test, d$call, sep = " | ")
  d$code <- unname(unlist(map(d$key, \(k) x$codes[[k]] %||% NA_character_)))
  d$source <- source
  d
}
g <- read_probe(file.path(a, "golden_probe.rds"), "tests")
bf <- list.files(file.path(a, "books_probe"), full.names = TRUE)
b <- bind_rows(map(bf, read_probe, source = "books"))
d <- bind_rows(g, b) |> mutate(row = row_number())
d <- d |> mutate(sig = paste(code, laplace_vars, sr_vars, marg_vars, n_lap, bayes, sep = "##"))
d <- d |> group_by(sig) |> mutate(dup_of = first(row), n_dup = n()) |> ungroup()
saveRDS(d, file.path(a, "all.rds"))
cat("rows:", nrow(d), " unique:", sum(d$row == d$dup_of), " errors:", sum(!is.na(d$err)), "\n")
print(table(d$class, useNA = "ifany"))
print(table(d$class[d$row == d$dup_of], useNA = "ifany"))
