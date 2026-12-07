# Final labels, classes and counts -> audit.csv, counts.txt
suppressMessages(library(tidyverse))
a <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
d <- readRDS(file.path(a, "all.rds"))
cd <- gsub("\\s+", " ", d$code)
item_like <- grepl("item\\[|\\[ind\\[|\\[i, ?j\\]|\\[p, ?j\\]|\\[n, ?j\\]|y\\[i, ?k\\]|\\[j\\] \\* \\(theta|lambda\\[|loading|\\[item|story\\[|judge", cd)
person_like <- grepl("person\\[|theta\\[p\\]|theta\\[i|eta\\[i|\\bz\\[|ability|speed|cls\\[|\\bth\\[|z1\\[|f\\[i", cd)
d$psych <- ifelse(item_like & person_like, "yes", "no")
# label of the unique representative, by review (row ids of the unique models)
set_rows <- function(d, rows, val) {
  hit <- d$dup_of %in% rows
  d$psych[hit] <- val
  d
}
d <- set_rows(d, c(8, 289, 450:457, 477, 479), "yes")
d <- set_rows(d, c(5), "no")
d <- set_rows(d, c(514:517), "borderline")
# theta (person-level latent of a psychometric model) in laplace()
theta_lap_rows <- c(17, 33, 68, 207, 243:248, 288, 295:299, 330, 344, 345, 354, 357, 358, 393, 475)
d$theta_in_laplace <- d$dup_of %in% theta_lap_rows & d$psych == "yes"
d$class_final <- d$class
d$note <- ""
fix <- function(d, rows, cls, note) {
  hit <- d$dup_of %in% rows
  d$class_final[hit] <- cls
  d$note[hit] <- note
  d
}
d <- fix(d, 10, "C3", "AR(1) chain of 150 in laplace(); tridiagonal, zero fill with natural order (banded); grows with series length")
d <- fix(d, 354, "C3", "persons (316) and items (24) both in laplace(); bipartite; AMD fill 8200 vs 7924; arrowhead with item border 24")
d <- fix(d, 345, "C3", "persons (316) and item intercept+slope (48) in laplace(); bipartite; AMD fill 16660 vs 15556; arrowhead with item border 48")
d <- fix(d, 455, "C1", "INFERRED: spHess of fixed-grid SR tape gave bad_alloc (14 GB cap); same layers as rows 454/456 (19 blocks of 10)")
d <- fix(d, 484, "C1", "INFERRED: spHess of fixed-grid SR tape gave bad_alloc (14 GB cap); same layers as rows 483/485 (164 singletons)")
d <- fix(d, 289, NA_character_, "not classified: cut(method = 'bayes') returns no model object; its stage models are rows 247/248/288")
d <- fix(d, 229, "C1", "nested school + students both in laplace(): block = 1 + students per school (4 here); arrowhead with 1 hub when clusters are larger")
d <- fix(d, 472, "C2", "items b, delta (48) in laplace(), theta by quadrature: one dense 48 block (VerbAgg real size)")
d <- fix(d, 525, "C2", "household effects (50) in laplace(), dyads by quadrature: one dense 50 block (social network, non-psychometric)")
out <- d |> transmute(row, unique_of = dup_of, n_dup, source, file, test, call, psych, theta_in_laplace, bayes,
  laplace_vars, sr_vars, marg_vars, n_lap, n_sr, path, n_comp, max_block,
  block_sizes = paste0(block_sizes, ifelse(is.na(block_sizes), "", " (size x count)")), nnz, density_max, nnz_tril,
  nnz_L_amd, nnz_L_nat, n_sep, class_auto = class, class_final, note, err)
write_csv(out, file.path(a, "audit.csv"))
u <- out |> filter(row == unique_of)
sink(file.path(a, "counts.txt"))
cat("all builds:", nrow(out), " unique models:", nrow(u), "\n\n")
cat("unique, all:\n")
print(table(u$class_final, useNA = "ifany"))
cat("\nunique by psych:\n")
print(table(u$psych, u$class_final, useNA = "ifany"))
cat("\nall builds by psych:\n")
print(table(out$psych, out$class_final, useNA = "ifany"))
cat("\nunique with a Laplace layer, by psych:\n")
print(table(u$psych[u$n_lap > 0 & !is.na(u$n_lap)], u$class_final[u$n_lap > 0 & !is.na(u$n_lap)]))
cat("\ntheta in laplace (unique, psych):", sum(u$theta_in_laplace), "\n")
print(table(u$class_final[u$theta_in_laplace]))
cat("\nunique by source x class:\n")
print(table(u$source, u$class_final, useNA = "ifany"))
p <- u |> filter(psych == "yes", !is.na(class_final))
pb <- u |> filter(psych %in% c("yes", "borderline"), !is.na(class_final))
cat(sprintf("\nC3 share, psych unique: %d / %d = %.1f%%\n", sum(p$class_final == "C3"), nrow(p), 100 * mean(p$class_final == "C3")))
cat(sprintf("C3 share, psych+borderline unique: %d / %d = %.1f%%\n", sum(pb$class_final == "C3"), nrow(pb), 100 * mean(pb$class_final == "C3")))
pl <- p |> filter(n_lap > 0)
cat(sprintf("C3 share among psych unique WITH a Laplace layer: %d / %d = %.1f%%\n", sum(pl$class_final == "C3"), nrow(pl), 100 * mean(pl$class_final == "C3")))
pa <- out |> filter(psych == "yes", !is.na(class_final))
cat(sprintf("C3 share, psych all builds: %d / %d = %.1f%%\n", sum(pa$class_final == "C3"), nrow(pa), 100 * mean(pa$class_final == "C3")))
sink()
