# First-pass psychometric label from the code (person/item indexing, factor/class patterns); printed for review
suppressMessages(library(tidyverse))
a <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/audit"
d <- readRDS(file.path(a, "all.rds"))
u <- d |> filter(row == dup_of)
cd <- gsub("\\s+", " ", u$code)
item_like <- grepl("item\\[|\\[ind\\[|\\[i, ?j\\]|\\[p, ?j\\]|\\[n, ?j\\]|y\\[i, ?k\\]|\\[j\\] \\* \\(theta|lambda\\[|loading|\\[item|story\\[|judge", cd)
person_like <- grepl("person\\[|theta\\[p\\]|theta\\[i|eta\\[i|\\bz\\[|ability|speed|cls\\[|\\bth\\[|z1\\[|f\\[i", cd)
u$psych_auto <- item_like & person_like
out <- u |> transmute(row, src = substr(file, 1, 26), test = substr(test, 1, 60), class, lap = laplace_vars, sr = sr_vars,
  marg = marg_vars, psych_auto, code = substr(gsub("\\s+", " ", code), 1, 260))
sink(file.path(a, "label_review.txt"))
for (i in seq_len(nrow(out))) {
  r <- out[i, ]
  cat(sprintf("%d|%s|%s|%s|L{%s}S{%s}M{%s}|P=%s\n   %s\n", r$row, r$src, r$test, r$class, r$lap, r$sr, r$marg,
    r$psych_auto, r$code))
}
sink()
cat(sum(u$psych_auto, na.rm = TRUE), "auto psych of", nrow(u), "\n")
