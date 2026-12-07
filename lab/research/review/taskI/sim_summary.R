# P-H1-1 的彙總：偏誤、MCSE、經驗 SD
library(dplyr, warn.conflicts = FALSE)
library(tidyr)
truth <- c(b0 = 0, b1 = 0.5, s = 1, mx = 0, sx = 1, nu1 = 0, lambda1 = 0.8)
res <- c("F1", "A1", "A0", "B0", "B1", "B1F") |>
  lapply(\(cn) readRDS(sprintf("sim_%s.rds", cn))) |>
  bind_rows() |>
  pivot_longer(-c(cond, seed), names_to = "par", values_to = "est") |>
  filter(!is.na(est)) |>
  mutate(truth = truth[par]) |>
  group_by(cond, par) |>
  summarise(reps = n(), bias = mean(est - truth), mcse = sd(est) / sqrt(n()), emp_sd = sd(est), .groups = "drop") |>
  mutate(cond = factor(cond, c("F1", "A1", "A0", "B0", "B1", "B1F"))) |>
  arrange(cond, par)
print(as.data.frame(res), digits = 3)
saveRDS(res, "sim_summary.rds")
