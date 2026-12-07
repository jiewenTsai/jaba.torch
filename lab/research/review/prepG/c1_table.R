# 任務 G：C1 案例清單（registry + E51 audit 的區塊結構 + ml_ref 全跑 + stability）
suppressPackageStartupMessages(library(tidyverse))
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
reg <- read_csv(file.path(root, "checks/golden/registry.csv"), show_col_types = FALSE)
aud <- read_csv(file.path(root, "lab/research/audit/audit.csv"), show_col_types = FALSE)
ml <- read_csv(file.path(root, "checks/golden/ml_ref/full/summary.csv"), show_col_types = FALSE)
st <- read_csv(file.path(root, "checks/golden/ml_ref/stability.csv"), show_col_types = FALSE)
key <- \(d) paste(d$file, d$test, d$call, sep = " | ")
au <- aud[match(key(reg), key(aud)), ]
tab <- reg |>
  mutate(n_lap = au$n_lap, n_comp = au$n_comp, max_block = au$max_block, block_sizes = au$block_sizes,
    lap_vars = au$laplace_vars) |>
  filter(lap_class == "C1") |>
  left_join(ml |> select(id, ok, nll, convergence, n_se_nonfinite, sec_fit, sec_se, peak_gb), by = "id") |>
  left_join(st |> select(id, stability, ml_tol), by = "id") |>
  select(id, file, test, mplus, psych, n_par, n_lap, n_comp, max_block, block_sizes, lap_vars, torch_scan, torch_dens,
    random, marginalize, bayes, is_cut, methods, ok, convergence, n_se_nonfinite, sec_fit, peak_gb, stability)
write_csv(tab, "c1_cases.csv")
cat("C1:", nrow(tab), "\n")
print(count(tab, mplus, sort = TRUE), n = 30)
print(count(tab, torch_scan))
print(count(tab, stability))
options(width = 250)
print(tab |> arrange(desc(n_lap)) |> select(id, mplus, n_par, n_lap, n_comp, max_block, torch_scan, sec_fit, peak_gb, stability, test) |>
  mutate(test = str_trunc(test, 60)), n = 140)
