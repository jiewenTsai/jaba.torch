suppressPackageStartupMessages(library(tidyverse))
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
reg <- read_csv(file.path(root, "checks/golden/registry.csv"), show_col_types = FALSE)
st <- read_csv(file.path(root, "checks/golden/ml_ref/stability.csv"), show_col_types = FALSE)
options(width = 250)
cat("method 分布：\n"); print(count(reg, method))
el <- reg |> filter(method %in% c("elgm", "aghq", "bayes") | str_detect(test, "elgm|ELGM|aghq")) |>
  left_join(st |> select(id, stability), by = "id") |>
  select(id, method, mplus, lap_class, n_par, sr, random, torch_scan, sec_call, stability, test) |> mutate(test = str_trunc(test, 70))
cat("\nELGM 類：", nrow(el), "\n"); print(el, n = 80)
cu <- reg |> filter(is_cut %in% TRUE) |> left_join(st |> select(id, stability), by = "id")
cat("\ncut 類：", nrow(cu), "\n")
print(cu |> count(test, lap_class, method) |> mutate(test = str_trunc(test, 90)), n = 60)
