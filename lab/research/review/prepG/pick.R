suppressPackageStartupMessages(library(tidyverse))
tab <- read_csv("c1_cases.csv", show_col_types = FALSE) |> left_join(read_csv("../../../../checks/golden/registry.csv", show_col_types = FALSE) |> select(id, sr), by = "id")
ids <- c("g032", "g165", "g008", "g334", "g385", "g349", "g350", "g351", "g319", "g014", "g373", "g223", "g339", "g340",
  "g389", "g359", "g374", "g317", "g015", "g190", "g189", "g040", "x003", "x005", "g224", "g043", "g352")
options(width = 250)
print(tab |> filter(id %in% ids) |> select(id, mplus, n_par, n_lap, n_comp, max_block, sr, random, marginalize, torch_scan, torch_dens, methods, sec_fit, peak_gb, stability) |>
  mutate(torch_dens = str_trunc(torch_dens, 40)), n = 40)
