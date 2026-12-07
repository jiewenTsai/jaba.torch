# 任務 U4／P2：依凍結的協定（signature_M.md §3.2 情境 P2、§3.4 P-M3-9a–c）逐條判定。
# 寫在開跑之前，判定規則照協定原文，不看結果再改。用法（在 taskU/ 下）：Rscript p2_analyze.R
library(dplyr)
library(tidyr)
library(purrr)
options(width = 180)
out_dir <- Sys.getenv("P2_OUT", "p2_out")
fs <- list.files(out_dir, "\\.rds$", full.names = TRUE)
res <- map(fs, readRDS)
err <- keep(res, \(r) !is.null(r$error))
ok <- discard(res, \(r) !is.null(r$error))
cat("files", length(fs), " errors", length(err), "\n")
if (length(err)) print(table(map_chr(err, "cell")))
truth <- c(a = 1.5, d = -1)
design <- map_dfr(ok, \(r) tibble(cell = r$cell, rep = r$rep, n_op = r$design$n_op, n_pilot = r$design$n_pilot,
  routing = r$design$routing))
tab <- map_dfr(ok, "tab") |>
  left_join(distinct(design, cell, n_op, n_pilot, routing), by = "cell") |>
  mutate(truth = truth[par], err = est - truth, cover = lo <= truth & truth <= hi, width = hi - lo)
secs <- map_dfr(ok, \(r) as_tibble(as.list(r$secs)) |> mutate(cell = r$cell, rep = r$rep, part = r$part))
info <- map_dfr(ok, \(r) as_tibble(map(r$info, \(x) if (is.null(x)) NA else x)) |> mutate(cell = r$cell, rep = r$rep))

perf <- tab |>
  group_by(cell, n_op, n_pilot, routing, arm, par) |>
  summarise(R = n(), mean_bias = mean(err), median_bias = median(err), emp_sd = sd(est), mean_se = mean(se),
    cover = mean(cover), width = mean(width), s = mean(s_between), .groups = "drop") |>
  mutate(mcse_cover = sqrt(cover * (1 - cover) / R))

# ---- 實作合格（§3.2 MLC 第 8 步）：JN 主格 N_op 1000、N_pilot 1000、兩種路由，R = 1000 ----
cat("\n== MLC implementation gate (JN p. 26: a coverage 0.96-0.99, |median bias| <= 0.05) ==\n")
gate <- perf |> filter(startsWith(cell, "r"), arm == "MLC", n_pilot == 1000, par == "a")
print(gate |> select(cell, routing, R, median_bias, cover), digits = 3)
gate_ok <- all(gate$cover >= 0.96 & gate$cover <= 0.99 & abs(gate$median_bias) <= 0.05)
cat("gate:", if (gate_ok) "PASS" else "FAIL (MLC comparisons are not used until the implementation is checked)", "\n")
cat("all reproduction cells:\n")
print(perf |> filter(startsWith(cell, "r")) |> select(cell, n_pilot, routing, arm, par, R, median_bias, cover, width),
  digits = 3)

main <- perf |> filter(startsWith(cell, "c"))
cat("\n== main cells: performance ==\n")
print(main |> filter(arm %in% c("OEM", "MLC", "N0", "L2s_M100")) |>
  select(cell, n_op, n_pilot, routing, arm, par, R, median_bias, emp_sd, mean_se, cover, width, s), digits = 3, n = Inf)

# ---- P-M3-9a ----
cat("\n== P-M3-9a ==\n")
j <- main |> filter(arm == "L2s_M100")
o <- main |> filter(arm == "OEM")
m <- main |> filter(arm == "MLC")
k <- c("cell", "par")
b1 <- inner_join(j, o, by = k, suffix = c("_j", "_o")) |> mutate(diff = abs(median_bias_j - median_bias_o))
cat("prediction: |median bias jaba - OEM| <= 0.02 in every cell/par; max =", signif(max(b1$diff), 3),
  if (all(b1$diff <= 0.02)) "-> holds" else "-> fails", "\n")
b2 <- inner_join(j, m, by = k, suffix = c("_j", "_m")) |> filter(n_pilot_j == 50) |>
  mutate(larger = abs(median_bias_m) > abs(median_bias_j))
cat("prediction: MLC |median bias| > jaba at N_pilot 50:", sum(b2$larger), "of", nrow(b2), "cell/par\n")
cat("prediction: jaba coverage in [0.93, 0.97] in all 12 cells: range", paste(signif(range(j$cover), 3), collapse = "-"),
  if (all(j$cover >= 0.93 & j$cover <= 0.97)) "-> holds" else "-> fails", "\n")
cat("prediction: MLC coverage 0.96-0.99: range", paste(signif(range(m$cover), 3), collapse = "-"), "\n")
w <- inner_join(j, m, by = k, suffix = c("_j", "_m")) |> filter(n_pilot_j >= 250) |>
  mutate(narrower = 1 - width_j / width_m)
cat("prediction: jaba width >= 5% narrower than MLC at N_pilot >= 250: min narrowing", signif(min(w$narrower), 3), "\n")
print(w |> select(cell, par, width_j, width_m, narrower), digits = 3)
tm <- secs |> filter(part == "A") |>
  mutate(t_jaba = calib_jaba + l2s_m100, t_mlc = mirt + mlc) |>
  left_join(distinct(design, cell, n_pilot), by = "cell") |>
  group_by(cell, n_pilot) |> summarise(t_jaba = mean(t_jaba), t_mlc = mean(t_mlc), .groups = "drop") |>
  mutate(ratio = t_jaba / t_mlc)
cat("time per replication (jaba = jaba calibration + L2s M = 100; MLC = mirt + MLC):\n")
print(tm, digits = 3)
kill_9a <- c(cover = any(j$cover < 0.92), width = any(w$narrower < 0.05), time = any(tm$ratio > 20))
cat("P-M3-9a kill conditions:", paste(names(kill_9a), kill_9a, sep = "=", collapse = ", "),
  if (any(kill_9a)) "-> KILL: local calibration is not a win for the external collision" else "-> no kill", "\n")

# ---- P-M3-9b ----
cat("\n== P-M3-9b (between share s from L2s M = 100) ==\n")
sb <- j |> select(cell, n_op, n_pilot, routing, par, s) |> arrange(desc(s))
print(sb, digits = 3, n = Inf)
cat("prediction: all s < 0.1:", all(sb$s < 0.1), "; largest cell is N_op 250, N_pilot 1000:",
  with(sb[1, ], n_op == 250 && n_pilot == 1000), "and < 0.15:", sb$s[1] < 0.15, "\n")
cat("kill (any s >= 0.3 -> P2 becomes B's exam, see P-M3-9c):", any(sb$s >= 0.3), "\n")

# ---- P-M3-9c（B 未跑；只報 L2s 對參照） ----
cat("\n== P-M3-9c (B not run yet; L2s vs reference M = 2000, first 20 reps) ==\n")
ref <- tab |> filter(arm == "REF_M2000") |> select(cell, rep, par, est_ref = est, se_ref = se)
l2 <- tab |> filter(arm %in% c("L2s_M20", "L2s_M100", "N0")) |> inner_join(ref, by = c("cell", "rep", "par")) |>
  mutate(d_mean = abs(est - est_ref) / se_ref, r_sd = se / se_ref)
pc <- l2 |> group_by(cell, arm, par) |>
  summarise(R = n(), d_mean_med = median(d_mean), d_mean_max = max(d_mean), r_sd_med = median(r_sd),
    r_sd_dev_max = max(abs(r_sd - 1)), .groups = "drop") |>
  left_join(sb |> select(cell, par, s), by = c("cell", "par"))
print(pc, digits = 3, n = Inf)

# ---- 診斷 ----
cat("\n== diagnostics ==\n")
print(info |> summarise(across(c(mlc_capped, jaba_conv, mirt_conv), \(x) mean(as.numeric(x), na.rm = TRUE)),
  max_edge = max(max_edge, na.rm = TRUE), max_edge_ref = max(max_edge_ref, na.rm = TRUE),
  max_nu = max(max_nu_stage2, na.rm = TRUE), n_short = sum(n_short > 0, na.rm = TRUE)))
saveRDS(list(perf = perf, tm = tm, pc = pc, sb = sb, gate = gate, kill_9a = kill_9a), "p2_analysis.rds")
