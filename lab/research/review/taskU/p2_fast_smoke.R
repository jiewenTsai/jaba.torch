# 任務 U4：P2 快版的煙霧測試與成本重估。同 p2_smoke.R 的兩格（JN 主格 J_op 25、N_op 1000；
# big = N_pilot 1000 adaptive，small = N_pilot 50 MCAR），題庫種子 101、資料種子 202，各 1 次重複。
# 核對：(1) 磁帶 ML 在 η̂ 對 OEM 與 jaba N0 ML；(2) 格點後驗在 η̂ 對 jaba N0 ELGM；
# (3) 同 3 個 η_op 抽樣，格點對 jaba 第二段 ELGM；(4) 格點 51 × 51（± 8 SD）對 121 × 121（± 11 SD）。
# 不是模擬：協定還沒凍結。用法（在 taskU/ 下）：Rscript p2_fast_smoke.R
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6",
  quiet = TRUE))
source("p2_lib.R")
source("p2_fast.R")
options(width = 160)
tm <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  v <- force(expr)
  list(v = v, sec = proc.time()[["elapsed"]] - t0)
}
old <- readRDS("p2_smoke.rds")
bank <- p2_bank(25, seed = 101)
cells <- list(big = list(n_pilot = 1000, routing = "adaptive"), small = list(n_pilot = 50, routing = "mcar"))
out <- imap(cells, \(cl, nm) {
  dat <- p2_data(bank, n_op = 1000, n_pilot = cl$n_pilot, routing = cl$routing, seed = 202)
  cj <- tm(calibrate_jaba(dat$y_cal))
  cal <- cj$v
  t_ml <- tm(stage2_tape(dat))
  t_po <- tm(stage2_tape(dat, prior_sd = 5))
  oem <- arm_oem(dat, cal)
  mlc <- arm_mlc(dat, cal, n_imp = 100)
  n0 <- arm_n0_fast(dat, cal, t_ml$v, t_po$v)
  cat("\n==", nm, "( N_pilot", cl$n_pilot, cl$routing, ") ==\n")
  cat("tape build (s): ML", round(t_ml$sec, 2), " posterior", round(t_po$sec, 2), "\n")
  cat("(1) N0 tape ML vs OEM vs jaba N0 ML:\n")
  print(rbind(tape = n0$ml[, "est"], oem = oem$tab[, "est"], jaba = old[[nm]]$n0_ml$mean), digits = 7)
  print(rbind(tape_se = n0$ml[, "se"], oem_se = oem$tab[, "se"], jaba_se = old[[nm]]$n0_ml$sd), digits = 7)
  cat("(2) N0 grid posterior vs jaba N0 ELGM:\n")
  print(n0$grid, digits = 6)
  print(old[[nm]]$n0_el, digits = 6)
  # (3) 同 3 個抽樣：格點對 jaba ELGM
  set.seed(303)
  z <- MASS::mvrnorm(3, cal$est, cal$cov)
  cmp3 <- map_dfr(1:3, \(s) {
    g <- stage2_grid_one(dat, t_po$v, cal, z[s, ])
    t0 <- proc.time()[["elapsed"]]
    jb <- stage2_one(dat, cal$to_ad(z[s, ]), "elgm")
    tj <- proc.time()[["elapsed"]] - t0
    tibble(draw = s, par = c("a", "d"), grid_mean = g$mean, jaba_mean = jb$mean, grid_sd = g$sd, jaba_sd = jb$sd,
      d_mean = grid_mean - jaba_mean, rel_sd = grid_sd / jaba_sd - 1, jaba_sec = tj)
  })
  cat("(3) grid vs jaba stage-2 ELGM at 3 draws:\n")
  print(cmp3, digits = 4)
  # (4) 格點解析度
  g41 <- stage2_grid_one(dat, t_po$v, cal, cal$est)
  g81 <- stage2_grid_one(dat, t_po$v, cal, cal$est, n_g = 121, half = 11)
  cat("(4) grid 51 x 51 (+-8 SD) vs 121 x 121 (+-11 SD) at eta-hat: mean diff", signif(max(abs(g41$mean - g81$mean)), 3), " sd diff",
    signif(max(abs(g41$sd - g81$sd)), 3), " edge mass (51)", signif(g41$edge_mass, 3), "\n")
  q41 <- mix_grid(list(g41))
  q81 <- mix_grid(list(g81))
  cat("    quantile diff lo", signif(max(abs(q41$lo - q81$lo)), 3), " hi", signif(max(abs(q41$hi - q81$hi)), 3), "\n")
  # 計時：L2s M = 20、100，參照 M = 2000
  l20 <- arm_l2s_grid(dat, cal, t_po$v, 20, seed = 1)
  l100 <- arm_l2s_grid(dat, cal, t_po$v, 100, seed = 2)
  ref <- arm_l2s_grid(dat, cal, t_po$v, 2000, seed = 3)
  cat("L2s grid M = 20:\n"); print(l20$tab, digits = 5)
  cat("L2s grid M = 100:\n"); print(l100$tab, digits = 5)
  cat("reference M = 2000 (max edge mass", signif(ref$max_edge, 3), "):\n"); print(ref$tab, digits = 5)
  secs <- c(calib_jaba = cj$sec, tapes = t_ml$sec + t_po$sec, oem = oem$sec, mlc_s100 = mlc$sec, n0_fast = n0$sec,
    l2s_m20 = l20$sec, l2s_m100 = l100$sec, ref_m2000 = ref$sec, per_draw = ref$sec / 2000,
    jaba_elgm_per_draw = mean(cmp3$jaba_sec))
  cat("seconds:\n"); print(round(secs, 3))
  list(secs = secs, n0 = n0, cmp3 = cmp3, l20 = l20$tab, l100 = l100$tab, ref = ref$tab, oem = oem$tab, mlc = mlc$tab,
    grid_res = c(mean = max(abs(g41$mean - g81$mean)), sd = max(abs(g41$sd - g81$sd))))
})
saveRDS(out, "p2_fast_smoke.rds")

# 推估：12 格 × 200 次，N_pilot 50／250／1000 用兩端線性內插（同 p2_smoke.R）
per_np <- function(key) {
  s_small <- out$small$secs[[key]]
  s_big <- out$big$secs[[key]]
  mean(vapply(c(50, 250, 1000), \(np) s_small + (s_big - s_small) * (np - 50) / 950, numeric(1)))
}
plan <- c(calibration = per_np("calib_jaba"), tapes = per_np("tapes"), oem = per_np("oem"), mlc_s100 = per_np("mlc_s100"),
  l2s_m20 = per_np("l2s_m20"), l2s_m100 = per_np("l2s_m100"), ref_m2000 = per_np("ref_m2000"))
n_rep <- 12 * 200
cat("\nper replication (s), averaged over N_pilot 50/250/1000:\n"); print(round(plan, 2))
cat("total 12 cells x 200 reps, one core (h): all arms incl. reference", round(sum(plan) * n_rep / 3600, 1),
  "; without reference", round(sum(plan[names(plan) != "ref_m2000"]) * n_rep / 3600, 1), "\n")
