# 任務 U2：P2 的煙霧測試。JN 主格（J_op 25，N_op 1000，(a, d) = (1.5, −1)）各一次重複，
# 取 N_pilot = 1000 adaptive（最貴）與 N_pilot = 50 MCAR（最便宜）；每臂計時，推估 12 格 × 200 次的總時間。
# 不是模擬：協定還沒凍結。用法（在 taskU/ 下）：Rscript p2_smoke.R
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6",
  quiet = TRUE))
source("p2_lib.R")
options(width = 150)
tm <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  v <- force(expr)
  list(v = v, sec = proc.time()[["elapsed"]] - t0)
}
bank <- p2_bank(25, seed = 101)
cells <- list(big = list(n_pilot = 1000, routing = "adaptive"), small = list(n_pilot = 50, routing = "mcar"))
m_l2s <- 5
out <- imap(cells, \(cl, nm) {
  dat <- p2_data(bank, n_op = 1000, n_pilot = cl$n_pilot, routing = cl$routing, seed = 202)
  cj <- tm(calibrate_jaba(dat$y_cal))
  cm <- tm(calibrate_mirt(dat$y_cal))
  ad <- cj$v$to_ad(cj$v$est)
  cat(nm, ": calibration jaba vs truth, max |a| diff", round(max(abs(ad$a - bank$a)), 3), "max |d| diff",
    round(max(abs(ad$d - bank$d)), 3), "; jaba vs mirt max diff",
    signif(max(abs(c(ad$a, ad$d) - cm$v$est)), 3), "\n")
  oem <- arm_oem(dat, cj$v)
  mlc <- arm_mlc(dat, cj$v, n_imp = 100)
  n0_ml <- arm_n0(dat, cj$v, "ml")
  n0_el <- arm_n0(dat, cj$v, "elgm")
  l2_ml <- arm_l2s(dat, cj$v, m_l2s, "ml")
  l2_el <- arm_l2s(dat, cj$v, m_l2s, "elgm")
  cat("\n==", nm, "( N_pilot", cl$n_pilot, cl$routing, ") ==\n")
  cat("OEM:\n"); print(round(oem$tab, 4))
  cat("MLC-RR corrected (capped =", mlc$capped, ", rho =", round(mlc$rho, 3), ", lambda =", round(mlc$lambda, 3), "):\n")
  print(round(mlc$tab, 4))
  cat("N0 jaba ML:\n"); print(n0_ml$tab)
  cat("N0 jaba ELGM:\n"); print(n0_el$tab)
  cat("L2s jaba ML, M =", m_l2s, ":\n"); print(l2_ml$tab)
  cat("L2s jaba ELGM, M =", m_l2s, ":\n"); print(l2_el$tab)
  secs <- c(calib_jaba = cj$sec, calib_mirt = cm$sec, oem = oem$sec, mlc_s100 = mlc$sec, n0_ml = n0_ml$sec,
    n0_elgm = n0_el$sec, l2s_ml_per_draw = l2_ml$sec / m_l2s, l2s_elgm_per_draw = l2_el$sec / m_l2s)
  cat("seconds:\n"); print(round(secs, 2))
  list(secs = secs, oem = oem$tab, mlc = mlc$tab, n0_ml = n0_ml$tab, n0_el = n0_el$tab, l2_ml = l2_ml$tab,
    l2_el = l2_el$tab, mlc_info = mlc[c("capped", "rho", "lambda", "uncorrected")])
})
saveRDS(out, "p2_smoke.rds")

# 推估：12 格 × 200 次。每格的 N_pilot 平均時間取兩個極端的平均（推論：時間大致隨 N_pilot 線性，
# 三個水準 50、250、1000 的平均約等於 (50 + 250 + 1000) / 3 = 433，介於兩端之間，用兩端的線性內插）
per_np <- function(key) {
  s_small <- out$small$secs[[key]]
  s_big <- out$big$secs[[key]]
  mean(vapply(c(50, 250, 1000), \(np) s_small + (s_big - s_small) * (np - 50) / 950, numeric(1)))
}
keys <- names(out$big$secs)
avg <- vapply(keys, per_np, numeric(1))
n_rep <- 12 * 200
plan <- c(
  calibration = avg[["calib_jaba"]],
  oem = avg[["oem"]],
  mlc_s100 = avg[["mlc_s100"]],
  l2s_elgm_m20 = 20 * avg[["l2s_elgm_per_draw"]],
  l2s_elgm_m100 = 100 * avg[["l2s_elgm_per_draw"]]
)
cat("\nper replication (s), averaged over N_pilot 50/250/1000:\n"); print(round(plan, 1))
cat("total for 12 cells x 200 reps, one core (hours):", round(sum(plan) * n_rep / 3600, 1), "\n")
cat("reference L2s M = 2000 (ELGM), per replication (h):", round(2000 * avg[["l2s_elgm_per_draw"]] / 3600, 2),
  "; all 2400 reps (core-days):", round(2000 * avg[["l2s_elgm_per_draw"]] * n_rep / 86400, 0), "\n")
cat("same with stage-2 ML instead of ELGM: M = 100 (h total):", round(100 * avg[["l2s_ml_per_draw"]] * n_rep / 3600, 1),
  "; M = 2000 (core-days):", round(2000 * avg[["l2s_ml_per_draw"]] * n_rep / 86400, 0), "\n")
