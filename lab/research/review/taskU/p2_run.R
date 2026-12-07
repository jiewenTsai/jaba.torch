# 任務 U4／P2 正式模擬（協定 signature_M.md §3.2 情境 P2，凍結版）。B 臂等 torch，這裡不跑。
# 用法（在 taskU/ 下）：Rscript p2_run.R <worker 1|2> <n_workers>
#   每個工作（格 × 重複）存一個 rds 到 p2_out/，已存在就跳過，所以可以隨時中斷、續跑。
#   種子全部由格號與重複號決定，與跑的順序、工人數無關。
# 兩部分：
#   A. 12 格 × R = 200：OEM、MLC-RR 修正版（mirt 校準，同 JN）；N0、L2s（jaba 校準，第二段磁帶 + 格點）。
#      L2s 的 M = 20 是 M = 100 的前 20 個抽樣（巢狀）。參照臂 L2s M = 2000 只在每格前 20 個重複跑。
#   B. JN 主格重現（N_op 1000；N_pilot 50、1000；兩種路由）× R = 1000：只跑 MLC 與 OEM（mirt 校準）。
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden/jaba_a5f2cd6",
  quiet = TRUE))
suppressMessages({
  source("p2_lib.R")
  source("p2_fast.R")
})
args <- commandArgs(TRUE)
worker <- as.integer(args[1])
n_workers <- as.integer(args[2])
out_dir <- Sys.getenv("P2_OUT", "p2_out")
dir.create(out_dir, showWarnings = FALSE)

# ---- 設計 ----
cells <- expand.grid(n_pilot = c(50, 250, 1000), routing = c("mcar", "adaptive"), n_op = c(250, 1000),
  stringsAsFactors = FALSE)
cells$cell <- sprintf("c%02d", seq_len(nrow(cells)))
# 題庫：每個 (N_op, 路由) 一個（JN 頁 21），所有 N_pilot 與重複共用
bank_id <- function(n_op, routing) match(paste(n_op, routing), c("250 mcar", "250 adaptive", "1000 mcar", "1000 adaptive"))
repro <- expand.grid(n_pilot = c(50, 1000), routing = c("mcar", "adaptive"), n_op = 1000, stringsAsFactors = FALSE)
repro$cell <- sprintf("r%02d", seq_len(nrow(repro)))
r_main <- 200
r_ref <- 20
r_repro <- 1000
m_l2s <- 100
m_small <- 20
m_ref <- 2000

tasks <- rbind(
  data.frame(part = "A", cell = rep(cells$cell, each = r_main), rep = rep(seq_len(r_main), nrow(cells))),
  data.frame(part = "B", cell = rep(repro$cell, each = r_repro), rep = rep(seq_len(r_repro), nrow(repro)))
)
# 先跑有參照臂的重複（最貴），再依重複號交錯各格，讓中途停下時每格的進度接近
tasks$prio <- ifelse(tasks$part == "A" & tasks$rep <= r_ref, 0, 1)
tasks <- tasks[order(tasks$prio, tasks$rep, tasks$cell), ]
tasks <- tasks[seq_len(nrow(tasks)) %% n_workers == (worker - 1), ]
# 測試用：P2_ONLY = "A_c01_1,B_r01_1" 只跑指定的工作
only <- Sys.getenv("P2_ONLY", "")
if (nzchar(only)) {
  ids <- strsplit(only, ",")[[1]]
  all <- rbind(
    data.frame(part = "A", cell = rep(cells$cell, each = r_main), rep = rep(seq_len(r_main), nrow(cells)), prio = 0),
    data.frame(part = "B", cell = rep(repro$cell, each = r_repro), rep = rep(seq_len(r_repro), nrow(repro)), prio = 0))
  tasks <- all[paste(all$part, all$cell, all$rep, sep = "_") %in% ids, ]
}

seed_of <- function(cell, rep) {
  k <- as.integer(sub("^[cr]", "", cell)) + if (startsWith(cell, "r")) 100L else 0L
  k * 100000L + rep
}

tab_of <- function(x, arm) {
  x <- as.data.frame(x)
  if (is.null(x$par)) x$par <- rownames(x)
  data.frame(arm = arm, par = x$par, est = x$est, se = x$se, lo = x$lo, hi = x$hi,
    s_between = if (is.null(x$s_between)) NA_real_ else x$s_between)
}

run_task <- function(part, cell, rep) {
  cl <- if (part == "A") cells[cells$cell == cell, ] else repro[repro$cell == cell, ]
  bank <- p2_bank(25, seed = 1000 + bank_id(cl$n_op, cl$routing))
  seed <- seed_of(cell, rep)
  dat <- p2_data(bank, n_op = cl$n_op, n_pilot = cl$n_pilot, routing = cl$routing, seed = seed)
  t0 <- proc.time()[["elapsed"]]
  cm <- calibrate_mirt(dat$y_cal)
  sec_mirt <- proc.time()[["elapsed"]] - t0
  set.seed(seed + 1)
  oem <- arm_oem(dat, cm)
  mlc <- arm_mlc(dat, cm, n_imp = 100)
  tab <- rbind(tab_of(oem$tab, "OEM"), tab_of(mlc$tab, "MLC"))
  info <- list(mlc_capped = mlc$capped, mlc_rho = mlc$rho, mlc_lambda = mlc$lambda, n_short = dat$n_short,
    mirt_conv = cm$conv)
  secs <- c(mirt = sec_mirt, oem = oem$sec, mlc = mlc$sec)
  cal_keep <- NULL
  if (part == "A") {
    tc <- proc.time()[["elapsed"]]
    cj <- calibrate_jaba(dat$y_cal)
    secs["calib_jaba"] <- proc.time()[["elapsed"]] - tc
    obj <- stage2_tape(dat, prior_sd = 5)
    n0 <- stage2_grid_one(dat, obj, cj, cj$est)
    l100 <- arm_l2s_grid(dat, cj, obj, m_l2s, seed = seed + 2)
    l20 <- mix_grid(l100$per[seq_len(m_small)])
    tab <- rbind(tab, tab_of(mix_grid(list(n0)), "N0"), tab_of(l20, "L2s_M20"), tab_of(l100$tab, "L2s_M100"))
    secs["l2s_m100"] <- l100$sec
    info$jaba_conv <- cj$conv
    info$max_edge <- l100$max_edge
    info$max_nu_stage2 <- max(vapply(l100$per, \(r) r$nu %||% NA_real_, numeric(1)), na.rm = TRUE)
    if (rep <= r_ref) {
      ref <- arm_l2s_grid(dat, cj, obj, m_ref, seed = seed + 3)
      tab <- rbind(tab, tab_of(ref$tab, "REF_M2000"))
      secs["ref"] <- ref$sec
      info$max_edge_ref <- ref$max_edge
    }
    cal_keep <- list(est = cj$est, cov = cj$cov)
  }
  secs["total"] <- proc.time()[["elapsed"]] - t0
  tab$cell <- cell
  tab$rep <- rep
  list(part = part, cell = cell, rep = rep, seed = seed, design = cl, tab = tab, info = info, secs = secs,
    cal = cal_keep)
}

`%||%` <- function(a, b) if (is.null(a)) b else a
for (i in seq_len(nrow(tasks))) {
  tk <- tasks[i, ]
  f <- file.path(out_dir, sprintf("%s_%s_r%04d.rds", tk$part, tk$cell, tk$rep))
  if (file.exists(f)) next
  res <- tryCatch(run_task(tk$part, tk$cell, tk$rep), error = function(e) {
    list(part = tk$part, cell = tk$cell, rep = tk$rep, error = conditionMessage(e))
  })
  saveRDS(res, paste0(f, ".tmp"))
  file.rename(paste0(f, ".tmp"), f)
  cat(format(Sys.time(), "%H:%M:%S"), tk$part, tk$cell, tk$rep,
    if (!is.null(res$error)) paste("ERROR", res$error) else sprintf("%.1f s", res$secs[["total"]]), "\n")
}
cat("worker", worker, "done\n")
