# 任務 Z1b-fix F2（Mac mini）：循序呼叫 /usr/bin/time -l 量測 8 組模式的兩組記憶體口徑，
# 另針對 pcm K=5 N=10000 跑 stage0..stage4 與 pure_dpcm 診斷，
# 並計算 Linux 既有實測 10 組在新公式下的比值。
root <- Sys.getenv("JABA_SRC", getwd())
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", JABA_SRC = root)

run_timed <- function(script, args) {
  out <- system2(
    "/usr/bin/time",
    c("-l", "Rscript", script, args),
    stdout = TRUE,
    stderr = TRUE
  )
  rss_line <- grep("maximum resident set size", out, value = TRUE)
  max_rss <- as.numeric(trimws(sub("maximum resident set size.*$", "", rss_line[1])))
  fp_line <- grep("peak memory footprint", out, value = TRUE)
  peak_fp <- if (length(fp_line) > 0) as.numeric(trimws(sub("peak memory footprint.*$", "", fp_line[1]))) else NA_real_
  mode_line <- grep("^MODE=", out, value = TRUE)
  if (length(mode_line) == 0) {
    stop("Failed to parse output:\n", paste(out, collapse = "\n"))
  }
  kv <- strsplit(trimws(mode_line[1]), "\\s+")[[1]]
  vals <- setNames(sub("^[^=]+=", "", kv), sub("=.*$", "", kv))
  list(max_rss = max_rss, peak_fp = peak_fp, vals = vals, raw = out)
}

cases <- list(
  list(label = "sem 10k",    kind = "sem",   n = 10000L, k = 5L),
  list(label = "sem 30k",    kind = "sem",   n = 30000L, k = 5L),
  list(label = "twopl 10k",  kind = "twopl", n = 10000L, k = 5L),
  list(label = "mirt2 10k",  kind = "mirt2", n = 10000L, k = 5L),
  list(label = "pcm K5 10k", kind = "pcm",   n = 10000L, k = 5L),
  list(label = "grm K5 10k", kind = "grm",   n = 10000L, k = 5L),
  list(label = "grm K6 10k", kind = "grm",   n = 10000L, k = 6L),
  list(label = "grm K9 10k", kind = "grm",   n = 10000L, k = 9L)
)

both_script <- file.path(root, "lab/jaba_torch/z1b_fix_mem_both_mac.R")
rows <- list()

cat("=== Mac mini 8 cases: M1 - M0 vs (peak - rss0) vs (rss1 - rss0) ===\n")
for (cs in cases) {
  r_base <- run_timed(both_script, c("base", cs$kind, as.character(cs$n), as.character(cs$k)))
  r_run <- run_timed(both_script, c("single", cs$kind, as.character(cs$n), as.character(cs$k)))

  m0 <- r_base$max_rss
  m1 <- r_run$max_rss
  rss0_base <- as.numeric(r_base$vals[["RSS0_BYTES"]])
  rss0 <- as.numeric(r_run$vals[["RSS0_BYTES"]])
  rss_build <- as.numeric(r_run$vals[["RSS_BUILD_BYTES"]])
  rss1 <- as.numeric(r_run$vals[["RSS1_BYTES"]])
  est <- as.numeric(r_run$vals[["EST_BYTES"]])
  chunks <- as.integer(r_run$vals[["AUTO_CHUNKS"]])
  budget_gb <- as.numeric(r_run$vals[["BUDGET_GB"]])
  n_newton <- as.integer(r_run$vals[["N_NEWTON"]])
  n_hess <- as.integer(r_run$vals[["N_HESS"]])
  n_sub <- as.integer(r_run$vals[["N_SUB"]])

  dm_indep <- m1 - m0
  dm_peak_rss0 <- m1 - rss0
  dm_rss1_rss0 <- rss1 - rss0

  ratio_indep <- est / dm_indep
  ratio_peak_rss0 <- est / dm_peak_rss0

  cat(sprintf(
    "%-10s | est %5.1f MB | M0 %5.1f M1 %5.1f (M1-M0 %5.1f, r=%.2f) | rss0 %5.1f rss1 %5.1f (peak-rss0 %5.1f, r=%.2f; rss1-rss0 %5.1f) | newt=%d hess=%d sub=%d\n",
    cs$label, est / 1e6,
    m0 / 1e6, m1 / 1e6, dm_indep / 1e6, ratio_indep,
    rss0 / 1e6, rss1 / 1e6, dm_peak_rss0 / 1e6, ratio_peak_rss0, dm_rss1_rss0 / 1e6,
    n_newton, n_hess, n_sub
  ))

  rows[[length(rows) + 1L]] <- data.frame(
    label = cs$label,
    kind = cs$kind,
    n = cs$n,
    k = cs$k,
    est_mb = est / 1e6,
    m0_mb = m0 / 1e6,
    m1_mb = m1 / 1e6,
    dm_indep_mb = dm_indep / 1e6,
    ratio_indep = ratio_indep,
    rss0_base_mb = rss0_base / 1e6,
    rss0_mb = rss0 / 1e6,
    rss_build_mb = rss_build / 1e6,
    rss1_mb = rss1 / 1e6,
    dm_peak_rss0_mb = dm_peak_rss0 / 1e6,
    ratio_peak_rss0 = ratio_peak_rss0,
    dm_rss1_rss0_mb = dm_rss1_rss0 / 1e6,
    auto_chunks = chunks,
    budget_gb = budget_gb,
    n_newton = n_newton,
    n_hess = n_hess,
    n_sub = n_sub
  )
}

df <- do.call(rbind, rows)
utils::write.csv(df, file.path(root, "lab/jaba_torch/z1b_fix_mem_both_mac.csv"), row.names = FALSE)

cat("\n=== PCM K=5 N=10000 stage-by-stage peak RSS diagnosis ===\n")
pcm_script <- file.path(root, "lab/jaba_torch/z1b_fix_pcm_diag_mac.R")
pcm_rows <- list()
for (st in c("stage0", "stage1", "stage2", "stage3", "stage4", "pure_dpcm")) {
  res <- run_timed(pcm_script, st)
  cat(sprintf("%-9s | max_rss %6.1f MB | %s\n", st, res$max_rss / 1e6, paste(names(res$vals), res$vals, sep = "=", collapse = " ")))
  pcm_rows[[length(pcm_rows) + 1L]] <- data.frame(
    stage = st,
    max_rss_mb = res$max_rss / 1e6,
    detail = paste(names(res$vals), res$vals, sep = "=", collapse = " ")
  )
}
utils::write.csv(do.call(rbind, pcm_rows), file.path(root, "lab/jaba_torch/z1b_fix_pcm_diag_mac.csv"), row.names = FALSE)

cat("\n=== Linux 10+ historical measured points under new formula ===\n")
# 計算新公式對應的估計值（單位 MB = bytes / 1e6），與 audit_Z1b.md §2、eng_Z1b.md §5.3 實測對照
# 新公式：
# - sem (d=2): 2 prior lines (N each) + 1 obs line (6N), all dnorm -> bpr = 700 + 350*2 = 1400 -> 8N * 1400 = 11200 * N
# - twopl (d=1): 1 prior (N) + 1 obs (6N), dnorm & dbern_logit -> bpr = 1050 -> 7N * 1050 = 7350 * N
# - mirt2 (d=2): 2 prior (N each) + 1 obs (6N), dnorm & dbern_logit -> bpr = 1400 -> 8N * 1400 = 11200 * N
# - pcm K=5 (d=1): 1 prior (N, bpr=1050) + 1 obs (6N, bpr=max(1400, 700*5)=3500) -> N*1050 + 6N*3500 = 22050 * N
# - grm K (d=1): 1 prior (N, bpr=1050) + 1 obs (6N, bpr=max(1400, 2100*(K-1))) -> N*1050 + 6N*2100*(K-1)
linux_ref <- data.frame(
  label = c("sem 10k (eng_Z1b)", "sem 30k (audit_Z1b)", "sem 50k (audit_Z1b)",
            "twopl 10k (eng_Z1b)", "mirt2 10k (audit_Z1b)", "mirt2 30k (audit_Z1b)",
            "pcm K5 10k (audit_Z1b)",
            "grm K3 10k (eng_Z1b)", "grm K4 10k (eng_Z1b)", "grm K5 10k (eng_Z1b)",
            "grm K6 10k (audit_Z1b)", "grm K7 10k (eng_Z1b)", "grm K9 5k (audit_Z1b)"),
  measured_mb = c(70, 353, 599, 70, 104, 291, 213, 209, 258, 505, 827, 923, 528),
  est_mb = c(
    11200 * 10000 / 1e6,
    11200 * 30000 / 1e6,
    11200 * 50000 / 1e6,
    7350 * 10000 / 1e6,
    11200 * 10000 / 1e6,
    11200 * 30000 / 1e6,
    22050 * 10000 / 1e6,
    (1050 + 6 * 2100 * 2) * 10000 / 1e6,
    (1050 + 6 * 2100 * 3) * 10000 / 1e6,
    (1050 + 6 * 2100 * 4) * 10000 / 1e6,
    (1050 + 6 * 2100 * 5) * 10000 / 1e6,
    (1050 + 6 * 2100 * 6) * 10000 / 1e6,
    (1050 + 6 * 2100 * 8) * 5000 / 1e6
  ),
  stringsAsFactors = FALSE
)
linux_ref$ratio <- linux_ref$est_mb / linux_ref$measured_mb
for (i in seq_len(nrow(linux_ref))) {
  cat(sprintf(
    "%-24s | measured %5.0f MB | new_est %5.1f MB | ratio %.2f\n",
    linux_ref$label[i], linux_ref$measured_mb[i], linux_ref$est_mb[i], linux_ref$ratio[i]
  ))
}
utils::write.csv(linux_ref, file.path(root, "lab/jaba_torch/z1b_fix_linux_ref_check.csv"), row.names = FALSE)
cat("MEMRUNNERDONE\n")
