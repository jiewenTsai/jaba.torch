# 任務 Z1b-fix F2 補充診斷（Mac mini）：比較 /usr/bin/time -l 的 maximum resident set size (ru_maxrss)
# 與 peak memory footprint (ri_phys_footprint)，檢驗 macOS 上跨行程增量波動的來源。
root <- Sys.getenv("JABA_SRC", getwd())
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", JABA_SRC = root)

run_timed <- function(script, args) {
  out <- system2("/usr/bin/time", c("-l", "Rscript", script, args), stdout = TRUE, stderr = TRUE)
  rss_line <- grep("maximum resident set size", out, value = TRUE)
  fp_line <- grep("peak memory footprint", out, value = TRUE)
  max_rss <- as.numeric(trimws(sub("maximum resident set size.*$", "", rss_line[1])))
  peak_fp <- as.numeric(trimws(sub("peak memory footprint.*$", "", fp_line[1])))
  mode_line <- grep("^MODE=", out, value = TRUE)
  kv <- strsplit(trimws(mode_line[1]), "\\s+")[[1]]
  vals <- setNames(sub("^[^=]+=", "", kv), sub("=.*$", "", kv))
  list(max_rss = max_rss, peak_fp = peak_fp, vals = vals)
}

both_script <- file.path(root, "lab/jaba_torch/z1b_fix_mem_both_mac.R")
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

rows <- list()
for (cs in cases) {
  rb <- run_timed(both_script, c("base", cs$kind, as.character(cs$n), as.character(cs$k)))
  rr <- run_timed(both_script, c("single", cs$kind, as.character(cs$n), as.character(cs$k)))
  est <- as.numeric(rr$vals[["EST_BYTES"]])
  dfp <- rr$peak_fp - rb$peak_fp
  drss <- rr$max_rss - rb$max_rss
  rss0 <- as.numeric(rr$vals[["RSS0_BYTES"]])
  cat(sprintf(
    "%-10s | est %6.1f | fp0 %6.1f fp1 %6.1f dFP %6.1f (r=%.2f) | M0 %6.1f M1 %6.1f dM %6.1f | peak-rss0 %6.1f (r=%.2f)\n",
    cs$label, est / 1e6,
    rb$peak_fp / 1e6, rr$peak_fp / 1e6, dfp / 1e6, est / dfp,
    rb$max_rss / 1e6, rr$max_rss / 1e6, drss / 1e6,
    (rr$max_rss - rss0) / 1e6, est / (rr$max_rss - rss0)
  ))
  rows[[length(rows) + 1L]] <- data.frame(
    label = cs$label,
    est_mb = est / 1e6,
    fp0_mb = rb$peak_fp / 1e6,
    fp1_mb = rr$peak_fp / 1e6,
    dfp_mb = dfp / 1e6,
    ratio_fp = est / dfp,
    m0_mb = rb$max_rss / 1e6,
    m1_mb = rr$max_rss / 1e6,
    dm_mb = drss / 1e6,
    rss0_mb = rss0 / 1e6,
    peak_minus_rss0_mb = (rr$max_rss - rss0) / 1e6,
    ratio_peak_rss0 = est / (rr$max_rss - rss0)
  )
}
utils::write.csv(do.call(rbind, rows), file.path(root, "lab/jaba_torch/z1b_fix_fp_check_mac.csv"), row.names = FALSE)
cat("FPCHECKDONE\n")
