# Three-backend cross-engine benchmark: RTMB (tmb / louis) vs RTMB+anvl (XLA) vs jaba.torch
# Every cell runs in a fresh isolated subprocess wrapped with `/usr/bin/time -l` (single-threaded CPU).

root <- "/Users/mini25/Documents/ClaudePlay/jaba.torch/lab/bench_three_backends"
dir.create(file.path(root, "tmp"), showWarnings = FALSE, recursive = TRUE)

sim_ri_rasch <- function(N, J, seed = 101L) {
  set.seed(seed)
  th <- rnorm(N, 0, 1)
  b <- rnorm(J, 0.2, 0.7)
  p <- rep(seq_len(N), each = J)
  i <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(th[p] - b[i]))
  list(y = y, p = p, i = i, N = N, J = J)
}

sim_ri_tppcm <- function(N, J, H = 2L, seed = 202L) {
  set.seed(seed)
  th <- rnorm(N, 0, 1)
  la <- matrix(rnorm(J * H, 0, 0.3), J, H)
  b  <- matrix(rnorm(J * H, 0, 0.8), J, H)
  b  <- t(apply(b, 1L, sort))
  p <- rep(seq_len(N), each = J)
  i <- rep(seq_len(J), times = N)
  y <- integer(N * J)
  for (r in seq_along(y)) {
    jj <- i[r]; pp <- p[r]
    z <- c(0, cumsum(exp(la[jj, ]) * (th[pp] - b[jj, ])))
    pr <- exp(z - max(z)); pr <- pr / sum(pr)
    y[r] <- sample.int(H + 1L, 1L, prob = pr)
  }
  list(y = y, p = p, i = i, N = N, J = J, H = H)
}

sim_ccrem <- function(P, I, seed = 303L) {
  set.seed(seed)
  up <- rnorm(P, 0, 1.0)
  ui <- rnorm(I, 0, 0.6)
  person <- rep(seq_len(P), each = I)
  item <- rep(seq_len(I), times = P)
  y <- rbinom(P * I, 1L, plogis(0.2 + up[person] + ui[item]))
  list(y = y, person = person, item = item, P = P, I = I)
}

scenarios <- list(
  list(tag = "ri_rasch_400x15",  model = "ri_rasch", dat = sim_ri_rasch(400L, 15L),
       backends = c("rtmb_tmb", "rtmb_louis", "rtmb_anvl", "jaba_torch")),
  list(tag = "ri_rasch_1000x20", model = "ri_rasch", dat = sim_ri_rasch(1000L, 20L),
       backends = c("rtmb_louis", "rtmb_anvl", "jaba_torch")),
  list(tag = "ri_tppcm_400x10",  model = "ri_tppcm", dat = sim_ri_tppcm(400L, 10L, 2L),
       backends = c("rtmb_louis", "rtmb_anvl")),
  list(tag = "ri_tppcm_1000x15", model = "ri_tppcm", dat = sim_ri_tppcm(1000L, 15L, 2L, seed = 203L),
       backends = c("rtmb_louis", "rtmb_anvl")),
  list(tag = "ccrem_300x20",     model = "ccrem",    dat = sim_ccrem(300L, 20L),
       backends = c("rtmb_tmb", "jaba_torch")),
  list(tag = "ccrem_1000x30",    model = "ccrem",    dat = sim_ccrem(1000L, 30L),
       backends = c("rtmb_tmb", "jaba_torch"))
)

run_cell <- function(tag, model, data_rds, backend) {
  out_rds <- file.path(root, "tmp", sprintf("%s__%s.rds", tag, backend))
  time_log <- file.path(root, "tmp", sprintf("%s__%s.time", tag, backend))
  cmd <- sprintf(
    "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/time -l Rscript %s %s %s %s %s 2> %s",
    shQuote(file.path(root, "worker.R")),
    shQuote(data_rds), shQuote(model), shQuote(backend), shQuote(out_rds), shQuote(time_log)
  )
  cat(sprintf("Running %-18s | %-11s ... ", tag, backend))
  flush.console()
  status <- system(cmd)
  tlines <- readLines(time_log, warn = FALSE)
  rss_line <- grep("maximum resident set size", tlines, value = TRUE)
  rss_mb <- if (length(rss_line) > 0L) as.numeric(sub("^\\s*([0-9]+).*", "\\1", rss_line[1L])) / (1024^2) else NA_real_
  r <- if (file.exists(out_rds)) readRDS(out_rds) else list(ok = FALSE, error = paste("exit", status))
  r$tag <- tag
  r$peak_rss_mb <- rss_mb
  cat(sprintf("ok=%s nll=%s wall=%.2fs warm=%s rss=%.0fMB %s\n",
    r$ok,
    if (is.finite(r$nll)) sprintf("%.4f", r$nll) else "NA",
    if (is.finite(r$wall_sec)) r$wall_sec else NA_real_,
    if (is.finite(r$warm_sec)) sprintf("%.2fs", r$warm_sec) else "-",
    rss_mb,
    if (nzchar(r$error)) paste0("ERR: ", substr(r$error, 1, 60)) else ""
  ))
  r
}

all_res <- list()
for (sc in scenarios) {
  data_rds <- file.path(root, "tmp", paste0(sc$tag, ".rds"))
  saveRDS(sc$dat, data_rds)
  for (bk in sc$backends) {
    all_res[[length(all_res) + 1L]] <- run_cell(sc$tag, sc$model, data_rds, bk)
  }
}

# Build summary table with nll_diff and max_par_diff vs first RTMB backend in each scenario
rows <- lapply(all_res, \(r) {
  ref_candidates <- Filter(\(x) x$tag == r$tag && grepl("^rtmb_", x$backend) && isTRUE(x$ok), all_res)
  ref <- if (length(ref_candidates) > 0L) ref_candidates[[1L]] else NULL
  nll_diff <- if (!is.null(ref) && isTRUE(r$ok)) abs(r$nll - ref$nll) else NA_real_
  par_diff <- if (!is.null(ref) && isTRUE(r$ok) && length(r$par) == length(ref$par)) {
    max(abs(unname(r$par) - unname(ref$par)))
  } else {
    NA_real_
  }
  data.frame(
    scenario = r$tag,
    model = r$model,
    backend = r$backend,
    ok = r$ok,
    nll = r$nll,
    nll_diff = nll_diff,
    max_par_diff = par_diff,
    wall_sec = round(r$wall_sec, 3),
    warm_sec = round(r$warm_sec, 3),
    peak_rss_mb = round(r$peak_rss_mb, 1),
    convergence = if (length(r$convergence) == 1L) r$convergence else NA_integer_,
    error = r$error,
    stringsAsFactors = FALSE
  )
})
tab <- do.call(rbind, rows)
write.csv(tab, file.path(root, "results.csv"), row.names = FALSE)
saveRDS(all_res, file.path(root, "results.rds"))
cat("\n=== SUMMARY TABLE ===\n")
print(tab[, c("scenario", "backend", "ok", "nll", "nll_diff", "max_par_diff", "wall_sec", "warm_sec", "peak_rss_mb")])
